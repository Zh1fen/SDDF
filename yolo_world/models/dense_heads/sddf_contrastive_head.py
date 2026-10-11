# Copyright (c) Tencent Inc. All rights reserved.
# Copyright (c) 2026 Yifeng Zhan and the SDDF contributors.
# SPDX-License-Identifier: GPL-3.0-only
# Derived from DOSOD and YOLO-World; adapted for SDDF.
# SDDF licensing/provenance notice updated on 2026-10-11.
# Applicable terms and sources: see LICENSE and third_party/THIRD_PARTY_NOTICES.md.

from typing import Callable, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
from mmengine.model import BaseModule
from torch import Tensor

from mmdet.utils import OptConfigType
from mmyolo.registry import MODELS


def _safe_l2_normalize(x, dim=-1, eps=1e-6):
    """L2-normalize while protecting zero-norm vectors."""
    return x / (x.norm(p=2, dim=dim, keepdim=True).clamp_min(eps))


def _masked_softmax(scores, mask, dim=-1):
    """Apply softmax over valid positions without producing all-mask NaNs."""
    if mask is None:
        return F.softmax(scores, dim=dim)
    masked = scores.masked_fill(~mask, float('-inf'))
    # 若某行全无效，softmax(-inf...)->NaN，先置零
    has_any = mask.any(dim=dim, keepdim=True)
    masked = torch.where(has_any, masked, torch.zeros_like(masked))
    attn = F.softmax(masked, dim=dim)
    attn = torch.where(mask, attn, torch.zeros_like(attn))
    if not torch.isfinite(attn).all():
        try:
            n_nan = int(torch.isnan(attn).sum().item())
        except Exception:
            n_nan = -1
        print(f'[WARN] masked_softmax produced non-finite attn, nan_count={n_nan}')
    return attn


@MODELS.register_module()
class SDDFContrastiveHead(BaseModule):
    """Compute coarse or subtext-aware image-text similarity logits."""

    def __init__(self,
                 init_cfg: OptConfigType = None) -> None:
        super().__init__(init_cfg=init_cfg)
        self.bias = nn.Parameter(torch.zeros([]))
        # 使用 -1.0 更稳定
        self.logit_scale = nn.Parameter(-1.0 * torch.ones([]))
        # 重要性 softmax 的温度（对数空间）；exp()->tau 用于重要性加权
        self.imp_logit_scale = nn.Parameter(torch.zeros([]))  # exp(0)=1.0

        # 细粒度子描述库缓存（仅保存“原始 CLIP 子描述嵌入”和 mask）
        # 在 forward 中用当前 text_mlp 进行实时投影，确保每个 iteration 使用最新权重
        self._sub_text_feats_raw = None   # 形状 (C, K, D_text)
        self._sub_text_mask = None        # 形状 (C, K)，布尔或 0/1
        # 由上层 head module 注入：projector_getter 为一个零参数可调用，返回当前的 projector（或 None）
        self._projector_getter = None

    def set_projector_getter(
            self, getter: Optional[Callable[[], object]]) -> None:
        """Set a callback that returns the current text projector."""
        self._projector_getter = getter

    @torch.no_grad()
    def set_sub_text_bank(
            self, sub_text_feats: Tensor,
            sub_text_mask: Optional[Tensor] = None) -> None:
        """Store raw fine-grained subtext embeddings for every class.

        Args:
            sub_text_feats: Raw CLIP embeddings with shape ``(C, K, D)``.
            sub_text_mask: Valid-entry mask with shape ``(C, K)``.
        """
        assert sub_text_feats.dim() == 3, 'sub_text_feats must be (C, K, D_text)'
        self._sub_text_feats_raw = sub_text_feats.detach().clone()
        if sub_text_mask is None:
            self._sub_text_mask = torch.ones(
                sub_text_feats.shape[:2], dtype=torch.bool,
                device=sub_text_feats.device)
        else:
            assert sub_text_mask.shape[:2] == sub_text_feats.shape[:2], (
                'mask shape must match (C, K)')
            self._sub_text_mask = sub_text_mask.detach().clone().to(
                dtype=torch.bool, device=sub_text_feats.device)

    def _project_sub_text(self, raw_feats: Tensor) -> Tensor:
        """将 (C, K, D_text) 用当前 text_mlp 投影到联合空间 (C, K, D_joint)。
        若未提供 projector（无 MLP 情况），直接返回 raw_feats。
        注意：不在此处归一化，归一化在后续统一进行。
        """
        proj = None
        try:
            if self._projector_getter is not None:
                proj = self._projector_getter()
        except Exception:
            proj = None
        if proj is None:
            return raw_feats
        C, K, D_in = raw_feats.shape
        feats = raw_feats.reshape(C * K, D_in)
        for layer in proj:
            feats = layer(feats)
        feats = feats.reshape(C, K, -1)
        return feats

    def forward(self, x: Tensor, w: Tensor, global_img: Optional[Tensor] = None) -> Tensor:
        """
        前向传播：计算对比学习输出。

        输入：
        - x (Tensor): 图像特征张量，形状为 (batch, channel, height, width)。
        - w (Tensor): 文本权重张量，形状为 (1, k, channel)。其中 k 应为类别数 C。

        输出：
        - Tensor: 对比学习输出，形状为 (batch, k, height, width)。

        行为：
        - 默认：使用简单的 (w @ x) 相似度（向后兼容）。
        - 若提供 global_img 且已设置子描述库：执行细粒度子描述加权融合，生成上下文感知的类别向量，再与 object embedding 计算相似度。
        """
        batch, channel, height, width = x.shape
        _, k, _ = w.shape  # k is expected to be num_classes (C)

        use_fine_grained = (
            global_img is not None
            and (self._sub_text_feats_raw is not None)
            and (self._sub_text_mask is not None)
        )

        if not use_fine_grained:
            # 回退：原始快速路径
            x_flat = x.reshape(batch, channel, -1)  # (B, D, N)
            # 保持向后兼容，但防护 NaN/Inf
            try:
                logits = torch.matmul(w, x_flat)        # (1,K,D) @ (B,D,N) -> (B,K,N)
            except Exception:
                # 回退到安全计算
                w_safe = _safe_l2_normalize(w, dim=-1)
                x_flat_safe = x_flat / (x_flat.norm(p=2, dim=1, keepdim=True).clamp_min(1e-6))
                logits = torch.einsum('k d, b d n-> b k n', w_safe.squeeze(0), x_flat_safe)
            logits = logits.reshape(batch, k, height, width)
            if not torch.isfinite(logits).all():
                try:
                    n_nan = int(torch.isnan(logits).sum().item())
                except Exception:
                    n_nan = -1
                print(f'[WARN] logits contains non-finite values, nan_count={n_nan}')
            # 在不使用细粒度路径时清除上一次相似度缓存
            if hasattr(self, '_last_sim_obj_sub'):
                self._last_sim_obj_sub = None
            if hasattr(self, '_last_sub_mask'):
                self._last_sub_mask = None
            return logits

        # 细粒度路径
        # 规范化特征以实现余弦相似
        x_norm = _safe_l2_normalize(x, dim=1)  # (B, D, H, W)
        x_flat = x_norm.flatten(2).transpose(1, 2)  # (B, N, D)

        # 子描述库：原始嵌入 -> 使用当前 text_mlp 实时投影
        raw = self._sub_text_feats_raw.to(device=x.device, dtype=x.dtype)
        sub_mask = self._sub_text_mask.to(device=x.device)
        sub_feats = self._project_sub_text(raw)
        c, k_sub, d_sub = sub_feats.shape

        # 若子描述库与 w 的类别数不匹配，则通过填充或截断安全适配
        if c != k:
            # 若子描述库类别数较少，则用零填充（mask 为 False）以匹配 k
            if c < k:
                pad_c = k - c
                pad_feats = sub_feats.new_zeros((pad_c, k_sub, d_sub))
                pad_mask = torch.zeros(
                    (pad_c, k_sub), dtype=sub_mask.dtype,
                    device=sub_mask.device)
                sub_feats = torch.cat([sub_feats, pad_feats], dim=0)
                sub_mask = torch.cat([sub_mask, pad_mask], dim=0)
                c = k
            else:
                # 若子描述库类别数超过模型，则截断多余类别
                sub_feats = sub_feats[:k]
                sub_mask = sub_mask[:k]
                c = k

        assert d_sub == channel, f'Dimension mismatch: sub D ({d_sub}) vs x D ({channel})'

        sub_feats = _safe_l2_normalize(sub_feats, dim=-1)  # (C, K_sub, D)

        # Global image embedding (B, D), normalize safely
        g = _safe_l2_normalize(global_img, dim=-1)  # (B, D)

        # Similarities
        # sim_obj_sub: (B, N, C, K_sub)
        sim_obj_sub = torch.einsum('bnd,ckd->bnck', x_flat, sub_feats)
        # sim_global_sub: (B, C, K_sub)
        sim_global_sub = torch.einsum('bd,ckd->bck', g, sub_feats)

        # Importance scores and stable masked softmax over K_sub
        imp = sim_obj_sub - sim_global_sub.unsqueeze(1)  # (B, N, C, K_sub)
        mask = sub_mask.unsqueeze(0).unsqueeze(0)  # (1,1,C,K_sub) broadcastable to imp
        # 夹紧重要性温度以避免极端缩放
        tau_imp = self.imp_logit_scale.clamp(-10.0, 10.0).exp()
        attn = _masked_softmax(imp * tau_imp, mask=mask, dim=-1)  # (B, N, C, K_sub)
        if not torch.isfinite(attn).all():
            try:
                n_nan = int(torch.isnan(attn).sum().item())
            except Exception:
                n_nan = -1
            print(f'[WARN] attn contains non-finite values, nan_count={n_nan}')

        # 缓存每个位置每类每子描述的相似度用于损失门控（对无效子描述进行掩码）
        # 我们存储一个被掩码的版本以避免在后续的 argmax 中选择填充的子描述
        try:
            sim_for_top = sim_obj_sub.masked_fill(~mask, sim_obj_sub.new_full((), -1e9))
            # detach 以避免 autograd 图膨胀；仅用于损失期间的索引
            self._last_sim_obj_sub = sim_for_top.detach()
            self._last_sub_mask = sub_mask.detach()
        except Exception as e:
            # 回退：若缓存失败则不阻塞前向
            self._last_sim_obj_sub = None
            self._last_sub_mask = None

        # Fuse subtexts into a location-specific class representation.
        fused_cls = torch.einsum('bnck,ckd->bncd', attn, sub_feats)
        fused_cls = _safe_l2_normalize(fused_cls, dim=-1)
        # 最终相似度形状为 (B, N, C)
        logits = torch.einsum('bnd,bncd->bnc', x_flat, fused_cls)
        logits = logits.transpose(1, 2).reshape(batch, k, height, width)
        scale_safe = self.logit_scale.clamp(-10.0, 10.0).exp()
        logits = logits * scale_safe + self.bias
        if not torch.isfinite(logits).all():
            try:
                n_nan = int(torch.isnan(logits).sum().item())
            except Exception:
                n_nan = -1
            print(f'[WARN] logits contains non-finite values, nan_count={n_nan}')

        return logits


@MODELS.register_module()
class RepSDDFContrastiveHead(BaseModule):
    """
    重参数化 SDDF 对比学习头部模块。

    主要职责：
    - 实现重参数化形式的对比学习头部，用于推理阶段优化。
    - 通过1x1卷积直接将嵌入特征映射到类别空间。
    - 简化推理过程，提高计算效率。
    - 转换过程是文本权重乘以温度参数作为卷积权重，偏置直接作为卷积偏置

    方法约定：
    - forward(x) -> Tensor: 计算重参数化的对比学习输出。
    """

    def __init__(self,
                 num_embedding_dims: int,
                 num_classes: int,
                 init_cfg: OptConfigType = None) -> None:
        """
        初始化重参数化 SDDF 对比学习头部。

        输入：
        - num_embedding_dims (int): 嵌入特征的维度。
        - num_classes (int): 类别数量。
        - init_cfg (OptConfigType): 初始化配置，默认为 None。

        行为：
        - 调用父类初始化。
        - 创建1x1卷积层，将嵌入特征直接映射到类别空间。
        """
        super().__init__(init_cfg=init_cfg)
        self.conv = nn.Conv2d(in_channels=num_embedding_dims,
                              out_channels=num_classes,
                              kernel_size=1,
                              stride=1,
                              padding=0,
                              bias=True)

    def forward(self, x: Tensor) -> Tensor:
        """
        前向传播：计算重参数化对比学习输出。

        输入：
        - x (Tensor): 输入嵌入特征张量。

        输出：
        - Tensor: 类别预测输出。

        行为：
        - 通过1x1卷积直接将嵌入特征映射到类别空间。
        - 避免复杂的矩阵乘法操作，提高推理效率。
        """
        x = self.conv(x)
        return x
