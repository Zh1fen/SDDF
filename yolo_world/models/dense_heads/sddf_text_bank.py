# Copyright (c) 2026 Yifeng Zhan and the SDDF contributors.
# SPDX-License-Identifier: GPL-3.0-only
# SDDF licensing/provenance notice updated on 2026-10-11.
# Applicable terms and sources: see LICENSE and third_party/THIRD_PARTY_NOTICES.md.

from typing import Optional, Tuple

import torch
import torch.nn.functional as F
from torch import Tensor


class SDDFTextBankMixin:
    """Manage SVD-based subtext prototypes for an SDDF head module."""

    @torch.no_grad()
    def _svd_dedup_subtexts(self,
                            sub_text_feats: Tensor,
                            min_components: int = 3,
                            max_components: int = 10,
                            variance_threshold: float = 0.95,
                            use_scaled: bool = True,
                            align_sign: bool = True) -> Tuple[Tensor, Tensor]:
        """对每个类别执行 SVD 构建正交原型 (C,K,D)->(C,Kp,D)+mask。
        保留解释方差达到阈值的前 k 个主成分，并裁剪到[min_components,max_components]。
        生成的原型保持在原始 CLIP 空间（D_text），不做 MLP 投影；投影延迟到 forward。
        """
        assert sub_text_feats.dim() == 3, 'expected (C,K,D)'
        C, K, D = sub_text_feats.shape
        device = sub_text_feats.device
        dtype = sub_text_feats.dtype

        class_mean = sub_text_feats.mean(dim=1, keepdim=True)
        centered = (sub_text_feats - class_mean).to(torch.float32)

        use_cpu = torch.are_deterministic_algorithms_enabled() and centered.is_cuda
        work = centered.cpu() if use_cpu else centered

        _, S, Vh = torch.linalg.svd(work, full_matrices=False)  # Vh: (C,r,D)
        var = S ** 2
        var_sum = var.sum(-1, keepdim=True).clamp_min(1e-12)
        cum_var = var.cumsum(-1) / var_sum
        if use_cpu:
            S = S.to(device); Vh = Vh.to(device); cum_var = cum_var.to(device)

        r = S.shape[-1]
        thresh = torch.full((C, 1), float(variance_threshold), device=device)
        ge = (cum_var >= thresh)
        first_idx = torch.argmax(ge.to(torch.int32), dim=-1)
        has_true = ge.any(-1)
        first_idx = torch.where(has_true, first_idx, torch.as_tensor(r - 1, device=device))
        k_auto = first_idx + 1

        min_k = max(1, int(min_components))
        max_k = max(1, int(max_components))
        max_k = min(max_k, r)
        k_clamped = k_auto.clamp(min=min_k, max=max_k)

        protos_list, mask_list = [], []
        raw_mean = class_mean.squeeze(1).to(torch.float32)
        for c in range(C):
            kc = int(k_clamped[c])
            V_top = Vh[c, :kc, :]  # (kc,D)
            if use_scaled:
                V_top = S[c, :kc].unsqueeze(1) * V_top
            if align_sign:
                ref = raw_mean[c]
                dots = (V_top @ ref.unsqueeze(-1)).squeeze(-1)
                signs = torch.where(dots >= 0, 1.0, -1.0).to(V_top.dtype)
                V_top = V_top * signs.unsqueeze(-1)
            V_top = F.normalize(V_top.to(dtype), dim=-1)
            protos_list.append(V_top)
            mask_list.append(torch.ones((kc,), dtype=torch.bool, device=device))

        Kp = max(int(m.shape[0]) for m in protos_list)
        Kp = max(1, Kp)
        proto_feats = sub_text_feats.new_zeros((C, Kp, D))
        proto_mask = torch.zeros((C, Kp), dtype=torch.bool, device=device)
        for c in range(C):
            kc = protos_list[c].shape[0]
            proto_feats[c, :kc] = protos_list[c]
            proto_mask[c, :kc] = mask_list[c]
        return proto_feats, proto_mask

    @torch.no_grad()
    def set_sub_text_bank(self, sub_text_feats: Tensor, sub_text_mask: Optional[Tensor] = None,
                          svd_cfg: Optional[dict] = None) -> None:
        """融合 v5 的 SVD + v4 的动态 MLP 投影。
        输入原始 CLIP 子描述 (C,K,D_text)，执行 SVD 去冗余得到 (C,Kp,D_text)+mask，
        下发到各对比头；实际投影延迟到 forward 时使用最新 MLP 权重。
        svd_cfg 可覆盖: min_components,max_components,variance_threshold,use_scaled,align_sign
        """
        if (not isinstance(sub_text_feats, Tensor) or sub_text_feats.ndim != 3
                or min(sub_text_feats.shape) <= 0 or not sub_text_feats.is_floating_point()):
            raise ValueError('Subtext bank must be a non-empty floating tensor (C,K,D_text)')
        if sub_text_feats.shape[-1] != self.text_embed_dims:
            raise ValueError(f'Subtext bank requires embedding dimension {self.text_embed_dims}')
        if not torch.isfinite(sub_text_feats).all():
            raise ValueError('Subtext bank contains NaN or Inf')
        if sub_text_mask is not None:
            if (not isinstance(sub_text_mask, Tensor)
                    or sub_text_mask.shape != sub_text_feats.shape[:2]
                    or not ((sub_text_mask == 0) | (sub_text_mask == 1)).all()):
                raise ValueError('Subtext mask must have shape (C,K) with bool or 0/1 values')
        # 允许从配置开关 SVD；若传入 svd_cfg 则覆盖 self.svd_cfg
        if self.svd_enable:
            cfg = dict(**self.svd_cfg)
            if svd_cfg:
                cfg.update(svd_cfg)
            min_components = cfg.get('min_components', 3)
            max_components = cfg.get('max_components', 10)
            if (not isinstance(min_components, int) or not isinstance(max_components, int)
                    or min_components < 1 or max_components < min_components):
                raise ValueError('SVD requires 1 <= min_components <= max_components')
            if not 0 < cfg.get('variance_threshold', 0.95) <= 1:
                raise ValueError('SVD variance_threshold must be in (0,1]')
            proto_feats, proto_mask = self._svd_dedup_subtexts(sub_text_feats, **cfg)
        else:
            proto_feats = sub_text_feats
            proto_mask = sub_text_feats.new_ones(
                sub_text_feats.shape[:2], dtype=torch.bool)

        # 分发到所有尺度的对比头（它们仍保存“原始”原型，并在 forward 动态投影）
        for head in self.cls_contrasts:
            if hasattr(head, 'set_sub_text_bank'):
                head.set_sub_text_bank(proto_feats, proto_mask)
            # 保持 projector_getter 机制不变，确保 forward 动态使用最新 MLP
            if (self.num_text_joint_learning_layers > 0
                    and hasattr(head, '_projector_getter')
                    and head._projector_getter is None):
                head.set_projector_getter(self._get_text_projector)
