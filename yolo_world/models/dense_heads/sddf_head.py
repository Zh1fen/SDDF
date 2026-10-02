# 给v6中的接口暴露到配置文件中
import math
import copy
import weakref
from typing import List, Optional, Tuple, Union, Sequence
import torch
import torch.nn as nn
import torch.nn.functional as F
from mmcv.cnn import ConvModule
from mmengine.config import ConfigDict
from mmengine.model import BaseModule
from torch import Tensor
from torch.nn.modules.batchnorm import _BatchNorm

from mmengine.dist import get_dist_info
from mmengine.structures import InstanceData
from mmdet.structures import SampleList
from mmdet.utils import OptConfigType, InstanceList, OptInstanceList
from mmdet.models.utils import (multi_apply, unpack_gt_instances,
                                filter_scores_and_topk)
from mmyolo.registry import MODELS
from mmyolo.models.dense_heads import YOLOv8HeadModule, YOLOv8Head
from mmyolo.models.utils import gt_instances_preprocess

def _safe_l2_normalize(x, dim=-1, eps=1e-6):
    # 防止零范数除零
    return x / (x.norm(p=2, dim=dim, keepdim=True).clamp_min(eps))

def _masked_softmax(scores, mask, dim=-1):
    # mask: True 表示有效位置
    if mask is None:
        return F.softmax(scores, dim=dim)
    masked = scores.masked_fill(~mask, float('-inf'))
    # 若某行全无效，softmax(-inf...)->NaN，先置零
    has_any = mask.any(dim=dim, keepdim=True)
    masked = torch.where(has_any, masked, torch.zeros_like(masked))
    attn = F.softmax(masked, dim=dim)
    attn = torch.where(mask, attn, torch.zeros_like(attn))
    # do not force-replace NaNs here; leave handling to upstream logic
    if not torch.isfinite(attn).all():
        try:
            n_nan = int(torch.isnan(attn).sum().item())
        except Exception:
            n_nan = -1
        print(f'[WARN] masked_softmax produced non-finite attn, nan_count={n_nan}')
    return attn

@MODELS.register_module()
class SDDFContrastiveHead(BaseModule):
    """
    SDDF 对比学习头部模块。

    主要职责：
    - 实现对比学习机制，计算图像特征与文本权重的相似度。
    - 通过矩阵乘法将图像特征映射到文本语义空间。
    - 使用可学习的温度参数和偏置项调节相似度分数。

    方法约定：
    - forward(x, w) -> Tensor: 计算图像特征与文本权重的对比学习输出。
    """

    def __init__(self,
                 init_cfg: OptConfigType = None) -> None:
        """
        初始化 SDDF 对比学习头部。

        输入：
        - init_cfg (OptConfigType): 初始化配置，默认为 None。

        行为：
        - 调用父类初始化。
        - 初始化偏置参数为零向量。
        - 初始化对数温度参数为-1.0（更稳定的初始值）。
        """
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
    
    def set_projector_getter(self, getter: Optional[callable]) -> None:
        """设置一个零参数可调用 getter，用于在 forward 时返回当前的 projector（例如 head_module.text_mlp）。

        getter: Optional[callable] - zero-arg callable that returns the projector ModuleList or None.
        """
        self._projector_getter = getter

    # 这里负责接收“未经过 MLP 的原始子描述文本向量”（来自被冻结的 CLIP）
    @torch.no_grad()
    def set_sub_text_bank(self, sub_text_feats: Tensor, sub_text_mask: Optional[Tensor] = None) -> None:
        """
        注册每个类的细粒度子描述“原始嵌入”。

        参数：
            sub_text_feats: 形状为 (C, K, D_text) 的张量，未投影（冻结 CLIP 输出）。
            sub_text_mask: 可选张量，形状为 (C, K)，True/1 表示有效，False/0 表示填充。
        """
        assert sub_text_feats.dim() == 3, 'sub_text_feats must be (C, K, D_text)'
        self._sub_text_feats_raw = sub_text_feats.detach().clone()
        if sub_text_mask is None:
            self._sub_text_mask = torch.ones(sub_text_feats.shape[:2], dtype=torch.bool, device=sub_text_feats.device)
        else:
            assert sub_text_mask.shape[:2] == sub_text_feats.shape[:2], 'mask shape must match (C, K)'
            self._sub_text_mask = sub_text_mask.detach().clone().to(dtype=torch.bool, device=sub_text_feats.device)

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
        raw = self._sub_text_feats_raw.to(device=x.device, dtype=x.dtype)    # (C, K_sub, D_text)
        sub_mask = self._sub_text_mask.to(device=x.device)                   # (C, K_sub)
        sub_feats = self._project_sub_text(raw)                              # (C, K_sub, D_joint 或 D_text)
        c, k_sub, d_sub = sub_feats.shape

        # 若子描述库与 w 的类别数不匹配，则通过填充或截断安全适配
        if c != k:
            # 若子描述库类别数较少，则用零填充（mask 为 False）以匹配 k
            if c < k:
                pad_c = k - c
                pad_feats = sub_feats.new_zeros((pad_c, k_sub, d_sub))
                pad_mask = torch.zeros((pad_c, k_sub), dtype=sub_mask.dtype, device=sub_mask.device)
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

        # 融合后的类别向量形状为 (B, N, C, D)
        # 这里的融合的子描述文本向量相比粗粒度的多了一个N的维度，这意味着在图像的不同位置，实际的文本向量特征是不一样的，包含了更多的信息
        # 而多一个维度的原因很显然是因为使用了图像中的每个位置的图像特征（x_flat）进行了加权，这里其实有个启发：对于粗粒度的种类文本特征，其实应该也可以进行加权，让图像中每个位置的文本特征也不一样，从而提升表现
        """TODO：1.后续可以尝试让粗粒度的文本特征也进行加权融合
                 2.这里的加权融合是否可以改成注意力机制？
        """

        # 在K_sub维度上加权子描述以获得每个位置每类的上下文感知类别向量
        fused_cls = torch.einsum('bnck,ckd->bncd', attn, sub_feats)
        fused_cls = _safe_l2_normalize(fused_cls, dim=-1)
        a = fused_cls.shape

        # 最终相似度形状为 (B, N, C)
        logits = torch.einsum('bnd,bncd->bnc', x_flat, fused_cls)
        b = logits.shape

        logits = logits.transpose(1, 2).reshape(batch, k, height, width)
        scale_safe = self.logit_scale.clamp(-10.0, 10.0).exp()
        logits = logits * scale_safe + self.bias # 最后得到的logit是图像上每个位置上的分类分数，和粗粒度的计算方式是一致的，可以与原有的cls_loss计算方式兼容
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


@MODELS.register_module()
class SDDFYOLOv8HeadModule(YOLOv8HeadModule):
    """
    SDDF YOLOv8 检测头模块。

    主要职责：
    - 继承自YOLOv8HeadModule，增加文本-图像联合学习能力。
    - 实现多模态特征融合，支持开放集目标检测。
    - 管理文本嵌入维度转换和联合学习层。
    - 支持模型冻结策略，包括全模型冻结和文本部分冻结。

    方法约定：
    - forward(img_feats, txt_feats) -> Tuple[List]: 前向传播计算预测结果。
    - forward_text(text_embeddings) -> Tuple[Tensor]: 处理文本嵌入。
    - forward_single(...) -> Tuple: 单尺度特征的前向传播。

    Args:
        text_embed_dims (int): 文本特征嵌入维度
        joint_space_dims (int): 联合空间维度，默认512
        num_text_joint_learning_layers (int): 文本联合学习层数，默认1
        freeze_all (bool): 是否冻结所有参数，默认False
        freeze_text (bool): 是否冻结文本相关参数，默认False
    """

    def __init__(self,
                 *args,
                 text_embed_dims: int,
                 joint_space_dims: int = 512,
                 num_text_joint_learning_layers: int = 1,
                 freeze_all: bool = False,
                 freeze_text: bool = False,
                 svd_enable: bool = True,
                 svd_cfg: Optional[dict] = None,
                 gate_cfg: Optional[dict] = None,
                 gaussian_mask_cfg: Optional[dict] = None,
                 **kwargs) -> None:
        """
        初始化 SDDF YOLOv8 检测头模块。

        输入：
        - text_embed_dims (int): 文本特征嵌入维度。
        - joint_space_dims (int): 联合空间维度，默认为 512。
        - num_text_joint_learning_layers (int): 文本联合学习层数，默认为 1。
        - freeze_all (bool): 是否冻结所有参数，默认为 False。
        - freeze_text (bool): 是否冻结文本相关参数，默认为 False。

        行为：
        - 保存文本和联合学习相关配置参数。
        - 调用父类初始化，建立基础检测头部结构。
        """
        self.text_embed_dims = text_embed_dims
        self.joint_space_dims = joint_space_dims
        self.num_text_joint_learning_layers = num_text_joint_learning_layers
        self.freeze_all = freeze_all
        self.freeze_text = freeze_text

        self.svd_enable = bool(svd_enable)
        self.svd_cfg = svd_cfg or dict(
            min_components=3,
            max_components=10,
            variance_threshold=0.95,
            use_scaled=True,
            align_sign=True
        )
        self.gate_cfg = gate_cfg
        self.gaussian_mask_cfg = gaussian_mask_cfg or dict(
            topk_channels=5,
            top_peaks=1,
            s_ratio=0.07,
            alpha=1.0,
            mask_detach=True,
            train_only=True
        )
        super().__init__(*args, **kwargs)

    def init_weights(self, prior_prob=0.01):
        """Initialize the weight and bias of PPYOLOE head."""
        super().init_weights()
        for cls_pred, cls_contrast, stride in zip(self.cls_preds,
                                                  self.cls_contrasts,
                                                  self.featmap_strides):
            cls_pred[-1].bias.data[:] = 0.0  # reset bias
            if hasattr(cls_contrast, 'bias'):
                nn.init.constant_(
                    cls_contrast.bias.data,
                    math.log(5 / self.num_classes / (640 / stride) ** 2))

    def _init_layers(self) -> None:
        """initialize conv layers in YOLOv8 head."""
        # Init decouple head
        self.cls_preds = nn.ModuleList()
        self.reg_preds = nn.ModuleList()
        self.cls_contrasts = nn.ModuleList()
        # GLU 门控卷积：每个尺度一个 1x1 conv，将单通道语义显著图映射到该层通道数
        self.gate_convs_glu = nn.ModuleList()
        # 为每个特征层创建匹配输入通道的全局图像特征投影层
        # 这样在不同尺度的 img_feat 上使用对应的线性层，避免通道不匹配
        self.global_img_projs = nn.ModuleList()
        for in_ch in self.in_channels:
            self.global_img_projs.append(nn.Linear(in_ch, self.joint_space_dims))

        if self.num_text_joint_learning_layers == 0:
            pass
        elif self.num_text_joint_learning_layers == 1:
            self.text_mlp = nn.ModuleList()
            self.text_mlp.append(
                nn.Linear(self.text_embed_dims, self.joint_space_dims)
            )
        else:
            self.text_mlp = nn.ModuleList()
            for i in range(self.num_text_joint_learning_layers):
                if i == 0:
                    self.text_mlp.append(
                        nn.Sequential(
                            nn.Linear(self.text_embed_dims, self.joint_space_dims),
                            nn.ReLU())
                    )
                elif i == self.num_text_joint_learning_layers - 1:
                    self.text_mlp.append(
                        nn.Linear(self.joint_space_dims, self.joint_space_dims)
                    )
                else:
                    self.text_mlp.append(
                        nn.Sequential(
                            nn.Linear(self.joint_space_dims, self.joint_space_dims),
                            nn.ReLU())
                    )

        reg_out_channels = max(
            (16, self.in_channels[0] // 4, self.reg_max * 4))
        cls_out_channels = max(self.in_channels[0], self.num_classes)

        for i in range(self.num_levels):
            self.reg_preds.append(
                nn.Sequential(
                    ConvModule(in_channels=self.in_channels[i],
                               out_channels=reg_out_channels,
                               kernel_size=3,
                               stride=1,
                               padding=1,
                               norm_cfg=self.norm_cfg,
                               act_cfg=self.act_cfg),
                    ConvModule(in_channels=reg_out_channels,
                               out_channels=reg_out_channels,
                               kernel_size=3,
                               stride=1,
                               padding=1,
                               norm_cfg=self.norm_cfg,
                               act_cfg=self.act_cfg),
                    nn.Conv2d(in_channels=reg_out_channels,
                              out_channels=4 * self.reg_max,
                              kernel_size=1)))
            self.cls_preds.append(
                nn.Sequential(
                    ConvModule(in_channels=self.in_channels[i],
                               out_channels=cls_out_channels,
                               kernel_size=3,
                               stride=1,
                               padding=1,
                               norm_cfg=self.norm_cfg,
                               act_cfg=self.act_cfg),
                    ConvModule(in_channels=cls_out_channels,
                               out_channels=cls_out_channels,
                               kernel_size=3,
                               stride=1,
                               padding=1,
                               norm_cfg=self.norm_cfg,
                               act_cfg=self.act_cfg),
                    nn.Conv2d(in_channels=cls_out_channels,
                              out_channels=self.joint_space_dims,
                              kernel_size=1)))

            contrast = SDDFContrastiveHead()
            self.cls_contrasts.append(contrast)
            # 对应本尺度的 GLU 门控卷积：1 -> in_channels[i]
            self.gate_convs_glu.append(nn.Conv2d(1, self.in_channels[i], kernel_size=1, stride=1, padding=0))
            # 注入一个 getter callable 给 contrast，用于在 forward 时获取最新的 projector
            if self.num_text_joint_learning_layers > 0:
                # bind owner self to avoid late-binding in loop
                contrast.set_projector_getter(lambda owner=self: owner.text_mlp)
            else:
                contrast.set_projector_getter(lambda: None)

        proj = torch.arange(self.reg_max, dtype=torch.float)
        self.register_buffer('proj', proj, persistent=False)

        if self.freeze_text:
            self._freeze_text()

        if self.freeze_all:
            self._freeze_all()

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

        U, S, Vh = torch.linalg.svd(work, full_matrices=False)  # Vh: (C,r,D)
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

    # 这里接收的是细粒度子描述的原始文本嵌入向量，即只经过clip提取的文本特征，然后做投影和归一化
    # 需要注意的是这里传入这个原始文本向量的方式需要更上层的代码显示调用，即要有 head_module.set_sub_text_bank(sub_text_feats, sub_text_mask)的代码，否则这里不会接受到文本特征
    # 我的实现用的是自定义的一个hook，subtext_inject_hook.py中定义，传入配置文件中的custom_hooks
    @torch.no_grad()
    def set_sub_text_bank(self, sub_text_feats: Tensor, sub_text_mask: Optional[Tensor] = None,
                          svd_cfg: Optional[dict] = None) -> None:
        """融合 v5 的 SVD + v4 的动态 MLP 投影。
        输入原始 CLIP 子描述 (C,K,D_text)，执行 SVD 去冗余得到 (C,Kp,D_text)+mask，
        下发到各对比头；实际投影延迟到 forward 时使用最新 MLP 权重。
        svd_cfg 可覆盖: min_components,max_components,variance_threshold,use_scaled,align_sign
        """
        assert sub_text_feats.dim() == 3, 'sub_text_feats must be (C,K,D_text)'
        C, K, D_in = sub_text_feats.shape
        # 允许从配置开关 SVD；若传入 svd_cfg 则覆盖 self.svd_cfg
        if self.svd_enable:
            cfg = dict(**self.svd_cfg)
            if svd_cfg:
                cfg.update(svd_cfg)
            proto_feats, proto_mask = self._svd_dedup_subtexts(sub_text_feats, **cfg)
        else:
            proto_feats = sub_text_feats
            proto_mask = sub_text_feats.new_ones(sub_text_feats.shape[:2], dtype=torch.bool)

        # 分发到所有尺度的对比头（它们仍保存“原始”原型，并在 forward 动态投影）
        for head in self.cls_contrasts:
            if hasattr(head, 'set_sub_text_bank'):
                head.set_sub_text_bank(proto_feats, proto_mask)
            # 保持 projector_getter 机制不变，确保 forward 动态使用最新 MLP
            if self.num_text_joint_learning_layers > 0 and hasattr(head, '_projector_getter') and head._projector_getter is None:
                head.set_projector_getter(lambda owner=self: owner.text_mlp)

    def _freeze_all(self):
        """Freeze the model."""
        for m in self.modules():
            if isinstance(m, _BatchNorm):
                m.eval()
            for param in m.parameters():
                param.requires_grad = False

    def _freeze_text(self):
        """Freeze the text mlp."""
        if self.num_text_joint_learning_layers > 0:
            for m in self.text_mlp.modules():
                for param in m.parameters():
                    param.requires_grad = False

    def train(self, mode=True):
        super().train(mode)
        if self.freeze_text:
            self._freeze_text()
        if self.freeze_all:
            self._freeze_all()

    def forward(self, img_feats: Tuple[Tensor], # 前向传播并返回预测结果
                txt_feats: Tensor, batch_inputs: Tensor = None) -> Tuple[List]:
        """Forward features from the upstream network."""
        assert len(img_feats) == self.num_levels

        #  text embed adaptor
        if self.num_text_joint_learning_layers > 0: # 如果需要联合学习文本特征，则循环多层MLP对text——feats进行逐层处理
            for i in range(self.num_text_joint_learning_layers):
                txt_feats = self.text_mlp[i](txt_feats)
        # 将 txt_feats 规范为 (1, C, D) 形状：C=类别数，D=joint_space_dims。
        # 注意：这里在推理阶段支持动态类别数(C)——优先从 txt_feats 的形状推断。
        C = self.num_classes
        D = self.joint_space_dims
        device = img_feats[0].device

        

        w: Tensor
        if txt_feats is None:
            # 没有文本，回退为全零（使用配置的 C）
            w = torch.zeros((1, C, D), device=device, dtype=img_feats[0].dtype)
        elif txt_feats.dim() == 3:
            # 支持多种常见形状：
            # (1, C, D) -> 直接使用，且 C 动态
            # (C, K, D) -> 对 K 平均得到 (C, D)
            # (K, C, D) -> 转置为 (C, K, D) 后平均
            if txt_feats.shape[0] == 1 and txt_feats.shape[2] == D:
                # (1, C, D)
                C = txt_feats.shape[1]
                w = txt_feats
            elif txt_feats.shape[0] == C and txt_feats.shape[2] == D:
                # (C, K, D)
                if txt_feats.shape[1] > 1:
                    txt_cls = txt_feats.mean(dim=1)
                else:
                    txt_cls = txt_feats.squeeze(1)
                w = txt_cls.unsqueeze(0)
            elif txt_feats.shape[1] == C and txt_feats.shape[2] == D:
                # (K, C, D) -> 转为 (C, K, D)
                txt_tmp = txt_feats.permute(1, 0, 2)
                if txt_tmp.shape[1] > 1:
                    txt_cls = txt_tmp.mean(dim=1)
                else:
                    txt_cls = txt_tmp.squeeze(1)
                w = txt_cls.unsqueeze(0)
            elif txt_feats.shape[2] == D:
                # 其他变形但最后维度对齐的情况，尝试把第0维或第1维视为 C
                # 优先把第0维当作 C
                C = txt_feats.shape[0]
                if txt_feats.shape[1] > 1:
                    txt_cls = txt_feats.mean(dim=1)
                else:
                    txt_cls = txt_feats.squeeze(1)
                w = txt_cls.unsqueeze(0)
            else:
                # 无法识别形状，回退为全零（使用配置 C）
                w = txt_feats.new_zeros((1, C, D))
        elif txt_feats.dim() == 2:
            # (C, D) -> (1, C, D)，C 动态
            C = txt_feats.shape[0]
            w = txt_feats.unsqueeze(0)
        else:
            # 其他形状回退为零
            w = torch.zeros((1, C, D), device=device, dtype=img_feats[0].dtype)

        w_list = [w for _ in range(self.num_levels)]
        level_ids = list(range(self.num_levels))
        batch_inputs_list = [batch_inputs for _ in range(self.num_levels)]
        # pass level id so forward_single can select the correct projection
        return multi_apply(self.forward_single, level_ids, img_feats, w_list,
                           self.cls_preds, self.reg_preds, self.cls_contrasts, batch_inputs_list)

    def forward_text(self, text_embeddings: Tensor) -> Tuple[Tensor]:
        #  text embed adaptor
        if self.num_text_joint_learning_layers > 0:
            for i in range(self.num_text_joint_learning_layers):
                text_embeddings = self.text_mlp[i](text_embeddings)

        return text_embeddings
    def _build_gaussian_mask(self,
                             cls_logit: Tensor,
                             img_feat: Tensor,
                             topk_channels: int = 5,
                             top_peaks: int = 1,
                             s_ratio: float = 0.07,
                             alpha: float = 1.0,
                             mask_detach: bool = True,
                             train_only: bool = True) -> Tensor:
        """
        构建与 img_feat 大小匹配的高斯加权 mask，用于回归分支加权。

        Args:
            cls_logit: (B, C, H, W) 对比/分类 logits
            img_feat: (B, C_in, H, W) 原始层特征
            topk_channels: 对每像素在通道维取 top-k 后平均
            top_peaks: 每张图选取的空间峰数量
            s_ratio: sigma = s_ratio * min(H, W)
            alpha: mask = 1 + alpha * G
            mask_detach: 是否 detach mask（默认 True，避免梯度流回显著图）
            train_only: 仅训练时启用（默认 True）

        Returns:
            mask: (B, 1, H, W) 值域 [1, 1+alpha]
        """
        B, Cc, H, W = cls_logit.shape
        use_mask_now = (not train_only) or self.training

        if not use_mask_now:
            return img_feat.new_ones((B, 1, H, W))

        # 1) 显著图 S
        P = cls_logit.sigmoid()  # (B, C, H, W)
        k = min(int(topk_channels), Cc)
        if 1 <= k < Cc:
            topk_vals, _ = torch.topk(P, k=k, dim=1)  # (B, k, H, W)
            S = topk_vals.mean(dim=1, keepdim=True)   # (B, 1, H, W)
        else:
            S = P.mean(dim=1, keepdim=True)

        # 归一化到 [0,1]（按每张图）
        S_min = S.amin(dim=(2, 3), keepdim=True)
        S_max = S.amax(dim=(2, 3), keepdim=True)
        S = (S - S_min) / (S_max - S_min + 1e-6)

        # 2) 选峰
        K = max(0, min(int(top_peaks), H * W))
        if K <= 0:
            G = S.new_zeros((B, 1, H, W))
        else:
            flat = S.view(B, -1)  # (B, H*W)
            peak_vals, peak_idx = torch.topk(flat, k=K, dim=1)
            ys = (peak_idx // W).to(img_feat.dtype)
            xs = (peak_idx % W).to(img_feat.dtype)

            sigma = float(max(s_ratio * float(min(H, W)), 1e-3))

            # 构建网格
            y_grid = torch.arange(H, device=img_feat.device, dtype=img_feat.dtype).view(1, 1, H, 1)
            x_grid = torch.arange(W, device=img_feat.device, dtype=img_feat.dtype).view(1, 1, 1, W)
            y_grid = y_grid.expand(B, K, H, W)
            x_grid = x_grid.expand(B, K, H, W)

            ys = ys.view(B, K, 1, 1).expand(B, K, H, W)
            xs = xs.view(B, K, 1, 1).expand(B, K, H, W)

            dist2 = (y_grid - ys) ** 2 + (x_grid - xs) ** 2  # (B, K, H, W)
            Gk = torch.exp(- dist2 / (2.0 * sigma * sigma))  # (B, K, H, W)
            # 合成：取 max 作为就近强化
            G = Gk.amax(dim=1, keepdim=True)  # (B, 1, H, W)

        mask = 1.0 + float(alpha) * G
        mask = mask.clamp(min=1.0, max=1.0 + float(alpha))
        if mask_detach:
            mask = mask.detach()
        return mask

    def _apply_sfglu_gate(self, level_id: int, img_feat: Tensor, cls_logit: Tensor,
                        detach_signal: bool = True,
                        d_temp: float = 3.0,   # 距离温度，越大越“近处更强”
                        eps: float = 1e-8      # 防止除零
                    ) -> Tensor:
        """
        基于 cls_logit 生成 GLU 门控并调制 img_feat（仅用于回归分支）。
        这里新增：
        1) 以 S 最大像素为锚点，计算到它的归一化距离图 d ∈ [0,1]
        2) 将门控改为逐元素：gate = 1 + alpha * sigmoid(B_map / sigmoid(d * d_temp))

        Args:
            level_id: 当前特征层 id，用于选择对应的 1x1 门控卷积
            img_feat: (B, C_in, H, W)
            cls_logit: (B, C, H, W)
            detach_signal: 是否对 S 及其派生量（d）进行 detach，避免正反馈
            d_temp: 距离温度系数，放大 d 进入 sigmoid 前的尺度
            eps: 数值稳定项
        """
        B, C_in, H, W = img_feat.shape

        # ----- (1) 语义显著图 S -----
        S = cls_logit.sigmoid().max(dim=1, keepdim=True)[0]  # (B,1,H,W)
        if detach_signal:
            S = S.detach()

        idx = S.view(B, -1).argmax(dim=1)
        cy = (idx // W).to(img_feat.dtype)
        cx = (idx %  W).to(img_feat.dtype)

        # ----- (3) 用 torch.cdist 计算到锚点的欧氏距离 d ∈ [0,1] -----
        device = img_feat.device
        # 构建像素坐标 (H*W, 2)
        yy, xx = torch.meshgrid(
            torch.arange(H, device=device, dtype=img_feat.dtype),
            torch.arange(W, device=device, dtype=img_feat.dtype),
            indexing='ij'
        )
        coords = torch.stack([yy, xx], dim=-1).view(1, H*W, 2)   # (1, N, 2)

        # 每张图的锚点坐标 (B,1,2)
        anchors = torch.stack([cy, cx], dim=-1).unsqueeze(1)      # (B,1,2)

        # 批次计算所有像素到锚点的距离 (B, N)
        d_flat = torch.cdist(coords.expand(B, -1, -1), anchors)   # (B, N, 1)
        d = d_flat.view(B, 1, H, W)                               # (B,1,H,W)

        # 归一化
        # max_dist = ((H - 1)**2 + (W - 1)**2) ** 0.5
        # d = d / (max_dist + 1e-6)

        if detach_signal:
            d = d.detach()

        # ----- (4) 1x1 conv 生成每通道门控 logits -----
        B_map = self.gate_convs_glu[level_id](S)           # (B,C_in,H,W)

        # ----- (5) 距离抑制：逐元素 B_map / sigmoid(d * d_temp) -----
        #   - d 越小（越靠近锚），sigmoid(d*temp) 越接近 0.5，分母更小 → 放大 B_map 作用
        #   - d 越大，sigmoid 趋近 1.0 → 分母更大 → 抑制远处权重
        denom = torch.sigmoid(d * float(d_temp)).clamp_min(eps)  # (B,1,H,W)
        mod = B_map / denom                                      # (B,C_in,H,W)

        # ----- (6) 残差式门控 -----
        alpha = 1.0
        gate = 1.0 + alpha * torch.sigmoid(mod)
        gate = gate.clamp_(1.0, 1.0 + alpha)

        return img_feat * gate


    def _apply_glu_gate(self, level_id: int, img_feat: Tensor, cls_logit: Tensor,
                        detach_signal: bool = True) -> Tensor:
        """基于 cls_logit 生成 GLU 门控并调制 img_feat（仅用于回归分支）。

        流程：S = sigmoid(max_c cls_logit) -> Conv1x1(1->C_in) -> gate=1+alpha*sigmoid -> img_feat*gate

        Args:
            level_id: 当前特征层 id，用于选择对应的 1x1 门控卷积
            img_feat: (B, C_in, H, W) 本层图像特征
            cls_logit: (B, C, H, W) 本层分类/对比 logits
            detach_signal: 是否对语义显著图 S 进行 detach（默认 True，避免正反馈）

        Returns:
            调制后的特征 (B, C_in, H, W)
        """
        # 单通道语义显著图 S：对类维取最大，再做 sigmoid
        S = cls_logit.sigmoid().max(dim=1, keepdim=True)[0]  # [B,1,H,W]
        if detach_signal:
            S = S.detach()
        # 1x1 conv -> per-channel 门控 logits
        B_map = self.gate_convs_glu[level_id](S)             # [B,C_in,H,W]
        # 残差式门控：放大而非压小，范围 [1, 1+alpha]
        alpha = 1.0
        gate = 1.0 + alpha * torch.sigmoid(B_map)
        gate = gate.clamp_(1.0, 1.0 + alpha)
        return img_feat * gate
    
    
    def _apply_swiglu_gate(self, level_id: int, img_feat: Tensor, cls_logit: Tensor,
                        detach_signal: bool = True) -> Tensor:
        """基于 cls_logit 生成 SwiGLU 门控并调制 img_feat（仅用于回归分支）。

        流程：S = sigmoid(max_c cls_logit) -> Conv1x1(1->C_in) -> gate=Swish(B)=B*sigmoid(B) -> img_feat*(1+gate)

        Args:
            level_id: 当前特征层 id，用于选择对应的 1x1 门控卷积（复用 gate_convs_glu）
            img_feat: (B, C_in, H, W) 本层图像特征
            cls_logit: (B, C, H, W) 本层分类/对比 logits
            detach_signal: 是否对语义显著图 S 进行 detach（默认 True，避免正反馈）

        Returns:
            调制后的特征 (B, C_in, H, W)
        """
        # 单通道语义显著图 S：对类维取最大，再做 sigmoid
        S = cls_logit.sigmoid().max(dim=1, keepdim=True)[0]  # [B,1,H,W]
        if detach_signal:
            S = S.detach()
        # 复用 GLU 的 1x1 卷积层（不新增参数）
        B_map = self.gate_convs_glu[level_id](S)             # [B,C_in,H,W]
        # SwiGLU 门控：Swish(B) = B * sigmoid(B)，再做残差式增强
        swish_gate = B_map * torch.sigmoid(B_map)           # [B,C_in,H,W]
        alpha = 1.0
        gate = 1.0 + alpha * swish_gate
        gate = gate.clamp_(1.0, 1.0 + alpha)
        return img_feat * gate

    def _apply_tglu_gate(self, level_id: int, img_feat: Tensor, cls_logit: Tensor,
                         detach_signal: bool = True) -> Tensor:
        """Temperature-scaled GLU: gate = 1 + α * sigmoid((W2·S)/τ)
        S = sigmoid(max_c cls_logit) ∈ [0,1], τ 可学习且 >0
        """
        # 语义显著图
        S = cls_logit.sigmoid().max(dim=1, keepdim=True)[0]  # (B,1,H,W)
        if detach_signal:
            S = S.detach()
        # 线性映射到通道
        B_map = self.gate_convs_glu[level_id](S)            # (B,C_in,H,W)
        # 计算 τ（标量/每层）
        log_tau = self.glu_log_tau[level_id]
        # 夹到 [τ_min, τ_max] 的对数区间后再 exp，避免数值不稳
        log_tau = log_tau.clamp(math.log(self.glu_tau_min), math.log(self.glu_tau_max))
        tau = log_tau.exp()
        # T-GLU 门控
        alpha = 1.0
        gate = 1.0 + alpha * torch.sigmoid(B_map / tau)
        gate = gate.clamp_(1.0, 1.0 + alpha)
        return img_feat * gate
    def _vis_senior_style(self, level_id, img_feat, img_feat_for_reg, batch_inputs=None):
        """
        使用学长的逻辑保存特征热力图：Channel Max + Viridis + Matplotlib
        """
        # 1. 检查开关 (复用之前的 vis_cfg 或简单判断 training)
        # if self.training: 
        #     return
        # 限制保存数量，防止爆磁盘 (这里简单限制前 5 张)
        # 如果你想用 vis_cfg 控制，可以换成 if not self._vis_enabled_now(): return
        
        import matplotlib.pyplot as plt
        import os
        import numpy as np
        import cv2

        # 设定保存根目录
        # save_root = getattr(self, 'vis_cfg', {}).get('save_dir', 'work_dirs/vis_senior')
        save_root = 'work_dirs/vis_senior'
        
        # 2. 准备数据
        # img_feat: (B, C, H, W)
        B = img_feat.shape[0]
        
        # 3. 循环 Batch
        for img_idx in range(B):
            # 限制只保存前几张图
            if img_idx >= 60: break 

            # 创建图片文件夹: work_dirs/vis_senior/image_0/
            img_folder = os.path.join(save_root, f"image_{img_idx}")
            os.makedirs(img_folder, exist_ok=True)

            # 保存原图 (仅在 level 0 保存一次，避免重复)
            if batch_inputs is not None and level_id == 0:
                try:
                    # batch_inputs: (B, 3, H, W)
                    orig_img = batch_inputs[img_idx].detach().cpu().float().numpy() # (3, H, W)
                    orig_img = np.transpose(orig_img, (1, 2, 0)) # (H, W, 3)
                    
                    # 简单的 min-max 归一化到 0-1 用于显示
                    # 注意：如果原图经过了均值方差归一化，这里只是简单还原到可视范围
                    orig_min, orig_max = orig_img.min(), orig_img.max()
                    if orig_max > orig_min:
                        orig_img = (orig_img - orig_min) / (orig_max - orig_min)
                    
                    # 保存原图
                    plt.imsave(os.path.join(img_folder, "original.png"), orig_img)
                except Exception as e:
                    print(f"[WARN] Failed to save original image: {e}")

            # 定义要保存的特征对
            feats_map = {
                f'level{level_id}_raw': img_feat[img_idx],       # 原始特征
                f'level{level_id}_reg': img_feat_for_reg[img_idx] # 门控后特征
            }

            for name, tensor in feats_map.items():
                # (C, H, W) -> numpy
                feat = tensor.detach().cpu().float().numpy()
 
                # 1. Channel Max
                max_feat = np.max(feat, axis=0) # (H, W)
                
                # 2. Normalize (0-1)
                denom = max_feat.max() - max_feat.min() + 1e-8
                avg_feat_norm = (max_feat - max_feat.min()) / denom
                
                # 3. Matplotlib Save (使用 viridis 伪彩色)
                save_path = os.path.join(img_folder, f"{name}.png")
                
                # 使用 cv2.applyColorMap 需要先转为 uint8 [0, 255]
                heatmap_uint8 = (avg_feat_norm * 255).astype(np.uint8)
                # cv2.COLORMAP_VIRIDIS 是 2
                heatmap_color = cv2.applyColorMap(heatmap_uint8, cv2.COLORMAP_VIRIDIS)
                
                # cv2 保存的是 BGR，如果习惯 RGB 可以转一下，或者直接保存
                cv2.imwrite(save_path, heatmap_color)
                
                plt.figure(figsize=(8, 8))
                plt.imshow(avg_feat_norm, cmap='viridis')
                plt.title(f'{name}')
                plt.axis('off')
                plt.colorbar(label='Norm Value')
                plt.tight_layout()
                plt.savefig(save_path, dpi=100, bbox_inches='tight')
                plt.close()


    def _vis_senior_style2(self, level_id, img_feat, img_feat_for_reg, batch_inputs=None):
        """
        增强版可视化：同时输出 Raw, Reg, Delta, Saliency
        """
        # 开关检查...
        
        import matplotlib.pyplot as plt
        import os
        import numpy as np
        import cv2

        save_root = 'work_dirs/vis_senior'
        B = img_feat.shape[0]
        
        for img_idx in range(B):
            if img_idx >= 20: break 

            img_folder = os.path.join(save_root, f"image_{img_idx}")
            os.makedirs(img_folder, exist_ok=True)

            # 1. 准备数据 (转 numpy)
            # (C, H, W)
            feat_raw = img_feat[img_idx].detach().cpu().float().numpy()
            feat_reg = img_feat_for_reg[img_idx].detach().cpu().float().numpy()
            
            # 2. 计算各种视图
            # A. Max Response (你现在的)
            map_raw_max = np.max(feat_raw, axis=0)
            map_reg_max = np.max(feat_reg, axis=0)
            
            # B. Mean Response (平均能量)
            map_raw_mean = np.mean(np.abs(feat_raw), axis=0)
            map_reg_mean = np.mean(np.abs(feat_reg), axis=0)

            # C. Delta Map (变化量) - 核心！看门控改了哪里
            # 计算绝对差值的均值
            map_delta = np.mean(np.abs(feat_reg - feat_raw), axis=0)

            # 3. 归一化辅助函数
            def normalize(x):
                return (x - x.min()) / (x.max() - x.min() + 1e-8)

            # 4. 绘图 (使用 Matplotlib 子图)
            fig, axes = plt.subplots(2, 3, figsize=(15, 10))
            fig.suptitle(f'Level {level_id} Analysis', fontsize=16)

            # 原图 (如果存在)
            if batch_inputs is not None and level_id == 0:
                orig_img = batch_inputs[img_idx].detach().cpu().float().numpy().transpose(1, 2, 0)
                orig_img = (orig_img - orig_img.min()) / (orig_img.max() - orig_img.min() + 1e-6)
                axes[0, 0].imshow(orig_img)
                axes[0, 0].set_title("Original Image")
            else:
                axes[0, 0].text(0.5, 0.5, 'No Image / Not Level 0', ha='center')
            
            # Raw Max
            im1 = axes[0, 1].imshow(normalize(map_raw_max), cmap='viridis')
            axes[0, 1].set_title("Raw Feat (Max)")
            plt.colorbar(im1, ax=axes[0, 1])

            # Reg Max
            im2 = axes[0, 2].imshow(normalize(map_reg_max), cmap='viridis')
            axes[0, 2].set_title("Gated Feat (Max)")
            plt.colorbar(im2, ax=axes[0, 2])

            # Raw Mean
            im3 = axes[1, 1].imshow(normalize(map_raw_mean), cmap='inferno')
            axes[1, 1].set_title("Raw Feat (Mean Energy)")
            plt.colorbar(im3, ax=axes[1, 1])

            im_reg_mean = axes[1, 0].imshow(normalize(map_reg_mean), cmap='inferno')
            axes[1, 0].set_title("Gated Feat (Mean Energy)")
            plt.colorbar(im_reg_mean, ax=axes[1, 0])

            # Delta (变化)
            im4 = axes[1, 2].imshow(normalize(map_delta), cmap='jet') # jet 对比度高
            axes[1, 2].set_title("Gate Effect (Delta)")
            plt.colorbar(im4, ax=axes[1, 2])

            # 关闭坐标轴
            for ax in axes.flatten():
                ax.axis('off')

            # 保存组合图
            save_path = os.path.join(img_folder, f"level{level_id}_analysis.png")
            plt.savefig(save_path, dpi=100, bbox_inches='tight')
            plt.close()

    def _vis_norm(self, level_id, img_feat, img_feat_for_reg, batch_inputs,
                  max_images: int = 20,
                  crop_valid: bool = False,
                  detect_var_thr: float = 1e-4,
                  edge_consistency_thr: float = 0.995):
        """
        统一分辨率 + L2-Norm 可视化（去除 padding 干扰）。
        新增：
        - 自动检测 letterbox / 常值填充区域并 mask 置零
        - mask 下采样到特征图大小后应用
        - 可选裁剪有效内容区域 (crop_valid=True)

        输出：
          original.png （仅 level 0）
          levelX_l2_raw.png / levelX_l2_reg.png / levelX_delta.png （已遮罩）
          levelX_overlay.png （仅内容区域着色，填充变暗）
          若 crop_valid=True：额外 *_cropped.png（裁掉边缘）
        """
        if batch_inputs is None:
            return

        import matplotlib.pyplot as plt
        import numpy as np
        import os
        import torch
        import torch.nn.functional as F
        import cv2

        save_root = 'work_dirs/vis_norm'
        os.makedirs(save_root, exist_ok=True)
        B = img_feat.shape[0]

        def min_max_norm(x):
            return (x - x.min()) / (x.max() - x.min() + 1e-8)

        def auto_pad_mask(orig_np: np.ndarray):
            """
            orig_np: (H,W,3) 已归一化到 [0,1]
            返回：
              mask_full: (H,W) bool，有效内容为 True
              bbox: (y1,y2,x1,x2) 有效区域边界（闭区间内）
            """
            H, W, _ = orig_np.shape
            # 通道方差
            var_map = orig_np.var(axis=2)  # (H,W)
            # 计算四条边的平均颜色向量（依次拼接 top/bottom/left/right）
            edge_pixels = np.concatenate([
                orig_np[0, :, :],
                orig_np[-1, :, :],
                orig_np[:, 0, :],
                orig_np[:, -1, :]
            ], axis=0)
            edge_mean = edge_pixels.mean(axis=0, keepdims=True)  # (1,3)

            # 计算每像素与边缘平均颜色的余弦相似（近似一致性）
            flat = orig_np.reshape(-1, 3)
            dot = (flat * edge_mean).sum(-1)
            norm_edge = np.linalg.norm(edge_mean, axis=-1) + 1e-8
            norm_pix = np.linalg.norm(flat, axis=-1) + 1e-8
            cos_sim = dot / (norm_edge * norm_pix)
            cos_sim_map = cos_sim.reshape(H, W)

            # padding 判定：通道方差非常低，且与边缘平均色余弦相似度很高
            pad_candidate = (var_map < detect_var_thr) & (cos_sim_map > edge_consistency_thr)

            # 从四边向内扫描有效内容
            def scan_start(axis_array):
                for idx, flag in enumerate(axis_array):
                    if not flag:
                        return idx
                return 0

            def scan_end(axis_array):
                for idx in range(len(axis_array)-1, -1, -1):
                    if not axis_array[idx]:
                        return idx
                return len(axis_array)-1

            # 行/列是否全是 padding
            row_pad = pad_candidate.all(axis=1)
            col_pad = pad_candidate.all(axis=0)

            y1 = scan_start(row_pad)
            y2 = scan_end(row_pad)
            x1 = scan_start(col_pad)
            x2 = scan_end(col_pad)

            # 容错：若扫描失败（全部 padding 或检测不到），回退整图有效
            if y1 >= y2 or x1 >= x2:
                mask_full = np.ones((H, W), dtype=bool)
                return mask_full, (0, H-1, 0, W-1)

            mask_full = np.ones((H, W), dtype=bool)
            # padding 区域设 False
            mask_full[:y1, :] = False
            mask_full[y2+1:, :] = False
            mask_full[:, :x1] = False
            mask_full[:, x2+1:] = False
            return mask_full, (y1, y2, x1, x2)

        for img_idx in range(B):
            if img_idx >= max_images:
                break
            folder = os.path.join(save_root, f'image_{img_idx}')
            os.makedirs(folder, exist_ok=True)

            # 原图
            orig_tensor = batch_inputs[img_idx].detach().cpu().float()  # (3,H,W)
            orig_np = orig_tensor.numpy().transpose(1, 2, 0)  # (H,W,3)
            orig_np_norm = min_max_norm(orig_np)

            H_orig, W_orig = orig_np_norm.shape[:2]

            # 自动检测 padding 区域
            pad_mask_full, (py1, py2, px1, px2) = auto_pad_mask(orig_np_norm)
            # 保存原图（仅 level 0）
            if level_id == 0:
                plt.figure(figsize=(8, 8))
                plt.imshow(orig_np_norm)
                plt.axis('off')
                plt.title("Original Image")
                plt.savefig(os.path.join(folder, "original.png"), dpi=100, bbox_inches='tight', pad_inches=0.1)
                plt.close()

            # 特征
            feat_raw = img_feat[img_idx].detach().cpu().float()  # (C,Hf,Wf)
            feat_reg = img_feat_for_reg[img_idx].detach().cpu().float()
            Hf, Wf = feat_raw.shape[1:]

            # 下采样 mask 到特征图尺寸
            mask_t = torch.from_numpy(pad_mask_full.astype(np.float32)).unsqueeze(0).unsqueeze(0)  # (1,1,H,W)
            mask_f = F.interpolate(mask_t, size=(Hf, Wf), mode='nearest').squeeze().numpy().astype(bool)  # (Hf,Wf)

            # L2
            l2_raw = torch.norm(feat_raw, p=2, dim=0).numpy()
            l2_reg = torch.norm(feat_reg, p=2, dim=0).numpy()
            delta = torch.norm((feat_reg - feat_raw), p=2, dim=0).numpy()

            # 遮罩（未 mask 区域置 0，不参与归一化内容计算）
            l2_raw_masked = np.where(mask_f, l2_raw, 0.0)
            l2_reg_masked = np.where(mask_f, l2_reg, 0.0)
            delta_masked = np.where(mask_f, delta, 0.0)

            def save_heat(data, fname, title, cmap='viridis'):
                plt.figure(figsize=(8, 8))
                # 只用有效区域值做归一化
                valid_vals = data[mask_f]
                if valid_vals.size > 0:
                    vmin, vmax = valid_vals.min(), valid_vals.max()
                    normed = (data - vmin) / (vmax - vmin + 1e-8)
                else:
                    normed = np.zeros_like(data)
                plt.imshow(normed, cmap=cmap)
                plt.title(title)
                plt.axis('off')
                plt.colorbar(label='Normalized (valid only)', fraction=0.046, pad=0.04)
                plt.tight_layout()
                plt.savefig(os.path.join(folder, fname), dpi=100, bbox_inches='tight')
                plt.close()

            save_heat(l2_raw_masked, f'level{level_id}_l2_raw.png', f'Level {level_id} Raw L2')
            save_heat(l2_reg_masked, f'level{level_id}_l2_reg.png', f'Level {level_id} Reg L2')
            save_heat(delta_masked, f'level{level_id}_delta.png', f'Level {level_id} |ΔL2|', cmap='jet')

            # Overlay 用门控后 L2
            # 上采样门控后 L2 并使用 mask
            l2_reg_t = torch.from_numpy(l2_reg_masked).unsqueeze(0).unsqueeze(0)  # (1,1,Hf,Wf)
            l2_up = F.interpolate(l2_reg_t, size=(H_orig, W_orig), mode='bilinear', align_corners=False).squeeze().numpy()
            # 上采样后的 mask
            mask_up = F.interpolate(mask_t, size=(H_orig, W_orig), mode='nearest').squeeze().numpy().astype(bool)

            # 只对有效区域归一化
            if mask_up.sum() > 0:
                vmin, vmax = l2_up[mask_up].min(), l2_up[mask_up].max()
                l2_up_norm = np.zeros_like(l2_up)
                l2_up_norm[mask_up] = (l2_up[mask_up] - vmin) / (vmax - vmin + 1e-8)
            else:
                l2_up_norm = np.zeros_like(l2_up)

            heat_u8 = (l2_up_norm * 255).astype(np.uint8)
            heat_color = cv2.applyColorMap(heat_u8, cv2.COLORMAP_JET)
            heat_color = cv2.cvtColor(heat_color, cv2.COLOR_BGR2RGB)

            overlay = orig_np_norm.copy()
            overlay = np.clip(0.6 * overlay + 0.4 * (heat_color / 255.0), 0, 1)

            # 将 padding 区域再弱化（可选：灰化）
            overlay[~mask_up] = overlay[~mask_up] * 0.3

            plt.figure(figsize=(8, 8))
            plt.imshow(overlay)
            plt.axis('off')
            plt.title(f'Level {level_id} Overlay (Reg, masked)')
            plt.savefig(os.path.join(folder, f'level{level_id}_overlay.png'), dpi=100, bbox_inches='tight')
            plt.close()

            # 可选裁剪有效内容区域
            if crop_valid and mask_up.sum() > 0:
                cy1, cy2, cx1, cx2 = py1, py2, px1, px2
                # 裁剪三张热力图（用上采样图更直观）
                cropped_overlay = overlay[cy1:cy2+1, cx1:cx2+1]
                plt.figure(figsize=(6, 6))
                plt.imshow(cropped_overlay)
                plt.axis('off')
                plt.title(f'Level {level_id} Overlay Cropped')
                plt.savefig(os.path.join(folder, f'level{level_id}_overlay_cropped.png'), dpi=100, bbox_inches='tight')
                plt.close()

    def forward_single(self, level_id: int, img_feat: Tensor, txt_feat: Tensor,
                       cls_pred: nn.ModuleList, reg_pred: nn.ModuleList,
                       cls_contrast: nn.ModuleList, batch_inputs: Tensor = None) -> Tuple:
        """Forward feature of a single scale level."""
        """
        分布式边框回归（通常叫“分布式回归”或“分布式预测”）的核心思想是：不是直接预测边框的坐标，而是预测每个坐标的概率分布，这样可以提升定位精度和鲁棒性。下面逐步解释这些操作的意义：

reshape([-1, 4, self.reg_max, h * w])

把原始预测结果变成 [batch, 4, reg_max, h*w] 的形状。
4 表示边框的四个坐标（左、上、右、下），reg_max 是每个坐标的分布长度，h*w 是特征图上的所有位置。
permute(0, 3, 1, 2)

重新排列维度，方便后续处理。
变成 [batch, h*w, 4, reg_max]，这样每个位置都能独立处理四个坐标的分布。
softmax(3)

在最后一个维度（reg_max）上做 softmax，得到每个坐标的概率分布。
这样每个坐标不是一个确定值，而是一组概率，表示该坐标可能的取值分布。
matmul(self.proj.view([-1, 1]))

用投影矩阵（通常是 [0, 1, ..., reg_max-1]）与概率分布做矩阵乘法，得到期望值（即最终预测的坐标）。
这一步相当于“加权平均”，把分布转化为具体的数值预测。
squeeze(-1)

去掉最后一维，得到 [batch, h*w, 4] 的预测结果。
transpose(1, 2).reshape(b, -1, h, w)

调整维度，恢复为和原始特征图一致的格式，方便后续处理。
        
        """
        b, c_in, h, w = img_feat.shape
        cls_embed = cls_pred(img_feat) # 通过分类预测头获取分类嵌入 (B, D, H, W)
        # a = cls_embed.shape
        # Global image embedding: GAP on img_feat,投影到joint_space_dims并归一化
        global_img_raw = img_feat.mean(dim=(2, 3))  # (B, C_in)
        # use the per-level projection to map to joint space
        global_img = self.global_img_projs[level_id](global_img_raw)  # (B, joint_space_dims)
        global_img = F.normalize(global_img, dim=-1)
        # 使用对比模块处理分类嵌入和文本特征，得到分类logit（细粒度时会用global_img）
        cls_logit = cls_contrast(cls_embed, txt_feat, global_img)

        # ---------- 门控选择 ----------
        if self.gate_cfg.gate_type.lower() == 'tglu':
            img_feat_for_reg = self._apply_tglu_gate(level_id, img_feat, cls_logit, detach_signal=True)
        elif self.gate_cfg.gate_type.lower() == 'glu':
            img_feat_for_reg = self._apply_glu_gate(level_id, img_feat, cls_logit, detach_signal=True)
        elif self.gate_cfg.gate_type.lower() == 'swiglu':
            img_feat_for_reg = self._apply_swiglu_gate(level_id, img_feat, cls_logit, detach_signal=True)
        elif self.gate_cfg.gate_type.lower() == 'sfglu':
            img_feat_for_reg = self._apply_sfglu_gate(level_id, img_feat, cls_logit, d_temp=self.gate_cfg.d_temp, detach_signal=True)
        elif self.gate_cfg.gate_type.lower() == 'gaussian':
            gcfg = self.gaussian_mask_cfg
            mask = self._build_gaussian_mask(
                cls_logit, img_feat,
                topk_channels=gcfg.get('topk_channels', 5),
                top_peaks=gcfg.get('top_peaks', 1),
                s_ratio=gcfg.get('s_ratio', 0.07),
                alpha=gcfg.get('alpha', 1.0),
                mask_detach=gcfg.get('mask_detach', True),
                train_only=gcfg.get('train_only', True))
            img_feat_for_reg = img_feat * mask
        elif self.gate_cfg.gate_type.lower() == 'none':
            img_feat_for_reg = img_feat
        else:
            # 未知类型回退 glu
            img_feat_for_reg = self._apply_glu_gate(level_id, img_feat, cls_logit, detach_signal=True)
        # --------------------------------

        # self._vis_norm(level_id, img_feat, img_feat_for_reg, batch_inputs=batch_inputs)

        bbox_dist_preds = reg_pred(img_feat_for_reg)
        if self.reg_max > 1: # 大于1说明使用分布式边框回归
            bbox_dist_preds = bbox_dist_preds.reshape([-1, 4, self.reg_max, h * w]).permute(0, 3, 1, 2)

            # TODO: The get_flops script cannot handle the situation of
            #  matmul, and needs to be fixed later
            # bbox_preds = bbox_dist_preds.softmax(3).matmul(self.proj)
            # 在第三层做softmax得到概率分布，matumal是与投影矩阵做矩阵乘法，得到最终预测，squeeze（-1）去掉最后一维
            bbox_preds = bbox_dist_preds.softmax(3).matmul(self.proj.view([-1, 1])).squeeze(-1)
            bbox_preds = bbox_preds.transpose(1, 2).reshape(b, -1, h, w) # transpose交换第1、2维
        else:
            bbox_preds = bbox_dist_preds # 如果不是分布式回归直接用原始预测
        if self.training:
            return cls_logit, bbox_preds, bbox_dist_preds
        else:
            return cls_logit, bbox_preds
    
    


@MODELS.register_module()
class RepSDDFYOLOv8HeadModule(YOLOv8HeadModule):
    """Head Module for Joint Space YOLOv8

    Args:
        embed_dims (int): embed dim for text feautures and image features
        use_bn_head (bool): use batch normalization head
    """

    def __init__(self,
                 *args,
                 text_embed_dims: int,
                 joint_space_dims: int = 512,
                 num_classes: int = 80,
                 **kwargs) -> None:
        self.text_embed_dims = text_embed_dims
        self.joint_space_dims = joint_space_dims
        self.num_classes = num_classes
        super().__init__(*args, **kwargs, num_classes=num_classes)

    def init_weights(self, prior_prob=0.01):
        """Initialize the weight and bias of PPYOLOE head."""
        super().init_weights()
        for cls_pred, cls_contrast, stride in zip(self.cls_preds,
                                                  self.cls_contrasts,
                                                  self.featmap_strides):
            cls_pred[-1].bias.data[:] = 0.0  # reset bias
            if hasattr(cls_contrast, 'bias'):
                nn.init.constant_(
                    cls_contrast.bias.data,
                    math.log(5 / self.num_classes / (640 / stride) ** 2))

    def _init_layers(self) -> None:
        """initialize conv layers in YOLOv8 head."""
        # Init decouple head
        self.cls_preds = nn.ModuleList()
        self.reg_preds = nn.ModuleList()
        self.cls_contrasts = nn.ModuleList()

        reg_out_channels = max(
            (16, self.in_channels[0] // 4, self.reg_max * 4))
        cls_out_channels = max(self.in_channels[0], self.num_classes)

        for i in range(self.num_levels):
            self.reg_preds.append(
                nn.Sequential(
                    ConvModule(in_channels=self.in_channels[i],
                               out_channels=reg_out_channels,
                               kernel_size=3,
                               stride=1,
                               padding=1,
                               norm_cfg=self.norm_cfg,
                               act_cfg=self.act_cfg),
                    ConvModule(in_channels=reg_out_channels,
                               out_channels=reg_out_channels,
                               kernel_size=3,
                               stride=1,
                               padding=1,
                               norm_cfg=self.norm_cfg,
                               act_cfg=self.act_cfg),
                    nn.Conv2d(in_channels=reg_out_channels,
                              out_channels=4 * self.reg_max,
                              kernel_size=1)))
            self.cls_preds.append(
                nn.Sequential(
                    ConvModule(in_channels=self.in_channels[i],
                               out_channels=cls_out_channels,
                               kernel_size=3,
                               stride=1,
                               padding=1,
                               norm_cfg=self.norm_cfg,
                               act_cfg=self.act_cfg),
                    ConvModule(in_channels=cls_out_channels,
                               out_channels=cls_out_channels,
                               kernel_size=3,
                               stride=1,
                               padding=1,
                               norm_cfg=self.norm_cfg,
                               act_cfg=self.act_cfg),
                    nn.Conv2d(in_channels=cls_out_channels,
                              out_channels=self.joint_space_dims,
                              kernel_size=1)))

            self.cls_contrasts.append(
                RepSDDFContrastiveHead(
                    num_embedding_dims=self.joint_space_dims,
                    num_classes=self.num_classes
                )
            )

        proj = torch.arange(self.reg_max, dtype=torch.float)
        self.register_buffer('proj', proj, persistent=False)

    def forward(self, img_feats: Tuple[Tensor]) -> Tuple[List]:
        """Forward features from the upstream network."""
        assert len(img_feats) == self.num_levels

        return multi_apply(self.forward_single, img_feats, self.cls_preds, self.reg_preds, self.cls_contrasts)

    def forward_single(self, img_feat: Tensor, cls_pred: nn.ModuleList, reg_pred: nn.ModuleList, cls_contrast: nn.ModuleList) -> Tuple:
        """Forward feature of a single scale level."""
        b, _, h, w = img_feat.shape
        cls_embed = cls_pred(img_feat)
        cls_logit = cls_contrast(cls_embed)
        bbox_dist_preds = reg_pred(img_feat)
        if self.reg_max > 1:
            bbox_dist_preds = bbox_dist_preds.reshape([-1, 4, self.reg_max, h * w]).permute(0, 3, 1, 2)

            # TODO: The get_flops script cannot handle the situation of
            #  matmul, and needs to be fixed later
            # bbox_preds = bbox_dist_preds.softmax(3).matmul(self.proj)
            bbox_preds = bbox_dist_preds.softmax(3).matmul(self.proj.view([-1, 1])).squeeze(-1)
            bbox_preds = bbox_preds.transpose(1, 2).reshape(b, -1, h, w)
        else:
            bbox_preds = bbox_dist_preds
        if self.training:
            return cls_logit, bbox_preds, bbox_dist_preds
        else:
            return cls_logit, bbox_preds


@MODELS.register_module()
class RepSDDFYOLOv8HeadModuleDRobotics(YOLOv8HeadModule):
    """Head Module for Joint Space YOLOv8

    Args:
        embed_dims (int): embed dim for text feautures and image features
        use_bn_head (bool): use batch normalization head
    """

    def __init__(self,
                 *args,
                 text_embed_dims: int,
                 joint_space_dims: int = 512,
                 num_classes: int = 80,
                 **kwargs) -> None:
        self.text_embed_dims = text_embed_dims
        self.joint_space_dims = joint_space_dims
        self.num_classes = num_classes
        super().__init__(*args, **kwargs, num_classes=num_classes)

    def init_weights(self, prior_prob=0.01):
        """Initialize the weight and bias of PPYOLOE head."""
        super().init_weights()
        for cls_pred, cls_contrast, stride in zip(self.cls_preds,
                                                  self.cls_contrasts,
                                                  self.featmap_strides):
            cls_pred[-1].bias.data[:] = 0.0  # reset bias
            if hasattr(cls_contrast, 'bias'):
                nn.init.constant_(
                    cls_contrast.bias.data,
                    math.log(5 / self.num_classes / (640 / stride) ** 2))

    def _init_layers(self) -> None:
        """initialize conv layers in YOLOv8 head."""
        # Init decouple head
        self.cls_preds = nn.ModuleList()
        self.reg_preds = nn.ModuleList()
        self.cls_contrasts = nn.ModuleList()

        reg_out_channels = max(
            (16, self.in_channels[0] // 4, self.reg_max * 4))
        cls_out_channels = self.in_channels[0]

        for i in range(self.num_levels):
            self.reg_preds.append(
                nn.Sequential(
                    ConvModule(in_channels=self.in_channels[i],
                               out_channels=reg_out_channels,
                               kernel_size=3,
                               stride=1,
                               padding=1,
                               norm_cfg=self.norm_cfg,
                               act_cfg=self.act_cfg),
                    ConvModule(in_channels=reg_out_channels,
                               out_channels=reg_out_channels,
                               kernel_size=3,
                               stride=1,
                               padding=1,
                               norm_cfg=self.norm_cfg,
                               act_cfg=self.act_cfg),
                    nn.Conv2d(in_channels=reg_out_channels,
                              out_channels=4 * self.reg_max,
                              kernel_size=1)))
            self.cls_preds.append(
                nn.Sequential(
                    ConvModule(in_channels=self.in_channels[i],
                               out_channels=cls_out_channels,
                               kernel_size=3,
                               stride=1,
                               padding=1,
                               norm_cfg=self.norm_cfg,
                               act_cfg=self.act_cfg),
                    ConvModule(in_channels=cls_out_channels,
                               out_channels=cls_out_channels,
                               kernel_size=3,
                               stride=1,
                               padding=1,
                               norm_cfg=self.norm_cfg,
                               act_cfg=self.act_cfg),
                    nn.Conv2d(in_channels=cls_out_channels,
                              out_channels=self.joint_space_dims,
                              kernel_size=1)))

            self.cls_contrasts.append(
                RepSDDFContrastiveHead(
                    num_embedding_dims=self.joint_space_dims,
                    num_classes=self.num_classes
                )
            )

        proj = torch.arange(self.reg_max, dtype=torch.float)
        self.register_buffer('proj', proj, persistent=False)
        self.proj_conv = nn.Conv2d(in_channels=self.reg_max, out_channels=1, kernel_size=1, padding=0, bias=False)
        self.proj_conv.weight.data = proj[None, :, None, None]
        self.proj_conv.weight.requires_grad = False

    def forward(self, img_feats: Tuple[Tensor]) -> Tuple[List]:
        """Forward features from the upstream network."""
        assert len(img_feats) == self.num_levels

        return multi_apply(self.forward_single, img_feats, self.cls_preds, self.reg_preds, self.cls_contrasts)

    def forward_single(self, img_feat: Tensor, cls_pred: nn.ModuleList, reg_pred: nn.ModuleList, cls_contrast: nn.ModuleList) -> Tuple:
        """Forward feature of a single scale level."""
        b, _, h, w = img_feat.shape
        cls_embed = cls_pred(img_feat)
        cls_logit = cls_contrast(cls_embed)
        bbox_dist_preds = reg_pred(img_feat)
        if self.reg_max > 1:
            # bbox_dist_preds = bbox_dist_preds.reshape([-1, 4, self.reg_max, h * w]).permute(0, 3, 1, 2)
            #
            # # TODO: The get_flops script cannot handle the situation of
            # #  matmul, and needs to be fixed later
            # # bbox_preds = bbox_dist_preds.softmax(3).matmul(self.proj)
            # bbox_preds = bbox_dist_preds.softmax(3).matmul(self.proj.view([-1, 1])).squeeze(-1)
            # bbox_preds = bbox_preds.transpose(1, 2).reshape(b, -1, h, w)

            # --for RDK X5-----------------------------------
            bbox_dist_preds_0 = bbox_dist_preds[:, 0:self.reg_max, :, :]
            bbox_dist_preds_1 = bbox_dist_preds[:, self.reg_max:2 * self.reg_max, :, :]
            bbox_dist_preds_2 = bbox_dist_preds[:, 2 * self.reg_max:3 * self.reg_max, :, :]
            bbox_dist_preds_3 = bbox_dist_preds[:, 3 * self.reg_max:4 * self.reg_max, :, :]

            bbox_dist_preds_0 = bbox_dist_preds_0.softmax(1)
            bbox_dist_preds_1 = bbox_dist_preds_1.softmax(1)
            bbox_dist_preds_2 = bbox_dist_preds_2.softmax(1)
            bbox_dist_preds_3 = bbox_dist_preds_3.softmax(1)
            bbox_dist_preds_0 = self.proj_conv(bbox_dist_preds_0)
            bbox_dist_preds_1 = self.proj_conv(bbox_dist_preds_1)
            bbox_dist_preds_2 = self.proj_conv(bbox_dist_preds_2)
            bbox_dist_preds_3 = self.proj_conv(bbox_dist_preds_3)

            bbox_preds = torch.concat([bbox_dist_preds_0, bbox_dist_preds_1, bbox_dist_preds_2, bbox_dist_preds_3], dim=1)
        else:
            bbox_preds = bbox_dist_preds
        if self.training:
            return cls_logit, bbox_preds, bbox_dist_preds
        else:
            return cls_logit, bbox_preds


@MODELS.register_module()
class SDDFYOLOv8Head(YOLOv8Head):
    """
    SDDF YOLOv8 联合空间检测头。

    主要职责：
    - 继承自YOLOv8Head，实现多模态目标检测功能。
    - 处理图像特征和文本特征的联合学习。
    - 支持训练时的损失计算和推理时的预测生成。
    - 管理分布式训练中的world_size参数。

    方法约定：
    - loss(img_feats, txt_feats, batch_data_samples) -> dict: 计算损失。
    - predict(img_feats, txt_feats, batch_data_samples, rescale) -> InstanceList: 预测结果。
    - forward(img_feats, txt_feats) -> Tuple[List]: 前向传播。
    """

    def __init__(self,
                 world_size: int = -1,
                 aux_cov_loss_weight: float = 5.0,
                 *args,
                 **kwargs) -> None:
        """
        初始化 SDDF YOLOv8 检测头。

        输入：
        - world_size (int): 分布式训练的世界大小，默认为 -1。
        - aux_cov_loss_weight (float): 覆盖率辅助损失的权重 λ，默认 5.0；设为 0 可关闭该项。

        行为：
        - 调用父类初始化。
        - 保存world_size参数用于分布式训练中的损失缩放。
        """
        super().__init__(*args, **kwargs)
        self.world_size = world_size
        # 语义-空间对齐的覆盖率辅助损失权重（λ）
        self.aux_cov_loss_weight = float(aux_cov_loss_weight)

    """YOLO World v8 head."""

    def loss(self, img_feats: Tuple[Tensor], txt_feats: Tensor,
             batch_data_samples: Union[list, dict], batch_inputs: Tensor = None) -> dict:
        """Perform forward propagation and loss calculation of the detection
        head on the features of the upstream network."""

        outs = self(img_feats, txt_feats, batch_inputs=batch_inputs)
        # Fast version
        loss_inputs = outs + (batch_data_samples['bboxes_labels'],
                              batch_data_samples['img_metas'])
        losses = self.loss_by_feat(*loss_inputs)

        return losses

    def loss_and_predict(
            self,
            img_feats: Tuple[Tensor],
            txt_feats: Tensor,
            batch_data_samples: SampleList,
            proposal_cfg: Optional[ConfigDict] = None
    ) -> Tuple[dict, InstanceList]:
        """Perform forward propagation of the head, then calculate loss and
        predictions from the features and data samples.
        """
        outputs = unpack_gt_instances(batch_data_samples)
        (batch_gt_instances, batch_gt_instances_ignore,
         batch_img_metas) = outputs

        outs = self(img_feats, txt_feats)

        loss_inputs = outs + (batch_gt_instances, batch_img_metas,
                              batch_gt_instances_ignore)
        losses = self.loss_by_feat(*loss_inputs)

        predictions = self.predict_by_feat(*outs,
                                           batch_img_metas=batch_img_metas,
                                           cfg=proposal_cfg)
        return losses, predictions

    def forward(self, img_feats: Tuple[Tensor],
                txt_feats: Tensor, batch_inputs: Tensor = None) -> Tuple[List]:
        """Forward features from the upstream network."""
        return self.head_module(img_feats, txt_feats, batch_inputs=batch_inputs)

    def predict(self,
                img_feats: Tuple[Tensor],
                txt_feats: Tensor,
                batch_data_samples: SampleList,
                rescale: bool = False,
                batch_inputs: Tensor = None) -> InstanceList:
        """Perform forward propagation of the detection head and predict
        detection results on the features of the upstream network.
        """
        batch_img_metas = [
            data_samples.metainfo for data_samples in batch_data_samples
        ]
        outs = self(img_feats, txt_feats, batch_inputs=batch_inputs)
        predictions = self.predict_by_feat(*outs,
                                           batch_img_metas=batch_img_metas,
                                           rescale=rescale)
        return predictions

    def aug_test(self,
                 aug_batch_feats,
                 aug_batch_img_metas,
                 rescale=False,
                 with_ori_nms=False,
                 **kwargs):
        """Test function with test time augmentation."""
        raise NotImplementedError('aug_test is not implemented yet.')

    def loss_by_feat(
            self,
            cls_scores: Sequence[Tensor],
            bbox_preds: Sequence[Tensor],
            bbox_dist_preds: Sequence[Tensor],
            batch_gt_instances: Sequence[InstanceData],
            batch_img_metas: Sequence[dict],
            batch_gt_instances_ignore: OptInstanceList = None) -> dict:
        """Calculate the loss based on the features extracted by the detection
        head.

        Args:
            cls_scores (Sequence[Tensor]): Box scores for each scale level,
                each is a 4D-tensor, the channel number is
                num_priors * num_classes.
            bbox_preds (Sequence[Tensor]): Box energies / deltas for each scale
                level, each is a 4D-tensor, the channel number is
                num_priors * 4.
            bbox_dist_preds (Sequence[Tensor]): Box distribution logits for
                each scale level with shape (bs, reg_max + 1, H*W, 4).
            batch_gt_instances (list[:obj:`InstanceData`]): Batch of
                gt_instance. It usually includes ``bboxes`` and ``labels``
                attributes.
            batch_img_metas (list[dict]): Meta information of each image, e.g.,
                image size, scaling factor, etc.
            batch_gt_instances_ignore (list[:obj:`InstanceData`], optional):
                Batch of gt_instances_ignore. It includes ``bboxes`` attribute
                data that is ignored during training and testing.
                Defaults to None.
        Returns:
            dict[str, Tensor]: A dictionary of losses.
        """
        num_imgs = len(batch_img_metas)

        current_featmap_sizes = [
            cls_score.shape[2:] for cls_score in cls_scores
        ]
        # If the shape does not equal, generate new one
        if current_featmap_sizes != self.featmap_sizes_train:
            self.featmap_sizes_train = current_featmap_sizes

            mlvl_priors_with_stride = self.prior_generator.grid_priors(
                self.featmap_sizes_train,
                dtype=cls_scores[0].dtype,
                device=cls_scores[0].device,
                with_stride=True)

            self.num_level_priors = [len(n) for n in mlvl_priors_with_stride]
            self.flatten_priors_train = torch.cat(mlvl_priors_with_stride,
                                                  dim=0)
            self.stride_tensor = self.flatten_priors_train[..., [2]]

        # gt info
        gt_info = gt_instances_preprocess(batch_gt_instances, num_imgs)
        gt_labels = gt_info[:, :, :1]
        gt_bboxes = gt_info[:, :, 1:]  # xyxy
        pad_bbox_flag = (gt_bboxes.sum(-1, keepdim=True) > 0).float()

        # pred info
        flatten_cls_preds = [
            cls_pred.permute(0, 2, 3, 1).reshape(num_imgs, -1,
                                                 self.num_classes)
            for cls_pred in cls_scores
        ]
        flatten_pred_bboxes = [
            bbox_pred.permute(0, 2, 3, 1).reshape(num_imgs, -1, 4)
            for bbox_pred in bbox_preds
        ]
        # (bs, n, 4 * reg_max)
        flatten_pred_dists = [
            bbox_pred_org.reshape(num_imgs, -1, self.head_module.reg_max * 4)
            for bbox_pred_org in bbox_dist_preds
        ]

        flatten_dist_preds = torch.cat(flatten_pred_dists, dim=1)
        flatten_cls_preds = torch.cat(flatten_cls_preds, dim=1)
        flatten_pred_bboxes = torch.cat(flatten_pred_bboxes, dim=1)
        flatten_pred_bboxes = self.bbox_coder.decode(
            self.flatten_priors_train[..., :2], flatten_pred_bboxes,
            self.stride_tensor[..., 0])

        assigned_result = self.assigner(
            (flatten_pred_bboxes.detach()).type(gt_bboxes.dtype),
            flatten_cls_preds.detach().sigmoid(), self.flatten_priors_train,
            gt_labels, gt_bboxes, pad_bbox_flag)

        assigned_bboxes = assigned_result['assigned_bboxes']
        assigned_scores = assigned_result['assigned_scores']
        fg_mask_pre_prior = assigned_result['fg_mask_pre_prior']

        assigned_scores_sum = assigned_scores.sum().clamp(min=1)

        loss_cls = self.loss_cls(flatten_cls_preds, assigned_scores).sum()
        loss_cls /= assigned_scores_sum

        """
        覆盖率辅助损失（像素坐标）- 仅对“每个子描述在所有 proposal 上相似度最高”的 proposals 生效
        构建 top-match 掩码：从各尺度对比头缓存的 sim_obj_sub(B, N_l, C, K) 拼接 -> (B, N_all, C, K)，
        在 N_all 维上对每个 (B,C,K) 取 argmax，得到 top 的位置索引；将这些位置标记为 True。
        最终只对 (fg_mask_pre_prior & top_mask) 的 proposals 计算 aux：fg_mask_pre_prior从self.assigner中取出，top_mask是与子描述最匹配的选项
        注意：必须在 bbox /= stride 之前计算（像素尺度）
        """
        aux_cov_loss = flatten_pred_bboxes.new_tensor(0.0)
        if self.aux_cov_loss_weight > 0:
            # 收集所有尺度 last_sim（若细粒度路径未启用，可能为 None，则回退为全 False 掩码）
            sim_list = []
            for head in self.head_module.cls_contrasts:
                sim = getattr(head, '_last_sim_obj_sub', None)
                if sim is not None:
                    sim_list.append(sim)
            if len(sim_list) > 0:
                # 沿 N 维拼接，得到 (B, N_all, C, K)
                overall_sim = torch.cat(sim_list, dim=1)
                B, N_all, C, K = overall_sim.shape
                # 在 N_all 维对每个 (B,C,K) 取 argmax 索引
                _, argmax_idx = overall_sim.max(dim=1)  # (B, C, K)
                # 构造 top-match 掩码 (B, N_all)
                top_mask = torch.zeros((B, N_all), dtype=torch.bool, device=overall_sim.device)
                # 向量化 scatter：将 (B, C*K) 的索引打到 N_all 维
                idx_flat = argmax_idx.reshape(B, -1)  # (B, C*K)
                # 为了避免重复位置的覆盖问题，使用 scatter_ 或者逐 batch set True
                for b in range(B):
                    top_mask[b, idx_flat[b]] = True
            else:
                # 若没有缓存（例如未使用细粒度路径），则不选任何位置
                top_mask = (fg_mask_pre_prior > 0) & (fg_mask_pre_prior < 0)  # 全 False，同形状

            # 仅对既是正样本又是子描述 top-match 的 proposal 计算辅助损失
            final_mask = (fg_mask_pre_prior > 0) & top_mask
            if final_mask.any():
                pos_pred = flatten_pred_bboxes[final_mask]  # (P,4) xyxy in pixels
                pos_gt = assigned_bboxes[final_mask]        # (P,4) xyxy in pixels
                # intersection
                ix1 = torch.maximum(pos_pred[:, 0], pos_gt[:, 0])
                iy1 = torch.maximum(pos_pred[:, 1], pos_gt[:, 1])
                ix2 = torch.minimum(pos_pred[:, 2], pos_gt[:, 2])
                iy2 = torch.minimum(pos_pred[:, 3], pos_gt[:, 3])
                iw = (ix2 - ix1).clamp(min=0)
                ih = (iy2 - iy1).clamp(min=0)
                inter = iw * ih
                # pred area
                pw = (pos_pred[:, 2] - pos_pred[:, 0]).clamp(min=0)
                ph = (pos_pred[:, 3] - pos_pred[:, 1]).clamp(min=0)
                parea = (pw * ph).clamp_min(1e-6)
                coverage = inter / parea
                aux_cov_loss = (1.0 - coverage).mean()

        # rescale bbox
        assigned_bboxes /= self.stride_tensor
        flatten_pred_bboxes /= self.stride_tensor

        # select positive samples mask
        num_pos = fg_mask_pre_prior.sum()
        if num_pos > 0:
            # when num_pos > 0, assigned_scores_sum will >0, so the loss_bbox
            # will not report an error
            # iou loss
            prior_bbox_mask = fg_mask_pre_prior.unsqueeze(-1).repeat([1, 1, 4])
            pred_bboxes_pos = torch.masked_select(
                flatten_pred_bboxes, prior_bbox_mask).reshape([-1, 4])
            assigned_bboxes_pos = torch.masked_select(
                assigned_bboxes, prior_bbox_mask).reshape([-1, 4])
            bbox_weight = torch.masked_select(assigned_scores.sum(-1),
                                              fg_mask_pre_prior).unsqueeze(-1)
            loss_bbox = self.loss_bbox(
                pred_bboxes_pos, assigned_bboxes_pos,
                weight=bbox_weight) / assigned_scores_sum

            # dfl loss
            pred_dist_pos = flatten_dist_preds[fg_mask_pre_prior]
            assigned_ltrb = self.bbox_coder.encode(
                self.flatten_priors_train[..., :2] / self.stride_tensor,
                assigned_bboxes,
                max_dis=self.head_module.reg_max - 1,
                eps=0.01)
            assigned_ltrb_pos = torch.masked_select(
                assigned_ltrb, prior_bbox_mask).reshape([-1, 4])
            loss_dfl = self.loss_dfl(pred_dist_pos.reshape(
                -1, self.head_module.reg_max),
                assigned_ltrb_pos.reshape(-1),
                weight=bbox_weight.expand(-1,
                                          4).reshape(-1),
                avg_factor=assigned_scores_sum)
        else:
            loss_bbox = flatten_pred_bboxes.sum() * 0
            loss_dfl = flatten_pred_bboxes.sum() * 0
        if self.world_size == -1:
            _, world_size = get_dist_info()
        else:
            world_size = self.world_size

        # print(f'aux_cov_loss: {aux_cov_loss}')

        return dict(
            loss_cls=loss_cls * num_imgs * world_size,
            loss_bbox=loss_bbox * num_imgs * world_size,
            loss_dfl=loss_dfl * num_imgs * world_size,
            loss_aux_cov=(aux_cov_loss * self.aux_cov_loss_weight) * num_imgs * world_size,
        )

    def predict_by_feat(self,
                        cls_scores: List[Tensor],
                        bbox_preds: List[Tensor],
                        objectnesses: Optional[List[Tensor]] = None,
                        batch_img_metas: Optional[List[dict]] = None,
                        cfg: Optional[ConfigDict] = None,
                        rescale: bool = True,
                        with_nms: bool = True) -> List[InstanceData]:
        """Transform a batch of output features extracted by the head into
        bbox results.
        Args:
            cls_scores (list[Tensor]): Classification scores for all
                scale levels, each is a 4D-tensor, has shape
                (batch_size, num_priors * num_classes, H, W).
            bbox_preds (list[Tensor]): Box energies / deltas for all
                scale levels, each is a 4D-tensor, has shape
                (batch_size, num_priors * 4, H, W).
            objectnesses (list[Tensor], Optional): Score factor for
                all scale level, each is a 4D-tensor, has shape
                (batch_size, 1, H, W).
            batch_img_metas (list[dict], Optional): Batch image meta info.
                Defaults to None.
            cfg (ConfigDict, optional): Test / postprocessing
                configuration, if None, test_cfg would be used.
                Defaults to None.
            rescale (bool): If True, return boxes in original image space.
                Defaults to False.
            with_nms (bool): If True, do nms before return boxes.
                Defaults to True.

        Returns:
            list[:obj:`InstanceData`]: Object detection results of each image
            after the post process. Each item usually contains following keys.

            - scores (Tensor): Classification scores, has a shape
              (num_instance, )
            - labels (Tensor): Labels of bboxes, has a shape
              (num_instances, ).
            - bboxes (Tensor): Has a shape (num_instances, 4),
              the last dimension 4 arrange as (x1, y1, x2, y2).
        """
        assert len(cls_scores) == len(bbox_preds)
        if objectnesses is None:
            with_objectnesses = False
        else:
            with_objectnesses = True
            assert len(cls_scores) == len(objectnesses)

        cfg = self.test_cfg if cfg is None else cfg
        cfg = copy.deepcopy(cfg)

        # 推理时动态使用 cls_scores 的通道数作为类别数 k，避免硬编码 self.num_classes
        k = int(cls_scores[0].shape[1])
        multi_label = cfg.multi_label
        multi_label &= (k > 1)
        cfg.multi_label = multi_label

        num_imgs = len(batch_img_metas)
        featmap_sizes = [cls_score.shape[2:] for cls_score in cls_scores]

        # If the shape does not change, use the previous mlvl_priors
        if featmap_sizes != self.featmap_sizes:
            self.mlvl_priors = self.prior_generator.grid_priors(
                featmap_sizes,
                dtype=cls_scores[0].dtype,
                device=cls_scores[0].device)
            self.featmap_sizes = featmap_sizes
        flatten_priors = torch.cat(self.mlvl_priors)

        mlvl_strides = [
            flatten_priors.new_full(
                (featmap_size.numel() * self.num_base_priors,), stride) for
            featmap_size, stride in zip(featmap_sizes, self.featmap_strides)
        ]
        flatten_stride = torch.cat(mlvl_strides)

        # flatten cls_scores, bbox_preds and objectness
        # 根据每个 cls_score 本身的通道数动态 reshape 为 (num_imgs, -1, k)
        flatten_cls_scores = [
            cls_score.permute(0, 2, 3, 1).reshape(num_imgs, -1,
                                                 int(cls_score.shape[1]))
            for cls_score in cls_scores
        ]
        flatten_bbox_preds = [
            bbox_pred.permute(0, 2, 3, 1).reshape(num_imgs, -1, 4)
            for bbox_pred in bbox_preds
        ]

        flatten_cls_scores = torch.cat(flatten_cls_scores, dim=1).sigmoid()
        flatten_bbox_preds = torch.cat(flatten_bbox_preds, dim=1)
        flatten_decoded_bboxes = self.bbox_coder.decode(
            flatten_priors[None], flatten_bbox_preds, flatten_stride)

        if with_objectnesses:
            flatten_objectness = [
                objectness.permute(0, 2, 3, 1).reshape(num_imgs, -1)
                for objectness in objectnesses
            ]
            flatten_objectness = torch.cat(flatten_objectness, dim=1).sigmoid()
        else:
            flatten_objectness = [None for _ in range(num_imgs)]

        results_list = []
        for (bboxes, scores, objectness,
             img_meta) in zip(flatten_decoded_bboxes, flatten_cls_scores,
                              flatten_objectness, batch_img_metas):
            ori_shape = img_meta['ori_shape']
            scale_factor = img_meta['scale_factor']
            if 'pad_param' in img_meta:
                pad_param = img_meta['pad_param']
            else:
                pad_param = None

            score_thr = cfg.get('score_thr', -1)
            # yolox_style does not require the following operations
            if objectness is not None and score_thr > 0 and not cfg.get(
                    'yolox_style', False):
                conf_inds = objectness > score_thr
                bboxes = bboxes[conf_inds, :]
                scores = scores[conf_inds, :]
                objectness = objectness[conf_inds]

            if objectness is not None:
                # conf = obj_conf * cls_conf
                scores *= objectness[:, None]

            if scores.shape[0] == 0:
                empty_results = InstanceData()
                empty_results.bboxes = bboxes
                empty_results.scores = scores[:, 0]
                empty_results.labels = scores[:, 0].int()
                results_list.append(empty_results)
                continue

            nms_pre = cfg.get('nms_pre', 100000)
            if cfg.multi_label is False:
                scores, labels = scores.max(1, keepdim=True)
                scores, _, keep_idxs, results = filter_scores_and_topk(
                    scores,
                    score_thr,
                    nms_pre,
                    results=dict(labels=labels[:, 0]))
                labels = results['labels']
            else:
                scores, labels, keep_idxs, _ = filter_scores_and_topk(
                    scores, score_thr, nms_pre)

            results = InstanceData(scores=scores,
                                   labels=labels,
                                   bboxes=bboxes[keep_idxs])

            if rescale:
                if pad_param is not None:
                    results.bboxes -= results.bboxes.new_tensor([
                        pad_param[2], pad_param[0], pad_param[2], pad_param[0]
                    ])
                results.bboxes /= results.bboxes.new_tensor(
                    scale_factor).repeat((1, 2))

            if cfg.get('yolox_style', False):
                # do not need max_per_img
                cfg.max_per_img = len(results)

            results = self._bbox_post_process(results=results,
                                              cfg=cfg,
                                              rescale=False,
                                              with_nms=with_nms,
                                              img_meta=img_meta)
            results.bboxes[:, 0::2].clamp_(0, ori_shape[1])
            results.bboxes[:, 1::2].clamp_(0, ori_shape[0])

            results_list.append(results)
        return results_list


@MODELS.register_module()
class RepSDDFYOLOv8Head(YOLOv8Head):
    """
     Joint Space YOLOv8 Head, a reparameterization reform
    """

    def __init__(self, world_size=-1, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self.world_size = world_size

    """YOLO World v8 head."""

    def forward(self, img_feats: Tuple[Tensor]) -> Tuple[List]:
        """Forward features from the upstream network."""
        return self.head_module(img_feats)


# Backward-compatible Python aliases for legacy DOSOD code.
DOSODContrastiveHead_codfinetune = SDDFContrastiveHead
RepDOSODContrastiveHead_codfinetune = RepSDDFContrastiveHead
DOSODYOLOv8dHeadModule_codfinetune = SDDFYOLOv8HeadModule
RepDOSODYOLOv8dHeadModule_codfinetune = RepSDDFYOLOv8HeadModule
RepDOSODYOLOv8dHeadModuleDRobotics_codfinetune = (
    RepSDDFYOLOv8HeadModuleDRobotics)
DOSODYOLOv8Head_codfinetune = SDDFYOLOv8Head
RepDOSODYOLOv8Head_codfinetune = RepSDDFYOLOv8Head

# Backward-compatible registry aliases for legacy configs.
MODELS.register_module(
    name='DOSODContrastiveHead_codfinetune', module=SDDFContrastiveHead)
MODELS.register_module(
    name='RepDOSODContrastiveHead_codfinetune',
    module=RepSDDFContrastiveHead)
MODELS.register_module(
    name='DOSODYOLOv8dHeadModule_codfinetune',
    module=SDDFYOLOv8HeadModule)
MODELS.register_module(
    name='RepDOSODYOLOv8dHeadModule_codfinetune',
    module=RepSDDFYOLOv8HeadModule)
MODELS.register_module(
    name='RepDOSODYOLOv8dHeadModuleDRobotics_codfinetune',
    module=RepSDDFYOLOv8HeadModuleDRobotics)
MODELS.register_module(
    name='DOSODYOLOv8Head_codfinetune', module=SDDFYOLOv8Head)
MODELS.register_module(
    name='RepDOSODYOLOv8Head_codfinetune', module=RepSDDFYOLOv8Head)
