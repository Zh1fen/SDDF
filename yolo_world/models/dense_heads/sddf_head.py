import copy
import math
from typing import List, Optional, Sequence, Tuple, Union

import torch
import torch.nn as nn
import torch.nn.functional as F
from mmcv.cnn import ConvModule
from mmdet.models.utils import (filter_scores_and_topk, multi_apply,
                                unpack_gt_instances)
from mmdet.structures import SampleList
from mmdet.utils import InstanceList, OptInstanceList
from mmengine.config import ConfigDict
from mmengine.dist import get_dist_info
from mmengine.structures import InstanceData
from mmyolo.models.dense_heads import YOLOv8Head, YOLOv8HeadModule
from mmyolo.models.utils import gt_instances_preprocess
from mmyolo.registry import MODELS
from torch import Tensor
from torch.nn.modules.batchnorm import _BatchNorm

from .sddf_contrastive_head import (RepSDDFContrastiveHead,
                                    SDDFContrastiveHead)
from .sddf_text_bank import SDDFTextBankMixin


@MODELS.register_module()
class SDDFYOLOv8HeadModule(SDDFTextBankMixin, YOLOv8HeadModule):
    """YOLOv8 head module with SDDF text fusion and SF-GLU gating.

    Args:
        text_embed_dims: Input text embedding dimension.
        joint_space_dims: Shared image-text embedding dimension.
        num_text_joint_learning_layers: Number of text projection layers.
        freeze_all: Whether to freeze the complete head module.
        freeze_text: Whether to freeze the text projection layers.
        svd_enable: Whether to deduplicate subtext embeddings with SVD.
        svd_cfg: Parameters for SVD-based subtext deduplication.
        sfglu_d_temp: Distance temperature used by SF-GLU.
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
                 sfglu_d_temp: float = 1.0,
                 **kwargs) -> None:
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
        self.sfglu_d_temp = float(sfglu_d_temp)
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
        # Keep the historical attribute name for checkpoint compatibility.
        # Each convolution maps the SF-GLU saliency map to one feature level.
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
            # SF-GLU projection for this feature level: 1 -> in_channels[i].
            self.gate_convs_glu.append(
                nn.Conv2d(1, self.in_channels[i], kernel_size=1, stride=1,
                          padding=0))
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
        return self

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
        return multi_apply(self.forward_single, level_ids, img_feats, w_list,
                           self.cls_preds, self.reg_preds,
                           self.cls_contrasts)

    def forward_text(self, text_embeddings: Tensor) -> Tuple[Tensor]:
        """Project text embeddings into the shared feature space."""
        if self.num_text_joint_learning_layers > 0:
            for i in range(self.num_text_joint_learning_layers):
                text_embeddings = self.text_mlp[i](text_embeddings)

        return text_embeddings

    def _apply_sfglu_gate(self, level_id: int, img_feat: Tensor, cls_logit: Tensor,
                          detach_signal: bool = True,
                          d_temp: float = 3.0,
                          eps: float = 1e-8) -> Tensor:
        """Apply spatially focused GLU gating to regression features.

        The most salient classification position is used as the spatial
        anchor. Pixel-space distance from that anchor modulates a learned
        per-channel gate.

        Args:
            level_id: 当前特征层 id，用于选择对应的 1x1 门控卷积
            img_feat: (B, C_in, H, W)
            cls_logit: (B, C, H, W)
            detach_signal: 是否对 S 及其派生量（d）进行 detach，避免正反馈
            d_temp: Temperature applied to the pixel-space distance.
            eps: Numerical stability constant.
        """
        B, _, H, W = img_feat.shape

        # ----- (1) 语义显著图 S -----
        S = cls_logit.sigmoid().max(dim=1, keepdim=True)[0]  # (B,1,H,W)
        if detach_signal:
            S = S.detach()

        idx = S.view(B, -1).argmax(dim=1)
        cy = (idx // W).to(img_feat.dtype)
        cx = (idx %  W).to(img_feat.dtype)

        # Compute the pixel-space Euclidean distance to the anchor.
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

    def forward_single(self, level_id: int, img_feat: Tensor, txt_feat: Tensor,
                       cls_pred: nn.ModuleList, reg_pred: nn.ModuleList,
                       cls_contrast: nn.ModuleList) -> Tuple:
        """Forward feature of a single scale level."""
        b, _, h, w = img_feat.shape
        cls_embed = cls_pred(img_feat)
        global_img_raw = img_feat.mean(dim=(2, 3))  # (B, C_in)
        global_img = self.global_img_projs[level_id](global_img_raw)  # (B, joint_space_dims)
        global_img = F.normalize(global_img, dim=-1)
        cls_logit = cls_contrast(cls_embed, txt_feat, global_img)

        img_feat_for_reg = self._apply_sfglu_gate(
            level_id,
            img_feat,
            cls_logit,
            d_temp=self.sfglu_d_temp,
            detach_signal=True,
        )

        bbox_dist_preds = reg_pred(img_feat_for_reg)
        if self.reg_max > 1:
            bbox_dist_preds = bbox_dist_preds.reshape(
                [-1, 4, self.reg_max, h * w]).permute(0, 3, 1, 2)

            # TODO: The get_flops script cannot handle the situation of
            #  matmul, and needs to be fixed later
            # bbox_preds = bbox_dist_preds.softmax(3).matmul(self.proj)
            bbox_preds = bbox_dist_preds.softmax(3).matmul(
                self.proj.view([-1, 1])).squeeze(-1)
            bbox_preds = bbox_preds.transpose(1, 2).reshape(b, -1, h, w)
        else:
            bbox_preds = bbox_dist_preds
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

        return multi_apply(self.forward_single, img_feats, self.cls_preds,
                           self.reg_preds, self.cls_contrasts)

    def forward_single(self, img_feat: Tensor, cls_pred: nn.ModuleList,
                       reg_pred: nn.ModuleList,
                       cls_contrast: nn.ModuleList) -> Tuple:
        """Forward feature of a single scale level."""
        b, _, h, w = img_feat.shape
        cls_embed = cls_pred(img_feat)
        cls_logit = cls_contrast(cls_embed)
        bbox_dist_preds = reg_pred(img_feat)
        if self.reg_max > 1:
            bbox_dist_preds = bbox_dist_preds.reshape(
                [-1, 4, self.reg_max, h * w]).permute(0, 3, 1, 2)

            # TODO: The get_flops script cannot handle the situation of
            #  matmul, and needs to be fixed later
            # bbox_preds = bbox_dist_preds.softmax(3).matmul(self.proj)
            bbox_preds = bbox_dist_preds.softmax(3).matmul(
                self.proj.view([-1, 1])).squeeze(-1)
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
        self.proj_conv = nn.Conv2d(
            in_channels=self.reg_max, out_channels=1, kernel_size=1,
            padding=0, bias=False)
        self.proj_conv.weight.data = proj[None, :, None, None]
        self.proj_conv.weight.requires_grad = False

    def forward(self, img_feats: Tuple[Tensor]) -> Tuple[List]:
        """Forward features from the upstream network."""
        assert len(img_feats) == self.num_levels

        return multi_apply(self.forward_single, img_feats, self.cls_preds,
                           self.reg_preds, self.cls_contrasts)

    def forward_single(self, img_feat: Tensor, cls_pred: nn.ModuleList,
                       reg_pred: nn.ModuleList,
                       cls_contrast: nn.ModuleList) -> Tuple:
        """Forward feature of a single scale level."""
        b, _, h, w = img_feat.shape
        cls_embed = cls_pred(img_feat)
        cls_logit = cls_contrast(cls_embed)
        bbox_dist_preds = reg_pred(img_feat)
        if self.reg_max > 1:
            # RDK X5-friendly distribution projection.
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

            bbox_preds = torch.concat([
                bbox_dist_preds_0, bbox_dist_preds_1, bbox_dist_preds_2,
                bbox_dist_preds_3
            ], dim=1)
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
        最终只对 (fg_mask_pre_prior & top_mask) 的 proposals 计算 aux。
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
