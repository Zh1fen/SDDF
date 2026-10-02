# Copyright (c) Tencent Inc. All rights reserved.
import torch.nn as nn
from torch import Tensor
from .block_2d import Block2D, Learned2DPositionalEmbedding
from timm.models.layers import LayerNorm2d
from mmengine.model import BaseModule
from typing import List, Sequence, Tuple, Union
from mmdet.utils import (ConfigType, OptConfigType, OptInstanceList,
                         OptMultiConfig)
from mmengine.model import BaseModule
from .ttt_mlp_2d import TTTConfig
from mmcv.cnn import ConvModule
from mmyolo.registry import MODELS, TASK_UTILS
from mmengine.dist import get_dist_info



@MODELS.register_module()
class Conv_Predictor(BaseModule): 
    """
    用于自监督预训练的卷积预测器。

    主要职责：
    - 实现基于卷积的特征预测器，用于自监督学习任务。
    - 支持深度可分离卷积和标准卷积两种模式。
    - 集成JEPA损失和VICReg损失计算。
    - 根据输入通道数自动分配损失名称（l_、m_、h_前缀）。

    方法约定：
    - forward(x) -> Tensor: 前向传播预测特征。
    - loss(con_feats_m, tar_feats, tar_masks, batch_data_samples) -> dict: 计算损失。

    Args:
        in_channels (Union[int, Sequence]): 输入特征图的通道数
        img_size (Union[int, Sequence]): 图像尺寸
        batch_size (Union[int, Sequence]): 批次大小
        n_layers (int): 卷积层数，默认3
        dw_sep_conv (bool): 是否使用深度可分离卷积，默认False
        loss_jepa (OptMultiConfig): JEPA损失配置
        loss_vicreg (OptMultiConfig): VICReg损失配置，可选
    """

    def __init__(self,
                 in_channels: Union[int, Sequence],
                 img_size: Union[int, Sequence],
                 batch_size: Union[int, Sequence],
                 n_layers: int = 3,
                 dw_sep_conv: bool = False,
                 loss_jepa: OptMultiConfig = None,
                 loss_vicreg: OptMultiConfig = None,
                 init_cfg: OptMultiConfig = None) -> None:
        """
        初始化卷积预测器。

        输入：
        - in_channels (Union[int, Sequence]): 输入特征图的通道数。
        - img_size (Union[int, Sequence]): 图像尺寸。
        - batch_size (Union[int, Sequence]): 批次大小。
        - n_layers (int): 卷积层数，默认为 3。
        - dw_sep_conv (bool): 是否使用深度可分离卷积，默认为 False。
        - loss_jepa (OptMultiConfig): JEPA损失配置。
        - loss_vicreg (OptMultiConfig): VICReg损失配置，可选。
        - init_cfg (OptMultiConfig): 初始化配置。

        行为：
        - 调用父类初始化。
        - 保存配置参数。
        - 初始化卷积层结构。
        - 构建损失函数模块。
        """
        
        super().__init__(init_cfg)
        self.in_channels = in_channels
        self.img_size = img_size
        self.batch_size = batch_size
        self.n_layers = n_layers
        self.dw_sep_conv = dw_sep_conv
        self.act_cfg = dict(type='ReLU', inplace=True)
        self.norm_cls = dict(type="BN")
        self._init_layers()
        self.loss_jepa = MODELS.build(loss_jepa)
        if loss_vicreg is not None:
            self.loss_vicreg = MODELS.build(loss_vicreg)
        else:
            self.loss_vicreg = None

        
    def _init_layers(self) -> None:
        """
        初始化卷积层结构。

        行为：
        - 根据dw_sep_conv参数选择卷积类型。
        - False时使用深度可分离卷积（深度卷积+逐点卷积）。
        - True时使用标准3x3卷积。
        - 构建n_layers层的卷积网络。
        """
        self.pred_layers = nn.ModuleList()
        """initialize conv layers in Predictor."""

        for _ in range(self.n_layers):
            if not self.dw_sep_conv:
                # Depthwise separable convolution
                self.pred_layers.append(nn.Sequential(nn.Conv2d(in_channels=self.in_channels, 
                                            out_channels=self.in_channels, 
                                            kernel_size=3,
                                            padding='same',
                                            groups=self.in_channels),
                                            ConvModule(in_channels=self.in_channels,
                                            out_channels=self.in_channels,
                                            kernel_size=1,
                                            stride=1,
                                            padding='same',
                                            norm_cfg=self.norm_cls,
                                            act_cfg=self.act_cfg))
                                            )
            else:
                self.pred_layers.append(nn.Sequential(ConvModule(in_channels=self.in_channels,
                                            out_channels=self.in_channels,
                                            kernel_size=3,
                                            stride=1,
                                            padding='same',
                                            norm_cfg=self.norm_cls,
                                            act_cfg=self.act_cfg)))


    
    def init_weights(self, prior_prob=0.01):
        """
        初始化预测器的权重和偏置。

        输入：
        - prior_prob (float): 先验概率，默认为 0.01。

        行为：
        - 调用父类权重初始化。
        - 对于深度可分离卷积，将深度卷积的偏置重置为零。
        """
        super().init_weights()
        if not self.dw_sep_conv:
            for pred_layer in self.pred_layers:
                pred_layer[0].bias.data[:] = 0.0  # reset bias
        
         
    def forward(self, x: Tensor) -> Tensor:
        """
        前向传播：预测特征。

        输入：
        - x (Tensor): 输入特征张量。

        输出：
        - Tensor: 预测的特征张量。

        行为：
        - 逐层通过卷积层处理输入特征。
        - 保持特征的空间尺寸和通道数不变。
        """

        for idx in range(len(self.pred_layers)):
            x = self.pred_layers[idx](x)

        return x
    
    def loss(self, con_feats_m: Tuple[Tensor], tar_feats: Tensor, tar_masks: Tensor,
             batch_data_samples: Union[list, dict]) -> dict:
        """
        计算预测器的前向传播和损失。

        输入：
        - con_feats_m (Tuple[Tensor]): 上下文特征张量。
        - tar_feats (Tensor): 目标特征张量。
        - tar_masks (Tensor): 目标掩码张量。
        - batch_data_samples (Union[list, dict]): 批次数据样本。

        输出：
        - dict: 损失字典，包含JEPA损失和可选的VICReg损失。

        行为：
        - 通过预测器前向传播处理上下文特征。
        - 计算JEPA损失，衡量预测特征与目标特征的一致性。
        - 如果配置了VICReg损失，则计算VICReg损失。
        - 根据输入通道数自动分配损失名称前缀（l_/m_/h_）。
        - 应用世界大小缩放损失以适应分布式训练。
        """
        _, world_size = get_dist_info()

        outs = self(con_feats_m) # 这个调用的是forward的方法
       
        jepa_loss = self.loss_jepa(outs, tar_feats, tar_masks)

        if self.loss_vicreg is not None:
            vicreg_loss = self.loss_vicreg(outs, tar_feats, tar_masks)
        
            if self.in_channels == 128:
                return dict(l_loss_jepa = jepa_loss * con_feats_m.shape[0] * world_size, l_loss_vicreg = vicreg_loss * con_feats_m.shape[0] * world_size)
            elif self.in_channels == 256: 
                return dict(m_loss_jepa = jepa_loss * con_feats_m.shape[0] * world_size, m_loss_vicreg = vicreg_loss * con_feats_m.shape[0] * world_size)
            else:
                return dict(h_loss_jepa = jepa_loss * con_feats_m.shape[0] * world_size, h_loss_vicreg = vicreg_loss * con_feats_m.shape[0] * world_size)
        
        else:
            if self.in_channels == 128: # l的分辨率最高，所以通道数最少
                return dict(l_loss_jepa = jepa_loss * con_feats_m.shape[0] * world_size)
            elif self.in_channels == 256: 
                return dict(m_loss_jepa = jepa_loss * con_feats_m.shape[0] * world_size)
            else:
                return dict(h_loss_jepa = jepa_loss * con_feats_m.shape[0] * world_size)
        # Fast version
        
