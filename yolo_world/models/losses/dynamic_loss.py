# Copyright (c) Tencent Inc. All rights reserved.
from typing import Optional

import torch
import torch.nn as nn
from torch import Tensor
from mmdet.models.losses.mse_loss import mse_loss
from mmyolo.registry import MODELS 
import torch.nn.functional as F
from typing import List, Sequence, Tuple, Union 

@MODELS.register_module()
class CoVMSELoss(nn.Module):
    """
    变异系数均方误差损失（Coefficient of Variation MSE Loss）。

    主要职责：
    - 计算预测值的变异系数（标准差/均值）与目标值（零）之间的均方误差。
    - 用于正则化预测值的分布，促进预测的稳定性和一致性。
    - 通过最小化变异系数来减少预测的方差，提高模型的鲁棒性。

    方法约定：
    - forward(pred, weight=None, avg_factor=None, reduction_override=None) -> Tensor: 计算损失值。
    """

    def __init__(self,
                 dim: int = 0,
                 reduction: str = 'mean',
                 loss_weight: float = 1.0,
                 eps: float = 1e-6) -> None:
        """
        初始化变异系数均方误差损失。

        输入：
        - dim (int): 计算统计量的维度，默认为 0。
        - reduction (str): 损失的归约方式，可选 'mean'、'sum'、'none'。
        - loss_weight (float): 损失权重，用于平衡不同损失项的重要性。
        - eps (float): 数值稳定性的小量，防止除零错误。

        行为：
        - 调用父类初始化。
        - 保存各个参数用于前向传播中的损失计算。
        """
        super().__init__()
        self.dim = dim
        self.reduction = reduction
        self.loss_weight = loss_weight
        self.eps = eps

    def forward(self,
                pred: Tensor,
                weight: Optional[Tensor] = None,
                avg_factor: Optional[int] = None,
                reduction_override: Optional[str] = None) -> Tensor:
        """
        前向传播：计算变异系数均方误差损失。

        输入：
        - pred (Tensor): 预测值张量，形状任意。
        - weight (Optional[Tensor]): 损失权重张量，与预测值形状兼容。
        - avg_factor (Optional[int]): 平均因子，用于损失归一化。
        - reduction_override (Optional[str]): 覆盖默认的归约方式。

        输出：
        - Tensor: 计算得到的损失值。

        行为：
        - 计算预测值在指定维度上的变异系数（标准差/均值）。
        - 以零张量作为目标值，计算变异系数与目标的均方误差。
        - 应用损失权重并根据归约方式返回最终损失。
        - 通过最小化变异系数来促进预测值的稳定性。
        """
        assert reduction_override in (None, 'none', 'mean', 'sum')
        reduction = (
            reduction_override if reduction_override else self.reduction)
        cov = pred.std(self.dim) / pred.mean(self.dim).clamp(min=self.eps)
        target = torch.zeros_like(cov)
        loss = self.loss_weight * mse_loss(
            cov, target, weight, reduction=reduction, avg_factor=avg_factor)
        return loss


@MODELS.register_module()
class JEPALoss(nn.Module):
    """
    JEPA损失函数（Joint-Embedding Predictive Architecture Loss）。

    主要职责：
    - 计算预测特征与目标特征之间的归一化平滑L1损失。
    - 通过掩码机制选择性地计算有效区域的损失。
    - 促进特征的表示学习和预测一致性。

    方法约定：
    - forward(pred_feats, tar_feats, tar_masks) -> Tensor: 计算损失值。
    """

    def __init__(self,
                 dim: int = 1,
                 reduction: str = 'none',
                 loss_weight: float = 1.0,
                 eps: float = 1e-8) -> None:
        """
        初始化JEPA损失函数。

        输入：
        - dim (int): 归一化计算的维度，默认为 1。
        - reduction (str): 损失的归约方式，默认为 'none'。
        - loss_weight (float): 损失权重，用于平衡不同损失项的重要性。
        - eps (float): 数值稳定性的小量，防止除零错误。

        行为：
        - 调用父类初始化。
        - 保存各个参数用于前向传播中的损失计算。
        """
        super().__init__()
        self.dim = dim
        self.reduction = reduction
        self.loss_weight = loss_weight
        self.eps = eps

    def forward(self,
                pred_feats: Tuple[Tensor],
                tar_feats: Tensor,
                tar_masks: Tensor,) -> Tensor:
        """
        前向传播：计算JEPA损失。

        输入：
        - pred_feats (Tuple[Tensor]): 预测特征张量。
        - tar_feats (Tensor): 目标特征张量。
        - tar_masks (Tensor): 目标掩码张量，指示有效区域。

        输出：
        - Tensor: 计算得到的损失值。

        行为：
        - 对预测特征和目标特征进行L2归一化（L2 normalization，即每个特征向量除以其自身的L2范数，使其模长为1）。
        - 计算归一化特征之间的平滑L1损失（Smooth L1 Loss，一种介于L1损失和L2损失之间的损失函数，对小误差使用L2损失，对大误差使用L1损失，提升鲁棒性）。
        - 使用掩码选择有效区域，计算平均损失。
        - 应用损失权重返回最终损失。
        """
        
        t = F.normalize(tar_feats, dim=self.dim)
        p = F.normalize(pred_feats, dim=self.dim)
        loss = F.smooth_l1_loss(p, t, reduction=self.reduction).sum(axis=self.dim, keepdim=True) # (B, 1, H, W)
        loss = loss.mul_(tar_masks).sum() / (tar_masks.sum() + self.eps)
        return loss * self.loss_weight
    

@MODELS.register_module()
class VICRegLoss(nn.Module):
    """
    VICReg损失函数（Variance-Invariance-Covariance Regularization Loss）。

    主要职责：
    - 实现VICReg自监督学习损失，包含不变性、方差和协方差三个组件。
    - 不变性损失：最小化预测特征和目标特征均值之间的差异。
    - 方差损失：确保特征维度保持足够的方差，防止模式崩溃。
    - 协方差损失：减少特征维度间的相关性，促进特征去相关。

    方法约定：
    - forward(pred_feats, tar_feats, tar_masks) -> Tensor: 计算损失值。
    """

    def __init__(self,
                 dim: int = 1,
                 loss_weight: float = 1.0,
                 eps: float = 1e-6) -> None:
        """
        初始化VICReg损失函数。

        输入：
        - dim (int): 特征维度，默认为 1。
        - loss_weight (float): 损失权重，用于平衡不同损失项的重要性。
        - eps (float): 数值稳定性的小量，防止除零错误。

        行为：
        - 调用父类初始化。
        - 保存各个参数用于前向传播中的损失计算。
        - 初始化批量归一化层为None，将在前向传播中动态创建。
        """
        super().__init__()
        self.dim = dim
        self.loss_weight = loss_weight
        self.eps = eps
        self.bn = None


    def forward(self,
                pred_feats: Tuple[Tensor],
                tar_feats: Tensor,
                tar_masks: Tensor,) -> Tensor:
        """
        前向传播：计算VICReg损失。

        输入：
        - pred_feats (Tuple[Tensor]): 预测特征张量，形状为 (B, C, H, W)。
        - tar_feats (Tensor): 目标特征张量，形状为 (B, C, H, W)。
        - tar_masks (Tensor): 目标掩码张量，指示有效区域。

        输出：
        - Tensor: 计算得到的损失值。

        行为：
        - 动态创建批量归一化层对特征进行标准化。
        - 将特征重塑为二维张量便于统计计算。
        - 不变性损失：计算预测和目标特征均值的MSE损失。
        - 方差损失：确保特征标准差不小于1，防止模式崩溃。
        - 协方差损失：最小化特征维度间的非对角协方差。
        - 返回加权组合的总损失（5*不变性 + 5*方差 + 1*协方差）。
        """

        bs, dim, h, w = pred_feats.shape
        
        # 创建一个BN层
        if self.bn is None:
            self.bn = nn.BatchNorm2d(
                num_features=dim,  # 归一化通道数
                affine=False,              # 不学习缩放和偏移参数 
                track_running_stats=False   # 不追踪均值和方差
            ).to(pred_feats.device) 

        np = h * w # 计算每个样本的像素数量

        # 预测特征和目标特征的归一化
        pred_feats = self.bn(pred_feats)
        tar_feats = self.bn(tar_feats)

        # 将通道维度移到最后一维方便展平
        pred_feats_flat = pred_feats.permute(0, 2, 3, 1).reshape(-1, dim)  # [B*H*W, C]
        tar_feats_flat = tar_feats.permute(0, 2, 3, 1).reshape(-1, dim)  # [B*H*W, C]
        
        # 沿第0维计算每个通道的均值
        mean_pred_feats = pred_feats_flat.mean(dim=0)
        mean_tar_feats = tar_feats_flat.mean(dim=0)

        # 以MSE来作为不变性损失
        invariance_loss = F.mse_loss(mean_pred_feats, mean_tar_feats)

        # var(dim=0)计算每个通道的方差，加入一个eps防止数值不稳定，然后开方
        # 这里的每个通道指的是不同样本中同一个维度的值
        std_pred_feats = torch.sqrt(pred_feats_flat.var(dim=0) + self.eps)
        std_tar_feats = torch.sqrt(tar_feats_flat.var(dim=0) + self.eps)

        # 标准差小于1产生正损失，所以是鼓励标准差不小于1，这里主要是因为通过鼓励不同样本中同一个维度的标准差较大，从而让每个维度都可以承载丰富且有意义的信息
        variance_loss = (
            F.relu(1.0 - std_pred_feats).mean() +  
            F.relu(1.0 - std_tar_feats).mean()   
        )
        
        # 减去均值得到零均值特征
        pred_feats_centered = pred_feats_flat - mean_pred_feats.unsqueeze(0)
        tar_feats_centered = tar_feats_flat - mean_tar_feats.unsqueeze(0)

        # 矩阵乘法计算协方差，除以(bs * np - 1)进行标准化
        cov_pred_feats = (pred_feats_centered.T @ pred_feats_centered) / (bs * np - 1)
        cov_tar_feats = (tar_feats_centered.T @ tar_feats_centered) / (bs * np - 1)

        # 这里的损失值是对所有非对角元素平方求和再归一化，这里的操作实际上是对一个样本中所有的维度计算方差及协方差
        # 对角线上的是方差，非对角线上的就是协方差，这里是想让协方差越小越好，因为更小的协方差意味着相关性越低，信息的冗余越少
        cov_loss = (
            cov_pred_feats.fill_diagonal_(0.0).pow(2).sum() / dim + 
            cov_tar_feats.fill_diagonal_(0.0).pow(2).sum() / dim   
        )

       
        
        return 5 * self.loss_weight * invariance_loss + 5 * self.loss_weight * variance_loss + self.loss_weight * cov_loss
        # return  5 * self.loss_weight * variance_loss + self.loss_weight * cov_loss
        # return  self.loss_weight * cov_loss
   