# Copyright (c) Tencent Inc. All rights reserved.
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor
from typing import List, Sequence, Tuple, Union

from mmengine.model import BaseModule
from mmdet.utils import (ConfigType, OptConfigType, OptInstanceList,
                         OptMultiConfig)
from mmcv.cnn import ConvModule
from mmyolo.registry import MODELS, TASK_UTILS
from mmengine.dist import get_dist_info
from timm.models.layers import LayerNorm2d

@MODELS.register_module()
class MoE_Predictor(BaseModule):
    """Mixture of Experts Predictor with Linear experts for multi-scale feature maps.
    
    Uses MoE architecture with Linear experts and variance/covariance based gating
    mechanism to select experts that produce features with smaller variance and 
    covariance for reconstruction tasks.

    Args:
        in_channels (Sequence[int]): Number of channels for each scale feature map
        num_scales (int): Number of feature scales, default is 3
        num_experts (int): Number of expert networks per scale
        top_k (int): Number of top experts to select for each scale
        img_size (Union[int, Sequence]): Size of input images
        batch_size (int): Batch size for training
        hidden_dim (int): Hidden dimension for Linear layers
        loss_jepa (OptMultiConfig): Configuration for JEPA loss
        loss_vicreg (OptMultiConfig): Configuration for VICReg loss
        init_cfg (OptMultiConfig): Initialization config dict
    """

    def __init__(self,
                 in_channels: Sequence[int],
                 num_scales: int = 3,
                 num_experts: int = 4,
                 top_k: int = 2,
                 img_size: Union[int, Sequence] = 80,
                 batch_size: int = 32,
                 hidden_dim: int = 256,
                 loss_jepa: OptMultiConfig = None,
                 loss_vicreg: OptMultiConfig = None,
                 init_cfg: OptMultiConfig = None) -> None:
        
        super().__init__(init_cfg)
        self.in_channels = in_channels
        self.num_scales = num_scales
        self.num_experts = num_experts
        self.top_k = top_k
        self.img_size = img_size
        self.batch_size = batch_size
        self.hidden_dim = hidden_dim
        # Validate input channels match number of scales
        assert len(in_channels) == num_scales, \
            f"in_channels length ({len(in_channels)}) must match num_scales ({num_scales})"
        # Initialize experts and gating networks for each scale
        self.experts = nn.ModuleList()  # experts[scale][expert_id]
        self.gates = nn.ModuleList()    # gates[scale]
        self._init_layers()
        # Loss functions
        self.loss_jepa = MODELS.build(loss_jepa)
        self.loss_vicreg = MODELS.build(loss_vicreg) if loss_vicreg is not None else None

    def _init_layers(self) -> None:
        """Initialize Linear experts and gating networks for each feature scale"""
        for scale in range(self.num_scales):
            channels = self.in_channels[scale]
            
            # Create Linear experts for current scale
            scale_experts = nn.ModuleList()
            for _ in range(self.num_experts):
                # Each expert is a 3-layer Linear network with LayerNorm
                expert = nn.Sequential(
                    nn.Linear(channels, self.hidden_dim),
                    nn.LayerNorm(self.hidden_dim),
                    nn.ReLU(inplace=True),
                    nn.Linear(self.hidden_dim, channels),
                    nn.LayerNorm(channels),
                )
                scale_experts.append(expert)
            self.experts.append(scale_experts)
            
            # Create gating network for current scale
            # Gating network considers both features and their statistics
            gate = nn.Sequential(nn.Linear(channels, self.num_experts))

            self.gates.append(gate)

    def init_weights(self, prior_prob=0.01) -> None:
        """Initialize the weights of the predictor"""
        super().init_weights()
        
        # Initialize experts
        for scale_experts in self.experts:
            for expert in scale_experts:
                for m in expert.modules():
                    if isinstance(m, nn.Linear):
                        nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
                        if m.bias is not None:
                            nn.init.zeros_(m.bias)
                    elif isinstance(m, nn.LayerNorm):
                        nn.init.ones_(m.weight)
                        nn.init.zeros_(m.bias)
        
        # Initialize gates
        for gate in self.gates:
            for m in gate.modules():
                if isinstance(m, nn.Linear):
                    nn.init.normal_(m.weight, std=0.01)
                    if m.bias is not None:
                        nn.init.zeros_(m.bias)

    def _compute_statistics(self, x: Tensor) -> Tuple[Tensor, Tensor]:
        """Compute channel-wise variance and covariance of features"""
        B, N, C  = x.shape
        # Compute variance
        var = torch.var(x, dim=1, keepdim=True)  # (B, 1, C)
        # Compute covariance
        x_centered = x - torch.mean(x, dim=1, keepdim=True)

        cov_per_channel = torch.sum(x_centered **2, dim=1, keepdim=True) / (N - 1)  # (B, 1, C)
        
        return var, cov_per_channel

    def _gating_with_statistics(self, x: Tensor, scale: int) -> Tuple[Tensor, Tensor]:
        """Gating mechanism that considers feature statistics (variance and covariance)"""
        B, N, C  = x.shape

        x_flat = x.mean(dim=1)  # Global average over spatial dimensions (B, C)
        
        # Compute feature statistics
        var, cov = self._compute_statistics(x)

        sorted_stats, _ = torch.sort(var + cov, dim=2, descending=True)  # (B,1,C)
        
        expert_groups = sorted_stats.unfold(
            dimension=2,  
            size=C // self.num_experts, 
            step=C // self.num_experts   
        )  
        # (B,1,num_experts, channels_per_expert) ¡ú (B,1,num_experts)
        
        stats_score = torch.exp(-torch.mean(expert_groups, dim=3))  # (B,1,num_experts)

        gate_weights = self.gates[scale](x_flat)  # (B, num_experts)
        gate_weights = gate_weights.unsqueeze(1)  # (B,1,num_experts)
        gate_weights = gate_weights * stats_score  # (B,1,num_experts)

        gate_weights = F.softmax(gate_weights.squeeze(1), dim=-1)  # Re-normalize
        
        # Select top-k experts
        topk_weights, topk_indices = torch.topk(gate_weights, self.top_k, dim=1)
        
        return topk_weights, topk_indices

    def forward(self, x: List[Tensor]) -> List[Tensor]:
        """Forward pass through the Linear MoE predictor
        
        Args:
            features (List[Tensor]): List of feature maps for each scale
            
        Returns:
            List[Tensor]: Predicted feature maps for each scale
        """
        assert len(x) == self.num_scales, \
            f"Number of input features ({len(x)}) must match num_scales ({self.num_scales})"
        
        outputs = []
        
        for scale, fea in enumerate(x):
            batch_size, channels, height, width = fea.shape
            # Reshape for linear processing
            fea_reshaped = fea.permute(0, 2, 3, 1).reshape(batch_size, height * width, channels)  # (B, N, C)
            # Get top-k experts for current scale and features
            topk_weights, topk_indices = self._gating_with_statistics(fea_reshaped, scale)
            
            # Collect outputs from all experts
            expert_outputs = []
            for expert_id in range(self.num_experts):
                # Apply expert to each spatial position
                expert_out = self.experts[scale][expert_id](fea_reshaped)  # (B, N, C)
                expert_outputs.append(expert_out)
            
            # Stack expert outputs: (B, N, C) -> (num_experts, B, N, C)
            expert_outputs = torch.stack(expert_outputs, dim=0)
            
            # Prepare indices for gathering top-k experts
            # Reshape indices for gathering: (B, k) -> (B, k, 1, 1)
            topk_indices = topk_indices.unsqueeze(-1).unsqueeze(-1)
            topk_indices = topk_indices.expand(-1, self.top_k, height * width, channels)
            
            # Gather top-k expert outputs: (B, k, N, C)
            selected_outputs = torch.gather(expert_outputs.permute(1, 0, 2, 3),  # (B, num_experts, N, C)
                                           1, 
                                           topk_indices)
            
            # Reshape weights for broadcasting: (B, k) -> (B, k, 1, 1)
            topk_weights = topk_weights.unsqueeze(-1).unsqueeze(-1)
            
            # Weighted sum of expert outputs
            weighted_output = (selected_outputs * topk_weights).sum(dim=1)  # (B, N, C)
            
            # Reshape back to original feature map shape
            weighted_output = weighted_output.reshape(batch_size, height, width, channels).permute(0, 3, 1, 2)  # (B, C, H, W)
            
            outputs.append(weighted_output)
        
        return outputs

    def loss(self, 
             con_feats: List[Tensor], 
             tar_feats: List[Tensor], 
             tar_masks: List[Tensor],
             batch_data_samples: Union[list, dict]) -> dict:
        """Calculate loss for the predictor
        
        Args:
            con_feats (List[Tensor]): Context features for each scale
            tar_feats (List[Tensor]): Target features for each scale
            tar_masks (List[Tensor]): Masks for target features
            batch_data_samples: Batch data samples
            
        Returns:
            dict: Loss dictionary
        """
        _, world_size = get_dist_info()
        
        # Forward pass through predictor
        pred_feats = self(con_feats)
        
        total_loss = {}
        
        # Calculate loss for each scale
        for scale in range(self.num_scales):
            # JEPA loss
            jepa_loss = self.loss_jepa(
                pred_feats[scale], 
                tar_feats[scale], 
                tar_masks[scale]
            )
            
            # VICReg loss if enabled
            if self.loss_vicreg is not None:
                vicreg_loss = self.loss_vicreg(
                    pred_feats[scale], 
                    tar_feats[scale], 
                    tar_masks[scale]
                )
            
            # Scale loss by batch size and world size
            batch_size = con_feats[scale].shape[0]
            loss_scale = batch_size * world_size
            channels = self.in_channels[scale]
            
            # Create loss keys based on channel size (following Conv_Predictor convention)
            if channels == 128:
                total_loss[f'l_loss_jepa'] = jepa_loss * loss_scale
                if self.loss_vicreg is not None:
                    total_loss[f'l_loss_vicreg'] = vicreg_loss * loss_scale
            elif channels == 256:
                total_loss[f'm_loss_jepa'] = jepa_loss * loss_scale
                if self.loss_vicreg is not None:
                    total_loss[f'm_loss_vicreg'] = vicreg_loss * loss_scale
            else:  # Typically 512 or higher for high-level features
                total_loss[f'h_loss_jepa'] = jepa_loss * loss_scale
                if self.loss_vicreg is not None:
                    total_loss[f'h_loss_vicreg'] = vicreg_loss * loss_scale
        
        return total_loss

