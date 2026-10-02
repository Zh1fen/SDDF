# Copyright (c) Tencent Inc. All rights reserved.
import torch.nn as nn
from torch import Tensor
from .block_2d import Block2D, Learned2DPositionalEmbedding
from mmengine.model import BaseModule
from typing import List, Sequence, Tuple, Union
from mmdet.utils import (ConfigType, OptConfigType, OptInstanceList,
                         OptMultiConfig)
from mmengine.model import BaseModule
from .ttt_mlp_2d import TTTConfig
from mmyolo.registry import MODELS
from mmengine.dist import get_dist_info



@MODELS.register_module()
class TTT_Predictor(BaseModule):
    """Predictor used in self-supervised pretraining.

    Args:
        in_channels (Union[int, Sequence]): Number of channels in the input
            feature map.
        init_cfg (:obj:`ConfigDict` or list[:obj:`ConfigDict`] or dict or
            list[dict], optional): Initialization config dict.
            Defaults to None.
    """

    def __init__(self,
                 in_channels: Union[int, Sequence],
                 img_size: Union[int, Sequence],
                 batch_size: Union[int, Sequence],
                 n_layers: int = 3,
                 loss_jepa: OptMultiConfig = None,
                 loss_vicreg: OptMultiConfig = None,
                 init_cfg: OptMultiConfig = None) -> None:
        
        super().__init__(init_cfg)
        self.in_channels = in_channels
        self.img_size = img_size
        self.batch_size = batch_size
        self.n_layers = n_layers
        self._init_layers()
        self.loss_jepa = MODELS.build(loss_jepa)
        if loss_vicreg is not None:
            self.loss_vicreg = MODELS.build(loss_vicreg)
        else:
            self.loss_vicreg = None

        
    def _init_layers(self) -> None:

        self.pred_layers = nn.ModuleList()
        """initialize ttt layers in Predictor."""

        self.config = TTTConfig(
                hidden_size=self.in_channels,
                num_hidden_layers=self.n_layers,
                num_attention_heads=4,
                intermediate_size=1024,
                mini_batch_size=int((self.img_size / 5)**2 / self.batch_size),
                hidden_act="silu",
                img_size=self.img_size,
                patch_size=5,
            )
        # Positional Embedding
        self.positional_embedding = Learned2DPositionalEmbedding(
                                    num_patches=self.config.num_patches,
                                    embed_dim=self.in_channels
                                    )
        # Patch Embedding
        self.patch_embed = nn.Conv2d(
            self.in_channels,       
            self.in_channels,
            kernel_size=5,
            stride=5
        )
        for i in range(self.n_layers):
            self.pred_layers.append(Block2D(self.config, layer_idx=i))

    
    def init_weights(self, prior_prob=0.01):
        """Initialize the weight and bias of Predictor."""
        super().init_weights()
        
        
    def forward(self, x: Tensor) -> Tensor:
        """Forward function of Predictor."""
        for idx in range(len(self.pred_layers)):
            x = self.patch_embed(x)  # [B, hidden_size, H, W]
            x = x.flatten(2).transpose(1, 2)  # [B, N_patches, hidden_size]
            x = x + self.positional_embedding(x)  # [B, N_patches, hidden_size]
            for pred_layer in self.pred_layers:
                x = pred_layer(
                    hidden_states=x,
                    attention_mask=None,
                    position_ids=None,
                    cache_params=None,
                )

        return x
    
    def loss(self, con_feats_m: Tuple[Tensor], tar_feats: Tensor, tar_masks: Tensor,
             batch_data_samples: Union[list, dict]) -> dict:
        """Perform forward propagation and loss calculation of the detection
        head on the features of the upstream network."""
        _, world_size = get_dist_info()

        outs = self(con_feats_m)
       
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
            if self.in_channels == 128:
                return dict(l_loss_jepa = jepa_loss * con_feats_m.shape[0] * world_size)
            elif self.in_channels == 256: 
                return dict(m_loss_jepa = jepa_loss * con_feats_m.shape[0] * world_size)
            else:
                return dict(h_loss_jepa = jepa_loss * con_feats_m.shape[0] * world_size)
