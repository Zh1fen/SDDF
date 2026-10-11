# Copyright (c) Tencent Inc. All rights reserved.
# Copyright (c) 2026 Yifeng Zhan and the SDDF contributors.
# SPDX-License-Identifier: GPL-3.0-only
# Derived from DOSOD and YOLO-World; adapted for SDDF.
# SDDF licensing/provenance notice updated on 2026-10-11.
# Applicable terms and sources: see LICENSE and third_party/THIRD_PARTY_NOTICES.md.

from typing import List, Tuple, Union
import torch
from torch import Tensor
from mmdet.models.detectors.base import ForwardResults
from mmdet.structures import OptSampleList, SampleList
from mmdet.utils import ConfigType
from mmyolo.models.detectors import YOLODetector
from mmyolo.registry import MODELS

 
@MODELS.register_module()
class SDDFDetector(YOLODetector):
    """
    基于联合空间学习的开放集目标检测器。

    主要职责：
    - 继承自YOLODetector，实现开放集目标检测功能。
    - 集成文本编码器，支持多模态特征提取。
    - 管理训练和测试阶段的类别数量切换。
    - 支持模型重参数化，实现文本嵌入的预编码。

    方法约定：
    - forward(inputs, data_samples, mode) -> ForwardResults: 统一前向传播入口。
    - loss(batch_inputs, batch_data_samples) -> dict: 计算训练损失。
    - predict(batch_inputs, batch_data_samples, rescale) -> SampleList: 预测检测结果。
    - reparameterize(texts) -> None: 重参数化文本嵌入。
    - extract_feat(batch_inputs, batch_data_samples, vocab_embeddings) -> Tuple: 提取特征。
    """

    def __init__(self,
                 *args,
                 backbone_text: ConfigType,
                 num_train_classes=80,
                 num_test_classes=80,
                 **kwargs) -> None:
        """
        初始化 SDDF 检测器。

        输入：
        - backbone_text (ConfigType): 文本编码器配置。
        - num_train_classes (int): 训练时的类别数量，默认为 80。
        - num_test_classes (int): 测试时的类别数量，默认为 80。

        行为：
        - 保存训练和测试阶段的类别数量配置。
        - 调用父类初始化建立基础检测器结构。
        - 构建文本编码器模块。
        """

        self.num_train_classes = num_train_classes
        self.num_test_classes = num_test_classes
        super().__init__(*args, **kwargs)

        self.backbone_text = MODELS.build(backbone_text)

    def forward(self,
                inputs: torch.Tensor,
                data_samples: OptSampleList = None,
                mode: str = 'tensor') -> ForwardResults:
        """
        统一的前向传播入口，支持训练和测试的不同模式。

        输入：
        - inputs (torch.Tensor): 输入图像张量，形状为 (N, C, ...)。
        - data_samples (OptSampleList): 数据样本批次，包含标注和预测信息，默认为 None。
        - mode (str): 返回值类型，默认为 'tensor'。

        输出：
        - ForwardResults: 根据模式返回不同类型的结果。

        行为：
        - "loss"模式：前向传播并返回损失字典用于训练。
        - "predict"模式：前向传播并返回完全处理的检测结果列表。
        - "tensor"模式：前向传播并返回原始张量，无后处理。
        - 支持训练、预测和张量输出三种模式。

        注意：
        - 该方法不处理反向传播或参数更新，这些应在train_step中完成。
        """
        if mode == 'loss':
            return self.loss(inputs, data_samples)
        elif mode == 'predict':
            return self.predict(inputs, data_samples)
        elif mode == 'tensor':
            return self._forward(inputs, data_samples)
        else:
            raise RuntimeError(f'Invalid mode "{mode}". '
                               'Only supports loss, predict and tensor mode')

    def loss(self, batch_inputs: Tensor,
             batch_data_samples: SampleList) -> Union[dict, list]:
        """Calculate losses from a batch of inputs and data samples."""
        self.bbox_head.num_classes = self.num_train_classes
        img_feats, txt_feats = self.extract_feat(batch_inputs,
                                                 batch_data_samples)
        losses = self.bbox_head.loss(img_feats, txt_feats, batch_data_samples)
        return losses

    def predict(self,
                batch_inputs: Tensor,
                batch_data_samples: SampleList,
                rescale: bool = True) -> SampleList:
        """Predict results from a batch of inputs and data samples with post-
        processing.
        """

        img_feats, txt_feats = self.extract_feat(batch_inputs,
                                                 batch_data_samples)

        # self.bbox_head.num_classes = self.num_test_classes
        self.bbox_head.num_classes = txt_feats[0].shape[0]
        results_list = self.bbox_head.predict(img_feats,
                                              txt_feats,
                                              batch_data_samples,
                                              rescale=rescale)

        batch_data_samples = self.add_pred_to_datasample(
            batch_data_samples, results_list)
        return batch_data_samples

    def reparameterize(self, texts: List[List[str]]) -> None:
        # encode text embeddings into the detector
        self.texts = texts
        self.text_feats = self.backbone_text(texts)

    def _forward(
            self,
            batch_inputs: Tensor,
            batch_data_samples: OptSampleList = None) -> Tuple[List[Tensor]]:
        """Network forward process. Usually includes backbone, neck and head
        forward without any post-processing.
        """
        img_feats, txt_feats = self.extract_feat(batch_inputs,
                                                 batch_data_samples)
        results = self.bbox_head.forward(img_feats, txt_feats)
        return results

    def extract_feat(
            self,
            batch_inputs: Tensor,
            batch_data_samples: SampleList,
            vocab_embeddings: Tensor=None) -> Tuple[Tuple[Tensor], Tensor]:
        """Extract features."""
        txt_feats = None
        texts = None

        if vocab_embeddings is not None:
            self.text_feats = vocab_embeddings

        # 优先使用显式传入的 texts / 已缓存的 text_feats
        if batch_data_samples is None:
            txt_feats = getattr(self, 'text_feats', None)
        elif isinstance(batch_data_samples, dict) and 'texts' in batch_data_samples:
            texts = batch_data_samples['texts']
        elif isinstance(batch_data_samples, list) and len(batch_data_samples) > 0 and hasattr(batch_data_samples[0], 'texts'):
            texts = [ds.texts for ds in batch_data_samples]
        elif hasattr(self, 'text_feats'):
            texts = getattr(self, 'texts', None)
            txt_feats = getattr(self, 'text_feats', None)
        else:
            # 兼容多种 data_samples 形式：单样本 / tuple / 可迭代 -> list，兜底为空 list
            if batch_data_samples is None:
                batch_data_samples = []
            elif not isinstance(batch_data_samples, (list, dict)):
                if isinstance(batch_data_samples, tuple) or hasattr(batch_data_samples, '__iter__'):
                    batch_data_samples = list(batch_data_samples)
                else:
                    batch_data_samples = [batch_data_samples]

            # 尝试从规范化后的 list 中提取 texts
            if isinstance(batch_data_samples, list) and len(batch_data_samples) > 0 and hasattr(batch_data_samples[0], 'texts'):
                texts = [ds.texts for ds in batch_data_samples]
            else:
                texts = None
                txt_feats = getattr(self, 'text_feats', None)

        # image backbone
        img_feats = self.backbone(batch_inputs)
        # Reuse cached embeddings or encode sample texts; missing inputs are errors.
        if txt_feats is None:
            if texts is None:
                txt_feats = getattr(self, 'text_feats', None)
            else:
                txt_feats = self.backbone_text(texts)

        if txt_feats is None:
            raise ValueError(
                'SDDF requires sample texts or cached text embeddings; '
                'call reparameterize(texts) before tensor-only inference')

        # neck only processes image feats
        img_feats = self.neck(img_feats)
        return img_feats, txt_feats
