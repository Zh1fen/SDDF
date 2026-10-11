# Copyright (c) OpenMMLab. All rights reserved.
# Adapted for SDDF from YOLO-World / OpenMMLab.
# SDDF licensing/provenance notice updated on 2026-10-11.
# Applicable terms and sources: see LICENSE and third_party/THIRD_PARTY_NOTICES.md.

from typing import Optional, Union

import torch
from torch import Tensor
from mmdet.models.data_preprocessors import DetDataPreprocessor
from mmengine.structures import BaseDataElement

from mmyolo.registry import MODELS

CastData = Union[tuple, dict, BaseDataElement, torch.Tensor, list, bytes, str,
                 None]


@MODELS.register_module()
class YOLOWDetDataPreprocessor(DetDataPreprocessor):
    """Rewrite collate_fn to get faster training speed.

    Note: It must be used together with `mmyolo.datasets.utils.yolow_collate`
    """

    def __init__(self, *args, non_blocking: Optional[bool] = True, **kwargs):
        super().__init__(*args, non_blocking=non_blocking, **kwargs)

    def forward(self, data: dict, training: bool = False) -> dict:
        """Perform normalization, padding and bgr2rgb conversion based on
        ``DetDataPreprocessorr``.

        Args:
            data (dict): Data sampled from dataloader.
            training (bool): Whether to enable training time augmentation.

        Returns:
            dict: Data in the same format as the model input.
        """
        if not training:
            return super().forward(data, training)

        # cast and split batch
        data = self.cast_data(data)
        inputs, data_samples = data['inputs'], data['data_samples']
        assert isinstance(data['data_samples'], dict)

        # TODO: Supports multi-scale training
        if self._channel_conversion and inputs.shape[1] == 3:
            inputs = inputs[:, [2, 1, 0], ...]
        if self._enable_normalize:
            inputs = (inputs - self.mean) / self.std

        if self.batch_augments is not None:
            for batch_aug in self.batch_augments:
                inputs, data_samples = batch_aug(inputs, data_samples)

        img_metas = [{'batch_input_shape': inputs.shape[2:]}] * len(inputs)

        # 尝试多路获取 texts（宽松兼容collate与meta流转）
        texts = None
        if isinstance(data_samples, dict):
            # 1) 直接在 data_samples 的扁平字段
            if 'texts' in data_samples and data_samples['texts'] is not None:
                texts = data_samples['texts']
            # 2) meta 信息
            if texts is None:
                meta = data_samples.get('metainfo') or data_samples.get('meta')
                if isinstance(meta, dict) and 'texts' in meta:
                    texts = meta['texts']
        # 3) 顶层批次字段（某些collate实现会放在这里）
        if texts is None and isinstance(data, dict) and 'texts' in data:
            texts = data['texts']

        data_samples_output = {
            'bboxes_labels': data_samples.get('bboxes_labels', None),
            'img_metas': img_metas
        }
        if texts is not None:
            data_samples_output['texts'] = texts
        if 'masks' in data_samples:
            data_samples_output['masks'] = data_samples['masks']
        if 'is_detection' in data_samples:
            data_samples_output['is_detection'] = data_samples['is_detection']

        return {'inputs': inputs, 'data_samples': data_samples_output}

    def deploy(self, batch_input: Tensor) -> Tensor:
        """
        efficient preprocessing for deployment
        the input is batch tensor of shape (N, C, H, W)
        the main step is to put normalization into forward
        """
        if batch_input.dtype != torch.float32:
            batch_input = batch_input.to(torch.float32)

        if self._enable_normalize:
            batch_input = (batch_input - self.mean) / self.std

        return batch_input
