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
        - "deploy"模式：部署模式前向传播，包含预处理器。
        - 支持训练、预测、张量输出和部署四种模式。

        注意：
        - 该方法不处理反向传播或参数更新，这些应在train_step中完成。
        """
        if mode == 'loss':
            return self.loss(inputs, data_samples)
        elif mode == 'predict':
            return self.predict(inputs, data_samples)
        elif mode == 'tensor':
            return self._forward(inputs, data_samples)
        elif mode == 'deploy':
            return self.deploy(inputs)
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

    def deploy(self, batch_inputs: Tensor, vocab_embeddings: Tensor = None):

        batch_inputs = self.data_preprocessor.deploy(batch_inputs)
        img_feats, txt_feats = self.extract_feat(batch_inputs, batch_data_samples=None, vocab_embeddings=vocab_embeddings)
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
                try:
                    if isinstance(batch_data_samples, tuple) or hasattr(batch_data_samples, '__iter__'):
                        batch_data_samples = list(batch_data_samples)
                    else:
                        batch_data_samples = [batch_data_samples]
                except Exception:
                    batch_data_samples = [batch_data_samples]

            # 尝试从规范化后的 list 中提取 texts
            if isinstance(batch_data_samples, list) and len(batch_data_samples) > 0 and hasattr(batch_data_samples[0], 'texts'):
                texts = [ds.texts for ds in batch_data_samples]
            else:
                texts = None
                txt_feats = getattr(self, 'text_feats', None)

        # image backbone
        img_feats = self.backbone(batch_inputs)
        # text backbone：若已有缓存 txt_feats 则复用，否则用 texts 编码；若两者都没有，构造占位张量避免 None
        if txt_feats is None:
            if texts is None:
                txt_feats = getattr(self, 'text_feats', None)
            else:
                txt_feats = self.backbone_text(texts)

        if txt_feats is None:
            # 兜底：根据 head 推断 text embedding 维度并构造全 0 占位 (num_classes, 1, D)
            head_mod = getattr(self.bbox_head, 'head_module', None)
            D = None
            if head_mod is not None and hasattr(head_mod, 'text_mlp') and len(head_mod.text_mlp) > 0:
                try:
                    D = int(head_mod.text_mlp[0].in_features)
                except Exception:
                    D = None
            if D is None:
                D = getattr(self, 'text_dim', None) or 512

            C = getattr(self.bbox_head, 'num_classes', None) or getattr(self, 'num_train_classes', 80)
            K = 1
            # device/dtype 与输入保持一致
            try:
                device = batch_inputs.device
                dtype = batch_inputs.dtype
                txt_feats = batch_inputs.new_zeros((C, K, D), dtype=dtype, device=device)
            except Exception:
                # 最后兜底到 CPU float32 张量
                txt_feats = torch.zeros((C, K, D), dtype=torch.float32)

        # neck only processes image feats
        img_feats = self.neck(img_feats)
        return img_feats, txt_feats


@MODELS.register_module()
class RepSDDFDetector(YOLODetector):
    """
    基于联合空间学习的重参数化开放集目标检测器。

    主要职责：
    - 继承自YOLODetector，实现重参数化形式的开放集检测。
    - 专门用于推理和部署阶段，移除文本编码器依赖。
    - 简化前向传播流程，提高推理效率。
    - 支持部署模式，集成预处理器到前向传播中。

    方法约定：
    - forward(inputs, data_samples, mode) -> ForwardResults: 前向传播入口（仅支持部分模式）。
    - deploy(batch_inputs) -> Tensor: 部署模式前向传播。
    - extract_feat(batch_inputs) -> Tuple[Tensor]: 提取图像特征。

    注意：
    - 仅用于推理和部署，不支持训练模式。
    - 已移除文本编码器，需要预先重参数化的权重。
    """

    def __init__(self,
                 *args,
                 **kwargs) -> None:
        """
        初始化重参数化 SDDF 检测器。

        输入：
        - *args, **kwargs: 传递给父类的参数。

        行为：
        - 调用父类初始化建立基础检测器结构。
        - 不包含文本编码器，适用于推理阶段。
        """

        super().__init__(*args, **kwargs)

    def forward(self,
                inputs: torch.Tensor,
                data_samples: OptSampleList = None,
                mode: str = 'tensor') -> ForwardResults:
        """
        The unified entry for a forward process in both training and test.

        The method should accept "deploy" (newly added):

        - "deploy": Forward with preprocessor

        Note that this method doesn't handle either back propagation or
        parameter update, which are supposed to be done in :meth:`train_step`.

        Args:
            inputs (torch.Tensor): The input tensor with shape
                (N, C, ...) in general.
            data_samples (list[:obj:`DetDataSample`], optional): A batch of
                data samples that contain annotations and predictions.
                Defaults to None.
            mode (str): Return what kind of value. Defaults to 'tensor'.

        Returns:
            The return type depends on ``mode``.

            - If ``mode="tensor"``, return a tensor or a tuple of tensor.
            - If ``mode="predict"``, return a list of :obj:`DetDataSample`.
            - If ``mode="loss"``, return a dict of tensor.
        """
        if mode == 'deploy':
            return self.deploy(inputs)
        elif mode == 'tensor':
            return self._forward(inputs)

        else:
            raise RuntimeError(f'Invalid mode "{mode}". '
                               'Only supports loss, predict and tensor mode')

    def deploy(self, batch_inputs: Tensor):
        batch_inputs = self.data_preprocessor.deploy(batch_inputs)  # add preprocessor into the forward
        img_feats = self.extract_feat(batch_inputs)
        results = self.bbox_head.forward(img_feats)
        return results
 
    def _forward(
            self,
            batch_inputs: Tensor):
        img_feats = self.extract_feat(batch_inputs)
        results = self.bbox_head.forward(img_feats)
        return results

    def extract_feat(self, batch_inputs: Tensor) -> Tuple[Tensor]:
        """Extract features."""
        img_feats = self.backbone(batch_inputs)

        # neck only processes image feats
        img_feats = self.neck(img_feats)

        return img_feats
