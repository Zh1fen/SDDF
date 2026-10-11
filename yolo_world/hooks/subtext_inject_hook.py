# Copyright (c) 2026 Yifeng Zhan and the SDDF contributors.
# SPDX-License-Identifier: GPL-3.0-only
# SDDF licensing/provenance notice updated on 2026-10-11.
# Applicable terms and sources: see LICENSE and third_party/THIRD_PARTY_NOTICES.md.

import json
from typing import Dict, List, Optional, Tuple

import torch
from mmengine.hooks import Hook
from mmyolo.registry import HOOKS


@HOOKS.register_module()
class SubTextBankInjectHook(Hook):
    """
    在训练/验证/测试阶段注入“子描述文本库”，并对齐到数据集类顺序。
    要求：
    - 模型包含 `backbone_text`（如 HuggingCLIPLanguageBackbone）用于编码文本；
    - bbox_head.head_module 实现 `set_sub_text_bank(bank: Tensor[C,K,D], mask: BoolTensor[C,K])`
      或 bbox_head.cls_contrasts[i] 子模块实现该接口（向后兼容）。

    参数：
    - class_text_path: JSON 路径；支持两种格式：
        1) dict[str -> List[str]]：类名 -> 子描述列表；
        2) List[List[str]]：按“数据集类顺序”的二维列表（需与 metainfo['classes'] 等长）。
    - align_to_dataset: 是否按数据集类顺序重排/对齐（默认 True）
    - log_summary: 是否打印注入摘要（默认 True）
    """

    def __init__(self,
                 class_text_path: str,
                 align_to_dataset: bool = True,
                 log_summary: bool = True):
        super().__init__()
        self.class_text_path = class_text_path
        self.align_to_dataset = align_to_dataset
        self.log_summary = log_summary
        self._injected = False
        self._cached_device = None

    def before_train(self, runner) -> None:
        self._maybe_inject(runner)

    def before_val(self, runner) -> None:
        """Inject the text bank when validation runs without training first."""
        self._maybe_inject(runner)

    def before_test(self, runner) -> None:
        """Inject the text bank for standalone offline evaluation."""
        self._maybe_inject(runner)

    def _get_dataset_and_classes(self, runner) -> Tuple[Optional[object], Optional[List[str]]]:
        """尽可能从当前 loop 的 dataloader 中提取最内层数据集与其 classes。"""
        def extract(ds_like):
            if ds_like is None:
                return None, None
            ds = getattr(ds_like, 'dataset', ds_like)
            # 反复 unwrap（兼容 MultiModalDataset/Concat/Repeat 等）
            for _ in range(5):
                if hasattr(ds, 'dataset'):
                    ds = ds.dataset
                else:
                    break
            meta = getattr(ds, 'metainfo', None) or getattr(ds, '_metainfo', None)
            classes = meta.get('classes') if isinstance(meta, dict) else None
            return ds, classes

        for loop_name in ('val_loop', 'test_loop', 'train_loop'):
            loop = getattr(runner, loop_name, None)
            if loop is not None:
                ds, classes = extract(getattr(loop, 'dataloader', None))
                if ds is not None:
                    return ds, classes
        return None, None

    def _load_class_texts(self, classes: Optional[List[str]]) -> Dict[str, List[str]]:
        """读取 JSON，并按需要对齐到数据集类顺序。输出统一为 dict[cls_name] = List[str]"""
        with open(self.class_text_path, 'r', encoding='utf-8') as f:
            raw = json.load(f)

        if isinstance(raw, list):
            # list-of-lists：需要 classes 来对齐为 dict
            if classes is not None and len(classes) == len(raw):
                class_texts = {cls: caps for cls, caps in zip(classes, raw)}
            else:
                # 回退：用索引字符串作键
                class_texts = {str(i): caps for i, caps in enumerate(raw)}
        elif isinstance(raw, dict):
            class_texts = raw
        else:
            raise TypeError(f'Unsupported class_text format: {type(raw)}')

        if self.align_to_dataset and classes is not None:
            # 仅保留并重排为数据集类顺序；缺失类用空列表占位
            aligned = {}
            for cls in classes:
                aligned[cls] = class_texts.get(cls, [])
            class_texts = aligned

        return class_texts

    def _encode_and_inject(self, runner, class_texts: Dict[str, List[str]]) -> None:
        """编码子描述并注入 head。"""
        # 兼容 DDP
        model = getattr(runner.model, 'module', runner.model)
        device = next(model.parameters()).device

        # 同设备重复阶段不再重建，避免多次注入
        need_build = (not self._injected) or (self._cached_device != device)
        if not need_build:
            return

        class_names = list(class_texts.keys())
        encoded_per_class: List[torch.Tensor] = []
        max_k = 0

        model.eval()
        with torch.no_grad():
            for cname in class_names:
                sub_list = class_texts[cname]
                if not isinstance(sub_list, list) or len(sub_list) == 0:
                    encoded_per_class.append(torch.empty(0, 0, device=device))
                    continue
                # backbone_text 接口：输入 List[List[str]] -> [B, K, D]（B=1）
                feats = model.backbone_text([sub_list]).squeeze(0).to(device)  # [K, D]
                encoded_per_class.append(feats)
                max_k = max(max_k, feats.shape[0])

        if max_k == 0:
            # 没有可用子文本，直接返回
            return

        D = encoded_per_class[0].shape[-1] if encoded_per_class[0].numel() > 0 else 512
        C = len(encoded_per_class)
        bank = torch.zeros((C, max_k, D), device=device,
                           dtype=encoded_per_class[0].dtype)
        mask = torch.zeros((C, max_k), device=device, dtype=torch.bool)
        for i, feats in enumerate(encoded_per_class):
            if feats.numel() == 0:
                continue
            K = feats.shape[0]
            bank[i, :K] = feats
            mask[i, :K] = True

        # 注入到头部
        injected = False
        head_module = getattr(model.bbox_head, 'head_module', None)
        if head_module is not None and hasattr(head_module, 'set_sub_text_bank'):
            head_module.set_sub_text_bank(bank, mask)
            injected = True
        elif hasattr(model.bbox_head, 'cls_contrasts'):
            # 向后兼容：遍历子头
            for head in getattr(model.bbox_head, 'cls_contrasts', []):
                if hasattr(head, 'set_sub_text_bank'):
                    head.set_sub_text_bank(bank, mask)
                    injected = True

        if injected:
            self._injected = True
            self._cached_device = device
            if self.log_summary and getattr(runner, 'rank', 0) == 0:
                num_valid = mask.sum(dim=1).tolist()
                runner.logger.info(
                    f'[SubTextBankInjectHook] injected bank: '
                    f'C={C}, D={D}, maxK={max_k}, '
                    f'valid_per_class(min/mean/max)=('
                    f'{min(num_valid) if num_valid else 0}/'
                    f'{(sum(num_valid)/len(num_valid)) if num_valid else 0:.1f}/'
                    f'{max(num_valid) if num_valid else 0})')

    def _maybe_inject(self, runner) -> None:
        """从数据集提取类信息 -> 读 JSON -> 对齐 -> 编码 -> 注入"""
        ds, classes = self._get_dataset_and_classes(runner)
        class_texts = self._load_class_texts(classes)
        self._encode_and_inject(runner, class_texts)
