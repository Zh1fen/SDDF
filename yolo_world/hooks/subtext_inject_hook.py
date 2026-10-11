# Copyright (c) 2026 Yifeng Zhan and the SDDF contributors.
# SPDX-License-Identifier: GPL-3.0-only
# SDDF licensing/provenance notice updated on 2026-10-11.
# Applicable terms and sources: see LICENSE and third_party/THIRD_PARTY_NOTICES.md.

import hashlib
import weakref
from typing import Dict, List, Optional, Tuple

import torch
from mmengine.hooks import Hook
from mmyolo.registry import HOOKS

from yolo_world.datasets.text_utils import align_class_texts, load_class_texts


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
        self._cached_signature = None
        self._cached_model = None
        self._cached_banks = ()
        self.text_hash = None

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
        """Load required descriptions without changing the existing class order."""
        raw = load_class_texts(self.class_text_path)
        if isinstance(raw, list):
            if classes is not None:
                if len(classes) != len(raw):
                    raise ValueError('Subtext list length differs from dataset classes')
                class_texts = dict(zip(classes, raw))
            else:
                class_texts = {str(i): caps for i, caps in enumerate(raw)}
        elif isinstance(raw, dict):
            class_texts = raw
        else:
            raise TypeError('Subtext descriptions must be a list or dictionary')

        if self.align_to_dataset and classes is not None:
            if set(classes) != set(class_texts):
                raise ValueError('Subtext class names do not match dataset classes')
            class_texts = {name: class_texts[name] for name in classes}

        # Validate values but retain insertion order when align_to_dataset=False.
        # Canonical bank ordering (R06) is separate from this maintenance change.
        captions = align_class_texts(list(class_texts.values()))
        return dict(zip(class_texts, captions))

    def _encode_and_inject(self, runner, class_texts: Dict[str, List[str]]) -> None:
        """Encode and inject a bank, restoring every module's original mode."""
        model = getattr(runner.model, 'module', runner.model)
        head_module = getattr(model.bbox_head, 'head_module', None)
        if head_module is not None and hasattr(head_module, 'set_sub_text_bank'):
            targets = [head_module]
        else:
            targets = [head for head in getattr(model.bbox_head, 'cls_contrasts', ())
                       if hasattr(head, 'set_sub_text_bank')]
        if not targets:
            raise TypeError('The detector head does not support subtext-bank injection')
        if not isinstance(class_texts, dict) or not class_texts:
            raise ValueError('The subtext vocabulary must be a non-empty dictionary')
        captions = align_class_texts(list(class_texts.values()))
        class_names = list(class_texts)
        device = next(model.parameters()).device
        text_hash = hashlib.sha256(
            repr(tuple(zip(class_names, captions))).encode('utf-8')).hexdigest()
        encoder_signature = tuple(
            (name, id(value), value._version, value.device, value.dtype)
            for name, value in list(model.backbone_text.named_parameters())
            + list(model.backbone_text.named_buffers()))
        signature = (
            device, text_hash, encoder_signature,
            tuple((id(target), getattr(target, 'svd_enable', None),
                   repr(getattr(target, 'svd_cfg', None))) for target in targets))
        banks_present = all(
            owner() is not None
            and owner()._sub_text_feats_raw is bank
            and owner()._sub_text_mask is mask
            for owner, bank, mask in self._cached_banks)
        if (self._injected and self._cached_model is not None and self._cached_model() is model
                and self._cached_signature == signature and banks_present):
            return

        # A failed rebuild must not leave the previous cache marked as current.
        self._injected = False
        modes = [(module, module.training) for module in model.modules()]
        encoded_per_class = []
        expected_dim = getattr(head_module, 'text_embed_dims', None)
        try:
            model.eval()
            with torch.no_grad():
                for name, sub_list in zip(class_names, captions):
                    encoded = model.backbone_text([sub_list])
                    if (not isinstance(encoded, torch.Tensor) or encoded.ndim != 3
                            or encoded.shape[0] != 1 or encoded.shape[1] != len(sub_list)
                            or encoded.shape[2] <= 0 or not encoded.is_floating_point()):
                        raise ValueError(f'Invalid encoded subtext shape for class {name!r}')
                    feats = encoded.squeeze(0).to(device)
                    if expected_dim is None:
                        expected_dim = feats.shape[1]
                    if feats.shape[1] != expected_dim or not torch.isfinite(feats).all():
                        raise ValueError(
                            f'Invalid subtext dimension or NaN/Inf for class {name!r}; '
                            f'expected dimension {expected_dim}')
                    encoded_per_class.append(feats)

                max_k = max(feats.shape[0] for feats in encoded_per_class)
                bank = encoded_per_class[0].new_zeros(
                    (len(class_names), max_k, expected_dim))
                mask = torch.zeros(
                    (len(class_names), max_k), device=device, dtype=torch.bool)
                for index, feats in enumerate(encoded_per_class):
                    bank[index, :feats.shape[0]] = feats
                    mask[index, :feats.shape[0]] = True
                for target in targets:
                    target.set_sub_text_bank(bank, mask)
        finally:
            # Calling model.train(old_mode) would overwrite mixed frozen/eval modes.
            for module, training in modes:
                module.training = training

        contrasts = []
        for target in targets:
            contrasts.extend(getattr(target, 'cls_contrasts', (target,)))
        self._cached_banks = tuple(
            (weakref.ref(head), head._sub_text_feats_raw, head._sub_text_mask)
            for head in contrasts if hasattr(head, '_sub_text_feats_raw'))
        self._cached_model = weakref.ref(model)
        self._cached_signature = signature
        self.text_hash = text_hash
        self._injected = True
        if self.log_summary and getattr(runner, 'rank', 0) == 0:
            counts = mask.sum(dim=1).tolist()
            runner.logger.info(
                f'[SubTextBankInjectHook] injected bank: C={len(class_names)}, '
                f'D={expected_dim}, maxK={max_k}, text_sha256={text_hash}, '
                f'valid_per_class(min/mean/max)=('
                f'{min(counts)}/{sum(counts) / len(counts):.1f}/{max(counts)})')

    def _maybe_inject(self, runner) -> None:
        """Read the descriptions and inject them for the active runner."""
        _, classes = self._get_dataset_and_classes(runner)
        class_texts = self._load_class_texts(classes)
        self._encode_and_inject(runner, class_texts)
