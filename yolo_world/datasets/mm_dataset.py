# Copyright (c) Tencent Inc. All rights reserved.
# Adapted for SDDF from YOLO-World.
# SDDF licensing/provenance notice updated on 2026-10-11.
# Applicable terms and sources: see LICENSE and third_party/THIRD_PARTY_NOTICES.md.

import copy
import logging
from typing import Callable, List, Optional, Union

from mmengine.logging import print_log
from mmengine.dataset.base_dataset import (
        BaseDataset, Compose, force_full_init)
from mmyolo.registry import DATASETS

from .text_utils import align_class_texts, load_class_texts


@DATASETS.register_module()
class MultiModalDataset:
    """Multi-modal dataset."""

    def __init__(self,
                 dataset: Union[BaseDataset, dict],
                 class_text_path: str = None,
                 test_mode: bool = True,
                 pipeline: Optional[List[Union[dict, Callable]]] = None,
                 lazy_init: bool = False,
                 **kwargs) -> None:
        self.dataset: BaseDataset
        # If dataset is provided as a cfg dict, inject class_text_path/ann_file
        # into the cfg so that the inner dataset (e.g. LVISTextDataset)
        # can pick them up during construction.
        if isinstance(dataset, dict):
            dataset_cfg = copy.deepcopy(dataset)
            # Respect explicit class_text_path arg over cfg value
            if class_text_path is not None:
                dataset_cfg.setdefault('class_text_path', class_text_path)
            # If an ann_file kwarg was provided to MultiModalDataset, forward it
            ann_file = kwargs.get('ann_file', None)
            if ann_file is not None:
                dataset_cfg.setdefault('ann_file', ann_file)
            self.dataset = DATASETS.build(dataset_cfg)
        elif isinstance(dataset, BaseDataset):
            self.dataset = dataset
        else:
            raise TypeError(
                'dataset must be a dict or a BaseDataset, '
                f'but got {dataset}')

        if class_text_path is not None:
            # Load class_texts for fallback use. Prefer inner dataset provided
            # texts if available (e.g. LVISTextDataset will inject aligned texts).
            self.class_texts = load_class_texts(class_text_path)
        else:
            self.class_texts = None

        self.test_mode = test_mode
        self._metainfo = self.dataset.metainfo
        self.pipeline = Compose([] if pipeline is None else copy.deepcopy(pipeline))

        self._fully_initialized = False
        if not lazy_init:
            self.full_init()

    @property
    def metainfo(self) -> dict:
        return copy.deepcopy(self._metainfo)

    def full_init(self) -> None:
        """``full_init`` dataset."""
        if self._fully_initialized:
            return

        self.dataset.full_init()
        self._metainfo = self.dataset.metainfo
        self._ori_len = len(self.dataset)
        self._fully_initialized = True

    @force_full_init
    def get_data_info(self, idx: int) -> dict:
        """Get annotation by index."""
        data_info = self.dataset.get_data_info(idx)
        # If inner dataset already provided aligned texts (via metainfo/texts),
        # do not overwrite. Only provide fallback if texts absent.
        if self.class_texts is not None and not data_info.get('texts'):
            data_info['texts'] = align_class_texts(
                self.class_texts, getattr(self.dataset, 'cat_ids', None),
                self._metainfo.get('classes'))
        if hasattr(self.dataset, 'cat_ids'):
            data_info['text_category_ids'] = list(self.dataset.cat_ids)
            data_info['text_class_names'] = list(self._metainfo['classes'])
        return data_info

    def __getitem__(self, idx):
        if not self._fully_initialized:
            print_log(
                'Please call `full_init` method manually to '
                'accelerate the speed.',
                logger='current',
                level=logging.WARNING)
            self.full_init()

        data_info = self.get_data_info(idx)

        if hasattr(self.dataset, 'test_mode') and not self.dataset.test_mode:
            data_info['dataset'] = self
        elif not self.test_mode:
            data_info['dataset'] = self
        return self.pipeline(data_info)

    @force_full_init
    def __len__(self) -> int:
        return self._ori_len


@DATASETS.register_module()
class MultiModalMixedDataset(MultiModalDataset):
    """Multi-modal Mixed dataset.
    mix "detection dataset" and "caption dataset"
    Args:
        dataset_type (str): dataset type, 'detection' or 'caption'
    """
    def __init__(self,
                 dataset: Union[BaseDataset, dict],
                 class_text_path: str = None,
                 dataset_type: str = 'detection',
                 test_mode: bool = True,
                 pipeline: Optional[List[Union[dict, Callable]]] = None,
                 lazy_init: bool = False,
                 **kwargs) -> None:
        self.dataset_type = dataset_type
        super().__init__(dataset,
                         class_text_path,
                         test_mode,
                         pipeline,
                         lazy_init)

    @force_full_init
    def get_data_info(self, idx: int) -> dict:
        """Get annotation by index."""
        data_info = self.dataset.get_data_info(idx)
        if self.class_texts is not None:
            data_info.update({'texts': self.class_texts})
        data_info['is_detection'] = 1 \
            if self.dataset_type == 'detection' else 0
        return data_info
