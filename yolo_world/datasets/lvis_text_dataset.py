# Copyright (c) 2026 Yifeng Zhan and the SDDF contributors.
# SPDX-License-Identifier: GPL-3.0-only
# SDDF licensing/provenance notice updated on 2026-10-11.
# Applicable terms and sources: see LICENSE and third_party/THIRD_PARTY_NOTICES.md.

import json
from typing import Any, Dict, List, Optional

from mmdet.datasets import LVISV1Dataset
from mmdet.registry import DATASETS
from mmengine.fileio import get_local_path

from .text_utils import align_class_texts, load_class_texts


@DATASETS.register_module()
class LVISTextDataset(LVISV1Dataset):
    """Attach class descriptions using the annotation category-to-label mapping."""

    def __init__(self, *args, class_text_path: Optional[str] = None, **kwargs) -> None:
        self._raw_class_texts = (
            load_class_texts(class_text_path) if class_text_path is not None else None)
        self.class_texts_aligned: Optional[List[List[str]]] = None
        super().__init__(*args, **kwargs)

    def load_data_list(self) -> List[dict]:
        # LVIS preserves category-record order when assigning compact model labels.
        # Use that same order for metadata and descriptions, including sparse IDs.
        with get_local_path(self.ann_file, backend_args=self.backend_args) as local_path:
            with open(local_path, 'r', encoding='utf-8') as handle:
                categories = json.load(handle)['categories']
        category_ids = [category['id'] for category in categories]
        class_names = [category['name'] for category in categories]
        if len(set(category_ids)) != len(category_ids):
            raise ValueError(f'Duplicate category IDs in {self.ann_file!r}')
        if len(set(class_names)) != len(class_names):
            raise ValueError(f'Duplicate category names in {self.ann_file!r}')
        self._metainfo['classes'] = tuple(class_names)
        self._metainfo['cat2label'] = {
            category_id: label for label, category_id in enumerate(category_ids)}
        if self._raw_class_texts is not None:
            self.class_texts_aligned = align_class_texts(
                self._raw_class_texts, category_ids, class_names)

        data_list = super().load_data_list()
        if self.cat_ids != category_ids:
            raise ValueError('LVIS category order differs from the text vocabulary order')
        return data_list

    def parse_data_info(self, img_info: Dict[str, Any]) -> Dict[str, Any]:
        """Extend MMDetection parsing without changing boxes or model labels."""
        data_info = super().parse_data_info(img_info)
        if self.class_texts_aligned is not None:
            data_info['texts'] = self.class_texts_aligned
        else:
            data_info['texts'] = []
        return data_info
