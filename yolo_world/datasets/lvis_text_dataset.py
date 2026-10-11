# Copyright (c) 2026 Yifeng Zhan and the SDDF contributors.
# SPDX-License-Identifier: GPL-3.0-only
# SDDF licensing/provenance notice updated on 2026-10-11.
# Applicable terms and sources: see LICENSE and third_party/THIRD_PARTY_NOTICES.md.

from typing import Optional, Any, Dict, List
import json
import os
from mmdet.datasets import LVISV1Dataset
from mmdet.registry import DATASETS

@DATASETS.register_module()
class LVISTextDataset(LVISV1Dataset):
    """LVIS 包装数据集，注入 class_texts 并对输入格式做容错与对齐。

    兼容输入格式：
    - class_texts 为 list（长度等于训练类别数） -> 直接使用（优先）
    - class_texts 为 dict，key 可以是原始 LVIS category_id（int 或 str）或训练 label -> 尝试用 metainfo['cat2label'] 做映射

    保留对 ann_file 中缺失 `coco_url` 字段的临时补丁逻辑。
    """

    def __init__(self, *args, class_text_path: Optional[str] = None, **kwargs) -> None:
        # 延迟加载原始 class_texts（可能是 dict 或 list），随后在父类初始化后做对齐
        self._raw_class_texts: Optional[Any] = None
        self.class_texts_aligned: Optional[Any] = None  # 最终注入到 data_info['texts'] 的结构（list 或 dict）
        if class_text_path:
            try:
                if os.path.exists(class_text_path):
                    with open(class_text_path, 'r', encoding='utf-8') as f:
                        self._raw_class_texts = json.load(f)
                else:
                    # 支持 remote URI via mmengine.get_local_path later; keep path string for later debug
                    # but attempt to load if looks like JSON content (skip)
                    self._raw_class_texts = None
                    print(f'[WARN] LVISTextDataset: class_text_path does not exist: {class_text_path}')
            except Exception as e:
                print(f'[WARN] LVISTextDataset: failed to load class_text_path={class_text_path}: {e}')
                self._raw_class_texts = None

        # 预置属性，避免父类初始化期间 parse_data_info 访问不存在的属性导致 AttributeError
        self._temp_ann_file: Optional[str] = None

        # 调用父类初始化（注意父类会调用 full_init -> load_data_list -> parse_data_info）
        # 我们在 parse_data_info 中会使用 self._raw_class_texts（若已加载）作为优先来源
        super().__init__(*args, **kwargs)

        # 父类初始化后，尝试做一次对齐准备（如果还没有在 parse_data_info 被利用）
        try:
            # metainfo: contains 'classes' list and 'cat2label' mapping (original cat_id -> train_label)
            metainfo = getattr(self, 'metainfo', {})
            cat2label = metainfo.get('cat2label', {}) if isinstance(metainfo, dict) else {}
            # 如果我们已经在 __init__ 阶段加载了原始文本并且没有被注入到每个 sample（fallback），
            # 则做一次全局对齐，并保存在 self.class_texts_aligned
            if self._raw_class_texts is not None and self.class_texts_aligned is None:
                # Case A: raw is list -> assume list is training-ordered (len = training classes), keep as-is
                if isinstance(self._raw_class_texts, list):
                    self.class_texts_aligned = self._raw_class_texts
                # Case B: raw is dict -> try to map keys to training labels using cat2label
                elif isinstance(self._raw_class_texts, dict):
                    # Try numeric keys
                    numeric_keys = {}
                    for k, v in self._raw_class_texts.items():
                        try:
                            ki = int(k)
                        except Exception:
                            ki = None
                        numeric_keys[k] = (ki, v)

                    # If cat2label maps original LVIS cat_id -> train_label, use it
                    if isinstance(cat2label, dict) and len(cat2label) > 0:
                        # build compact list of length = max train_label + 1 (training classes)
                        num_train = max(cat2label.values()) + 1 if len(cat2label.values()) > 0 else None
                        if num_train and num_train > 0:
                            compact = [None] * num_train
                            for raw_k, (ki, texts) in numeric_keys.items():
                                if ki is not None and ki in cat2label:
                                    train_label = cat2label[ki]
                                    if 0 <= train_label < num_train:
                                        compact[train_label] = texts
                                else:
                                    # if key looks like training label already
                                    try:
                                        if int(raw_k) < num_train:
                                            compact[int(raw_k)] = texts
                                    except Exception:
                                        pass
                            self.class_texts_aligned = compact
                        else:
                            # fallback: keep dict
                            self.class_texts_aligned = self._raw_class_texts
                    else:
                        # No cat2label available: if keys look like contiguous 0..N-1, build list
                        int_keys = [ki for ki, _ in numeric_keys.values() if ki is not None]
                        if int_keys:
                            mx = max(int_keys)
                            # if keys seem dense and small, build list
                            if mx < 10000 and len(int_keys) <= mx + 1:
                                compact = [None] * (mx + 1)
                                for raw_k, (ki, texts) in numeric_keys.items():
                                    if ki is not None:
                                        compact[ki] = texts
                                self.class_texts_aligned = compact
                            else:
                                self.class_texts_aligned = self._raw_class_texts
                        else:
                            self.class_texts_aligned = self._raw_class_texts
                else:
                    self.class_texts_aligned = None

        except Exception as e:
            print(f'[WARN] LVISTextDataset post-init align failed: {e}')

    def parse_data_info(self, img_info: Dict) -> Dict:
        """Extend parent parse_data_info to inject texts (if available) without
        overriding inner dataset-provided texts."""
        data_info = super().parse_data_info(img_info)

        # If parent already injected texts for this sample, keep it (do not override),
        # otherwise try to inject our aligned/compact texts.
        if 'texts' in data_info and data_info['texts']:
            # already provided by parent/other logic
            return data_info

        if self.class_texts_aligned is not None:
            # Inject compact list (training-ordered) or dict depending on alignment result
            data_info['texts'] = self.class_texts_aligned
            return data_info

        # fallback: if raw exists but we couldn't align, inject raw (dict or list) as-is
        if self._raw_class_texts is not None:
            data_info['texts'] = self._raw_class_texts
            return data_info

        # no texts available
        data_info['texts'] = []
        return data_info

    def __del__(self):
        # clean up any temporary ann file created during init
        try:
            if getattr(self, '_temp_ann_file', None):
                tmp = self._temp_ann_file
                if os.path.exists(tmp):
                    os.remove(tmp)
        except Exception:
            pass
