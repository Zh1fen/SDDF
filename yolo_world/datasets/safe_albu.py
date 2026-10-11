# Copyright (c) 2026 Yifeng Zhan and the SDDF contributors.
# SPDX-License-Identifier: GPL-3.0-only
# SDDF licensing/provenance notice updated on 2026-10-11.
# Applicable terms and sources: see LICENSE and third_party/THIRD_PARTY_NOTICES.md.

import numpy as np
import albumentations as A
from typing import Dict, List, Any, Optional

from mmcv.transforms import BaseTransform
from mmyolo.registry import TRANSFORMS


@TRANSFORMS.register_module()
class SafeAlbu(BaseTransform):
    """Albumentations 安全封装：只向 A.Compose 传入允许的键，避免 img_path 等额外键报错。
    支持与 mmdet.Albu 相同的参数：transforms, bbox_params, keymap。
    """
    def __init__(
        self,
        transforms: List[Dict[str, Any]],
        bbox_params: Optional[Dict[str, Any]] = None,
        keymap: Optional[Dict[str, str]] = None,
    ) -> None:
        super().__init__()
        self.transforms_cfg = transforms
        self.bbox_params_cfg = bbox_params or {}
        # 默认与父配置一致：img->image, gt_bboxes->bboxes
        self.keymap = keymap or {'img': 'image', 'gt_bboxes': 'bboxes'}
        self.aug = self._build_augs()

    def _build_augs(self) -> A.Compose:
        augs = []
        for t in self.transforms_cfg:
            t = t.copy()
            t_type = t.pop('type')
            a_cls = getattr(A, t_type)
            augs.append(a_cls(**t))
        bbox_params = None
        if self.bbox_params_cfg:
            cfg = self.bbox_params_cfg.copy()
            cfg.pop('type', None)  # 兼容传入 dict(type='BboxParams', ...)
            bbox_params = A.BboxParams(**cfg)
        return A.Compose(augs, bbox_params=bbox_params)

    def transform(self, results: Dict[str, Any]) -> Dict[str, Any]:
        # 仅构造 Albumentations 接受的输入字典
        data = {}
        label_fields: List[str] = self.bbox_params_cfg.get('label_fields', []) if self.bbox_params_cfg else []

        # keymap: img->image, gt_bboxes->bboxes
        for src, dst in self.keymap.items():
            if src not in results:
                continue
            if src == 'gt_bboxes':
                bboxes = results[src]
                # 转成 Albumentations 期望的 list[list[4]]
                if hasattr(bboxes, 'numpy'):
                    bboxes = bboxes.numpy()
                bboxes_list = bboxes.tolist() if bboxes is not None and len(bboxes) > 0 else []
                data[dst] = bboxes_list
            else:
                data[dst] = results[src]

        # 传入 label_fields（Compose 会按 bboxes 同步过滤这些字段）
        for lf in label_fields:
            if lf in results:
                v = results[lf]
                if hasattr(v, 'tolist'):
                    v = v.tolist()
                data[lf] = v

        # 执行增强
        out = self.aug(**data)

        # 写回 results
        # 先写回映射键
        for src, dst in self.keymap.items():
            if dst not in out:
                continue
            if src == 'gt_bboxes':
                b = out[dst]
                if b is None or len(b) == 0:
                    results[src] = np.zeros((0, 4), dtype=np.float32)
                else:
                    results[src] = np.array(b, dtype=np.float32).reshape(-1, 4)
            elif src == 'img':
                results[src] = out[dst]
            else:
                results[src] = out[dst]

        # 再写回 label_fields（与 bboxes 对齐后的新值）
        for lf in label_fields:
            if lf in out:
                v = out[lf]
                if isinstance(v, list):
                    v = np.array(v)
                results[lf] = v

        return results
