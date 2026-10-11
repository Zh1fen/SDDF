# Copyright (c) Tencent Inc. All rights reserved.
# Adapted for SDDF from YOLO-World.
# SDDF licensing/provenance notice updated on 2026-10-11.
# Applicable terms and sources: see LICENSE and third_party/THIRD_PARTY_NOTICES.md.

from .sddf_contrastive_head import (RepSDDFContrastiveHead,
                                    SDDFContrastiveHead)
from .sddf_head import (RepSDDFYOLOv8Head,
                        RepSDDFYOLOv8HeadModule,
                        RepSDDFYOLOv8HeadModuleDRobotics,
                        SDDFYOLOv8Head,
                        SDDFYOLOv8HeadModule)
from .yolo_world_head import (RepYOLOWorldHeadModule,
                              RepYOLOWorldHeadModuleV1, YOLOWorldHead,
                              YOLOWorldHeadModule)
from .yolo_world_seg_head import YOLOWorldSegHead, YOLOWorldSegHeadModule

__all__ = [
    'YOLOWorldHead',
    'YOLOWorldHeadModule',
    'YOLOWorldSegHead',
    'YOLOWorldSegHeadModule',
    'RepYOLOWorldHeadModule',
    'RepYOLOWorldHeadModuleV1',
    'SDDFContrastiveHead',
    'RepSDDFContrastiveHead',
    'SDDFYOLOv8HeadModule',
    'RepSDDFYOLOv8HeadModule',
    'RepSDDFYOLOv8HeadModuleDRobotics',
    'SDDFYOLOv8Head',
    'RepSDDFYOLOv8Head',
]
