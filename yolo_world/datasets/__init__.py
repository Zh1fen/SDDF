# Copyright (c) Tencent Inc. All rights reserved.
from .mm_dataset import (
    MultiModalDataset, MultiModalMixedDataset)
from .yolov5_obj365v1 import YOLOv5Objects365V1Dataset
from .yolov5_obj365v2 import YOLOv5Objects365V2Dataset
from .yolov5_mixed_grounding import YOLOv5MixedGroundingDataset
from .utils import yolow_collate
from .transformers import *  # NOQA
from .yolov5_v3det import YOLOv5V3DetDataset
from .yolov5_lvis import YOLOv5LVISV1Dataset
from .yolov5_cc3m_grounding import YOLOv5GeneralGroundingDataset
from .dosod_cod import DOSOD_CODFinetune_TxtFolderDataset

__all__ = [
    'MultiModalDataset', 'YOLOv5Objects365V1Dataset',
    'YOLOv5Objects365V2Dataset', 'YOLOv5MixedGroundingDataset',
    'YOLOv5V3DetDataset', 'yolow_collate',
    'YOLOv5LVISV1Dataset', 'MultiModalMixedDataset',
    'YOLOv5GeneralGroundingDataset', 'DOSOD_CODFinetune_TxtFolderDataset'
]

# try:
#     from .mm_dataset import MultiModalDataset, MultiModalMixedDataset
# except Exception:
#     MultiModalDataset = None
#     MultiModalMixedDataset = None

# try:
#     from .mm_dataset import (
#         MultiModalDataset_cod, MultiModalMixedDataset_cod)
# except Exception:
#     MultiModalDataset_cod = None
#     MultiModalMixedDataset_cod = None

# # 若标准名不存在但 _cod 版本存在，则建立别名以兼容上层引用
# if MultiModalDataset is None and MultiModalDataset_cod is not None:
#     MultiModalDataset = MultiModalDataset_cod
# if MultiModalMixedDataset is None and MultiModalMixedDataset_cod is not None:
#     MultiModalMixedDataset = MultiModalMixedDataset_cod

# # 其余模块按原样导入
# from .yolov5_obj365v1 import YOLOv5Objects365V1Dataset
# from .yolov5_obj365v2 import YOLOv5Objects365V2Dataset
# from .yolov5_mixed_grounding import YOLOv5MixedGroundingDataset
# from .utils import yolow_collate
# from .transformers import *  # NOQA
# from .yolov5_v3det import YOLOv5V3DetDataset
# from .yolov5_lvis import YOLOv5LVISV1Dataset
# from .yolov5_cc3m_grounding import YOLOv5GeneralGroundingDataset
# from .dosod_cod import DOSOD_CODFinetune_TxtFolderDataset

# # 构建 __all__
# __all__ = [
#     'MultiModalDataset', 'YOLOv5Objects365V1Dataset',
#     'YOLOv5Objects365V2Dataset', 'YOLOv5MixedGroundingDataset',
#     'YOLOv5V3DetDataset', 'yolow_collate',
#     'YOLOv5LVISV1Dataset', 'MultiModalMixedDataset',
#     'YOLOv5GeneralGroundingDataset', 'DOSOD_CODFinetune_TxtFolderDataset'
# ]

# # 额外暴露 _cod 名（如果需要）
# if 'MultiModalDataset_cod' in globals() and MultiModalDataset_cod is not None:
#     __all__.append('MultiModalDataset_cod')
# if 'MultiModalMixedDataset_cod' in globals() and MultiModalMixedDataset_cod is not None:
#     __all__.append('MultiModalMixedDataset_cod')
