import os
import json
import glob
from typing import List, Dict, Tuple, Optional

from PIL import Image
import cv2
import numpy as np
from mmengine.dataset.base_dataset import BaseDataset, Compose, force_full_init
from mmengine.logging import print_log
from mmyolo.registry import DATASETS


def _load_image_size(img_path: str) -> Tuple[int, int]:
    # returns (width, height)
    h, w, _ = cv2.imread(img_path).shape
    return w, h


def _parse_yolo_txt_ann(txt_path: str) -> List[List[float]]:
    # 支持多行，每行 "cx cy w h"（归一化到[0,1]），无类别id
    boxes = []
    if not os.path.isfile(txt_path):
        return boxes
    with open(txt_path, 'r') as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            parts = line.split()
            if len(parts) < 4:
                continue
            cx, cy, bw, bh = map(float, parts[:4])
            boxes.append([cx, cy, bw, bh])
    return boxes


def _normalized_cxcywh_to_xyxy(box_norm: List[float], img_w: int, img_h: int) -> List[float]:
    cx, cy, bw, bh = box_norm
    cx = np.clip(cx, 0.0, 1.0)
    cy = np.clip(cy, 0.0, 1.0)
    bw = max(0.0, min(bw, 1.0))
    bh = max(0.0, min(bh, 1.0))
    x1 = (cx - bw / 2.0) * img_w
    y1 = (cy - bh / 2.0) * img_h
    x2 = (cx + bw / 2.0) * img_w
    y2 = (cy + bh / 2.0) * img_h
    # clamp到图像范围
    x1 = float(np.clip(x1, 0, img_w - 1))
    y1 = float(np.clip(y1, 0, img_h - 1))
    x2 = float(np.clip(x2, 0, img_w - 1))
    y2 = float(np.clip(y2, 0, img_h - 1))
    return [x1, y1, x2, y2]


def _extract_class_from_filename(filename: str) -> str:
    # 假设类别名出现在用 '-' 分隔的片段中，例如 COD10K-...-BatFish-1.jpg
    stem = os.path.splitext(os.path.basename(filename))[0]
    parts = stem.split('-')
    # 经验：类别常出现在倒数第二个片段或包含字母的片段
    # 这里返回最长的字母开头片段，作为类别候选
    candidates = [p for p in parts if p and p[0].isalpha()]
    if not candidates:
        return stem
    # 倒数第二优先
    if len(parts) >= 2 and parts[-2] in candidates:
        return parts[-2]
    # 否则取最长的候选
    return max(candidates, key=len)


@DATASETS.register_module()
class DOSOD_CODFinetune_TxtFolderDataset(BaseDataset):
    """
    读取图片目录与同名YOLO标注txt（仅4列：cx cy w h，归一化，不含类别id），
    类别从图片文件名解析，并依据 class_texts.json 统一类别顺序与id映射。

    参数:
        img_dir (str): 图片目录
        ann_dir (str): 同名txt目录
        class_text_path (str): 类别→子描述的json路径，用于确定类别顺序与映射
        img_suffixes (tuple): 可接受的图片后缀
        recursive (bool): 是否递归扫描img_dir
        test_mode (bool): 评估/测试模式
        pipeline (list): 数据增强流水线（通常由上层MultiModalDataset传入）

    产出(data_info):
        {
          'img_path': str,
          'img_id': int,
          'width': int,
          'height': int,
          'instances': [
             {'bbox': [x1,y1,x2,y2], 'bbox_label': int, 'ignore_flag': 0}, ...
          ]
        }
    """
    def __init__(self,
                 img_dir: str,
                 ann_dir: str,
                 class_text_path: str,
                 img_suffixes: tuple = ('.jpg', '.jpeg', '.png'),
                 recursive: bool = False,
                 test_mode: bool = False,
                 pipeline: Optional[list] = None,
                 lazy_init: bool = False,
                 **kwargs):
        assert os.path.isdir(img_dir), f'img_dir not found: {img_dir}'
        assert os.path.isdir(ann_dir), f'ann_dir not found: {ann_dir}'
        assert os.path.isfile(class_text_path), f'class_text_path not found: {class_text_path}'

        self.img_dir = img_dir
        self.ann_dir = ann_dir
        self.img_suffixes = img_suffixes
        self.recursive = recursive
        self.test_mode = test_mode

        # 读取类别及子描述，用于确定类别顺序和映射
        with open(class_text_path, 'r') as f:
            class_texts: Dict[str, List[str]] = json.load(f)
        self.class_texts = class_texts

        # 统一大小写映射（key大小写可能与文件名不同）
        self.class_name_keys = list(class_texts.keys())
        self.class_name_lowers = [k.lower() for k in self.class_name_keys]
        self.class_to_id = {k: i for i, k in enumerate(self.class_name_keys)}
        self.class_lower_to_key = {k.lower(): k for k in self.class_name_keys}

        # metainfo: classes 顺序要固定
        self._metainfo = dict(classes=tuple(self.class_name_keys))

        # BaseDataset初始化（不使用 ann_file/data_root/data_prefix）
        super().__init__(pipeline=pipeline, lazy_init=lazy_init)

    @property
    def metainfo(self) -> dict:
        return dict(self._metainfo)

    def _scan_images(self) -> List[str]:
        patterns = [f'**/*{suf}' if self.recursive else f'*{suf}' for suf in self.img_suffixes]
        files = []
        for pat in patterns:
            files.extend(glob.glob(os.path.join(self.img_dir, pat), recursive=self.recursive))
        files = sorted(files)
        return files

    def _filename_to_class_id(self, img_path: str) -> Optional[int]:
        name = _extract_class_from_filename(img_path)
        key = self.class_lower_to_key.get(name.lower())
        if key is None:
            print_log(f'[YOLOTxtFolderDataset] class "{name}" (from {os.path.basename(img_path)}) '
                      f'not found in class_texts keys: {self.class_name_keys}',
                      logger='current')
            return None
        return self.class_to_id[key]

    def load_data_list(self) -> List[dict]:
        data_list = []
        img_files = self._scan_images()

        for idx, img_path in enumerate(img_files):
            w, h = _load_image_size(img_path)
            base = os.path.splitext(os.path.basename(img_path))[0]
            ann_path = os.path.join(self.ann_dir, base + '.txt')

            cls_id = self._filename_to_class_id(img_path)
            if cls_id is None:
                # 跳过无法映射类别的样本
                continue

            instances = []
            boxes_norm = _parse_yolo_txt_ann(ann_path)
            for b in boxes_norm:
                x1, y1, x2, y2 = _normalized_cxcywh_to_xyxy(b, w, h)
                if x2 <= x1 or y2 <= y1:
                    continue
                instances.append(dict(
                    bbox=[x1, y1, x2, y2],
                    bbox_label=cls_id,
                    ignore_flag=0
                ))

            # 如果是训练模式，通常需要至少一个gt；根据需要可过滤或保留空gt
            data_info = dict(
                img_path=img_path,
                img_id=idx,
                width=w,
                height=h,
                instances=instances,
                texts=self.class_texts
            )
            data_list.append(data_info)

        if len(data_list) == 0:
            print_log('[DOSOD_CODFinetune_TxtFolderDataset] No valid samples found.', logger='current')
        return data_list