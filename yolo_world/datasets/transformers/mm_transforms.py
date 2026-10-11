# Copyright (c) Tencent Inc. All rights reserved.
# Adapted for SDDF from YOLO-World.
# SDDF licensing/provenance notice updated on 2026-10-11.
# Applicable terms and sources: see LICENSE and third_party/THIRD_PARTY_NOTICES.md.

from typing import Tuple, Any, Dict, List, Optional
import json
import random

import numpy as np
from mmyolo.registry import TRANSFORMS


def _to_int_or_none(x) -> Optional[int]:
    try:
        return int(float(x))
    except Exception:
        return None


def _normalize_caps(val) -> List[str]:
    # 统一为非空字符串列表
    if val is None:
        return []
    if isinstance(val, str):
        val = [val]
    out = []
    if isinstance(val, (list, tuple)):
        for v in val:
            if v is None:
                continue
            s = str(v).strip()
            if s:
                out.append(s)
    return out


def _build_compact_list_from_dict_with_classes(d: Dict[Any, Any], classes: List[str]) -> List[List[str]]:
    # 使用 classes 顺序（0-based 紧凑标签）将 dict 对齐
    # dict 的 key 可为类名（大小写不敏感）、或 0-based 索引、或字符串索引
    out: List[List[str]] = []
    lower_keys = {str(k).strip().lower(): k for k in d.keys()}
    for i, name in enumerate(classes):
        name_l = str(name).strip().lower()
        caps = None
        if name_l in lower_keys:
            caps = d[lower_keys[name_l]]
        else:
            if i in d:
                caps = d[i]
            elif str(i) in d:
                caps = d[str(i)]
        out.append(_normalize_caps(caps))
    return out


def _build_dense_list_from_numeric_dict(d: Dict[Any, Any]) -> Optional[List[List[str]]]:
    # 若字典键大部分是数值且接近密集 [0..max_k]，则重建为致密列表
    numeric_items = []
    for k, v in d.items():
        ki = _to_int_or_none(k)
        if ki is not None and ki >= 0:
            numeric_items.append((ki, v))
    if not numeric_items:
        return None
    max_k = max(ki for ki, _ in numeric_items)
    # 简单密度判断：非空键数应接近 max_k+1 的一定比例，否则认为不是紧凑空间
    if max_k > 0 and len(numeric_items) / (max_k + 1) < 0.5:
        return None
    out = [list() for _ in range(max_k + 1)]
    for ki, v in numeric_items:
        out[ki] = _normalize_caps(v)
    return out


def _get_class_texts(class_texts: Any, label: int) -> List[str]:
    # 针对 list/dict 的健壮文本获取
    if isinstance(class_texts, list):
        if 0 <= label < len(class_texts):
            return class_texts[label]
        print(f'[WARN] class_texts list out of range: label={label}, len={len(class_texts)}')
        return []
    if isinstance(class_texts, dict):
        # 支持 int/str 键
        if label in class_texts:
            return _normalize_caps(class_texts[label])
        s = str(label)
        if s in class_texts:
            return _normalize_caps(class_texts[s])
        print(f'[WARN] class_texts dict has no entry for label={label}')
        return []
    print(f'[WARN] unexpected class_texts type: {type(class_texts)}')
    return []


def _normalize_class_texts_for_current_sample(class_texts: Any, results: Dict) -> Any:
    # 尝试将 dict 规范成紧凑 0-based 列表；若不成功则原样返回
    if isinstance(class_texts, list):
        return [ _normalize_caps(v) for v in class_texts ]
    if isinstance(class_texts, dict):
        classes = results.get('classes', None)
        if isinstance(classes, list) and len(classes) > 0:
            return _build_compact_list_from_dict_with_classes(class_texts, classes)
        dense = _build_dense_list_from_numeric_dict(class_texts)
        if dense is not None:
            return dense
        # 保留 dict，后续通过 _get_class_texts 按 label 访问
        return {k: _normalize_caps(v) for k, v in class_texts.items()}
    # 其他类型：返回原样（后续会告警）
    return class_texts


def _infer_num_classes(class_texts: Any, results: Dict, max_num_samples: int) -> int:
    if isinstance(class_texts, list):
        return len(class_texts)
    if isinstance(class_texts, dict):
        # 若仍是 dict，尽量用 classes 的长度；否则退回 max_num_samples
        classes = results.get('classes', None)
        if isinstance(classes, list) and len(classes) > 0:
            return len(classes)
        # 使用可见的数值键上界 + 1 作为近似
        numeric_keys = [_to_int_or_none(k) for k in class_texts.keys()]
        numeric_keys = [k for k in numeric_keys if k is not None and k >= 0]
        if numeric_keys:
            return max(numeric_keys) + 1
        return max_num_samples
    # 未知类型
    return max_num_samples


def _extract_labels(results: Dict) -> List[int]:
    # 从多种可能字段提取标签为 int 列表
    if 'gt_labels' in results:
        arr = results['gt_labels']
        try:
            return [int(x) for x in arr]
        except Exception:
            return np.asarray(arr).astype(int).tolist()
    if 'gt_bboxes_labels' in results:
        arr = results['gt_bboxes_labels']
        try:
            return [int(x) for x in arr]
        except Exception:
            return np.asarray(arr).astype(int).tolist()
    if 'instances' in results and isinstance(results['instances'], (list, tuple)):
        labs = []
        for inst in results['instances']:
            try:
                labs.append(int(inst.get('bbox_label', inst.get('label', 0))))
            except Exception:
                v = inst.get('bbox_label', inst.get('label', 0))
                labs.append(int(np.asarray(v).astype(int)))
        return labs
    return []


# def _filter_gt_by_label_map(results: Dict, label2ids: Dict[int, int], gt_label_tag: Optional[str]) -> None:
#     # 根据 label2ids 过滤并重标注 gt
#     if gt_label_tag is not None and gt_label_tag in results:
#         labels_arr = np.asarray(results[gt_label_tag]).astype(int)
#         mask = np.array([int(l) in label2ids for l in labels_arr], dtype=bool)
#         if 'gt_bboxes' in results:
#             results['gt_bboxes'] = np.asarray(results['gt_bboxes'])[mask]
#         results[gt_label_tag] = labels_arr[mask]
#         # 重标注
#         remapped = np.array([label2ids[int(l)] for l in results[gt_label_tag]], dtype=int)
#         results[gt_label_tag] = remapped
#     # instances 也做相同处理
#     if 'instances' in results and isinstance(results['instances'], list):
#         new_insts = []
#         for inst in results['instances']:
#             try:
#                 l = int(inst.get('bbox_label', inst.get('label', 0)))
#             except Exception:
#                 l = int(np.asarray(inst.get('bbox_label', inst.get('label', 0))).astype(int))
#             if l in label2ids:
#                 inst['bbox_label'] = label2ids[l]
#                 new_insts.append(inst)
#         results['instances'] = new_insts

def _filter_gt_by_label_map(results, label2ids, gt_label_tag):
    # 读取原始字段
    raw_bboxes = results.get('gt_bboxes', [])
    raw_labels = results.get(gt_label_tag, results.get('gt_labels', []))

    # 1) 规范化 bbox/label（确保 bbox 为 4 元 float，label 为 int），并记录原始->清洗后的索引映射
    clean_bboxes, clean_labels, valid_idx = [], [], []
    for i, (bb, lb) in enumerate(zip(raw_bboxes, raw_labels)):
        try:
            bbf = [float(x) for x in bb]
            if len(bbf) != 4:
                if len(bbf) > 4:
                    bbf = bbf[:4]
                else:
                    bbf = bbf + [0.0] * (4 - len(bbf))
            clean_bboxes.append(bbf)
            clean_labels.append(int(lb))
            valid_idx.append(i)
        except Exception:
            # 跳过异常条目
            continue

    if len(clean_bboxes) == 0:
        # 无有效 GT，统一置空
        results['gt_bboxes'] = np.zeros((0, 4), dtype=np.float32)
        results['gt_labels'] = np.zeros((0,), dtype=np.int64)
        # 同步其它对齐字段为 0 长
        if 'gt_ignore_flags' in results:
            results['gt_ignore_flags'] = np.zeros((0,), dtype=np.bool_)
        if 'instances' in results and isinstance(results['instances'], list):
            results['instances'] = []
        return results

    bboxes_arr = np.asarray(clean_bboxes, dtype=np.float32)
    labels_arr = np.asarray(clean_labels, dtype=np.int64)

    # 2) 依据 label2ids 过滤（仅保留映射内的标签），并重映射标签
    keep_mask = np.array([int(l) in label2ids for l in labels_arr], dtype=bool)
    bboxes_arr = bboxes_arr[keep_mask]
    labels_arr = labels_arr[keep_mask]
    if bboxes_arr.shape[0] == 0:
        results['gt_bboxes'] = np.zeros((0, 4), dtype=np.float32)
        results['gt_labels'] = np.zeros((0,), dtype=np.int64)
        if 'gt_ignore_flags' in results:
            results['gt_ignore_flags'] = np.zeros((0,), dtype=np.bool_)
        if 'instances' in results and isinstance(results['instances'], list):
            results['instances'] = []
        return results
    remapped_labels = np.asarray([label2ids[int(l)] for l in labels_arr], dtype=np.int64)

    # 3) 将原始 mask 投影到其它同长度字段（如 gt_ignore_flags / instances）
    # 原始 mask（针对 raw 序列）若不存在则视为全 True
    orig_mask = np.ones((len(raw_bboxes),), dtype=bool)
    # 将原始 mask 投影到清洗后的 valid_idx
    projected_mask = np.array([orig_mask[i] for i in valid_idx], dtype=bool)
    # 与 keep_mask 联合，得到最终选择的清洗后索引
    final_mask = keep_mask & projected_mask  # 其实 projected_mask 现在通常全 True

    # 最终赋值
    results['gt_bboxes'] = bboxes_arr
    results['gt_labels'] = remapped_labels

    # 同步 gt_ignore_flags（若存在且长度与原始一致）
    if 'gt_ignore_flags' in results:
        ign = results['gt_ignore_flags']
        try:
            ign = np.asarray(ign).astype(bool)
        except Exception:
            ign = np.zeros((len(raw_bboxes),), dtype=bool)
        # 先按 valid_idx 投影，再按 keep_mask 过滤
        if ign.shape[0] == len(raw_bboxes):
            ign_proj = np.array([ign[i] for i in valid_idx], dtype=bool)
            results['gt_ignore_flags'] = ign_proj[keep_mask]
        else:
            # 长度不匹配则重置为全 False
            results['gt_ignore_flags'] = np.zeros((results['gt_labels'].shape[0],), dtype=np.bool_)

    # 同步 instances（若存在）
    if 'instances' in results and isinstance(results['instances'], list):
        new_insts = []
        for j, inst in enumerate(results['instances']):
            # 仅当该实例在 valid_idx 且被 keep_mask 保留才加入
            # 需要定位清洗后的位置：valid_idx -> 清洗索引
            # 构造 raw->clean 的反向映射
        # 构建 raw 索引到 clean 索引的映射
            raw2clean = {ri: ci for ci, ri in enumerate(valid_idx)}
        for ri, inst in enumerate(results['instances']):
            ci = raw2clean.get(ri, None)
            if ci is None:
                continue
            if not keep_mask[ci]:
                continue
            # 重标注 label
            try:
                l = int(inst.get('bbox_label', inst.get('label', 0)))
            except Exception:
                l = int(np.asarray(inst.get('bbox_label', inst.get('label', 0))).astype(int))
            if l not in label2ids:
                continue
            inst = dict(inst)
            inst['bbox_label'] = int(label2ids[l])
            # 规范 bbox 长度
            bb = inst.get('bbox', inst.get('bboxes', None))
            if bb is not None:
                try:
                    bbf = [float(x) for x in bb]
                    if len(bbf) != 4:
                        bbf = (bbf + [0.0, 0.0, 0.0, 0.0])[:4]
                    inst['bbox'] = bbf
                except Exception:
                    inst['bbox'] = [0.0, 0.0, 0.0, 0.0]
            new_insts.append(inst)
        results['instances'] = new_insts

    return results

@TRANSFORMS.register_module()
class RandomLoadText:

    def __init__(self,
                 text_path: str = None,
                 class_text_path: str = None,
                 prompt_format: str = '{}',
                 num_neg_samples: Tuple[int, int] = (80, 80),
                 max_num_samples: int = 80,
                 padding_to_max: bool = False,
                 padding_value: str = '',
                 **kwargs) -> None:
        """既兼容 baseline 也兼容 COD/LVIS 的文本加载与采样变换。"""
        self.prompt_format = prompt_format
        self.num_neg_samples = num_neg_samples
        self.max_num_samples = max_num_samples
        self.padding_to_max = padding_to_max
        self.padding_value = padding_value
        self.class_texts = None
        # 兼容两种参数名，优先 class_text_path
        path = class_text_path or text_path or kwargs.get('class_text_path') or kwargs.get('text_path')
        if path is not None:
            try:
                with open(path, 'r', encoding='utf-8') as f:
                    self.class_texts = json.load(f)
            except Exception as e:
                print(f'[WARN] RandomLoadText failed to load texts from {path}: {e}')
        self._printed_label_debug = False

    def __call__(self, results: Dict) -> Dict:
        # 选择文本库来源：优先上游注入（MultiModalDataset/LVISTextDataset），否则用本地加载
        class_texts_raw = results.get('texts', self.class_texts)
        if class_texts_raw is None:
            print('[WARN] No class_texts provided; will fallback to padding-only texts.')
            class_texts_raw = []

        # 将 dict 尽量规范为紧凑 0-based 列表
        class_texts = _normalize_class_texts_for_current_sample(class_texts_raw, results)
        num_classes = _infer_num_classes(class_texts, results, self.max_num_samples)

        # 首次打印调试信息
        if not self._printed_label_debug:
            src = 'results[texts]' if 'texts' in results else ('self.class_texts' if self.class_texts is not None else 'NONE')
            # print(f'[INFO] RandomLoadText: src={src}, type={type(class_texts_raw).__name__}, '
                #   f'normalized_type={type(class_texts).__name__}, num_classes={num_classes}')
            self._printed_label_debug = True

        # 提取正样本标签
        labels_list = _extract_labels(results)
        positive_labels = {int(l) for l in labels_list if 0 <= int(l) < num_classes}

        # 限制正样本数
        if len(positive_labels) > self.max_num_samples:
            positive_labels = set(random.sample(list(positive_labels), k=self.max_num_samples))

        # 计算可选负样本集合（尽量只从“有文本”的类中采样）
        all_labels = set(range(num_classes))
        # 估计哪些标签有可用文本
        def has_text(lbl: int) -> bool:
            caps = _get_class_texts(class_texts, lbl)
            return len(caps) > 0

        candidate_neg_labels = [l for l in (all_labels - positive_labels) if has_text(l)]
        # 如果无法判断（比如 class_texts 源极度稀疏），允许退化为全集
        if len(candidate_neg_labels) == 0:
            candidate_neg_labels = list(all_labels - positive_labels)

        # 采样负样本数量
        low, high = self.num_neg_samples
        # 防御：保证区间有效
        if low > high:
            low, high = high, low
        max_neg_possible = max(0, min(min(num_classes, self.max_num_samples) - len(positive_labels),
                                      len(candidate_neg_labels)))
        want_neg = 0 if max_neg_possible <= 0 else min(max_neg_possible, random.randint(low, high))
        negative_labels = random.sample(candidate_neg_labels, k=want_neg) if want_neg > 0 else []

        # 合并并打乱
        sampled_labels = list(positive_labels) + list(negative_labels)
        random.shuffle(sampled_labels)

        # 构建重标注映射
        label2ids = {label: i for i, label in enumerate(sampled_labels)}
        gt_label_tag = 'gt_labels' if 'gt_labels' in results else ('gt_bboxes_labels' if 'gt_bboxes_labels' in results else None)
        _filter_gt_by_label_map(results, label2ids, gt_label_tag)

        # 为每个采样标签选择一条文本
        texts: List[str] = []
        for label in sampled_labels:
            caps = _get_class_texts(class_texts, label)
            if not caps:
                print(f'[WARN] No captions for label {label}, using padding_value')
                sel = self.padding_value
            else:
                cap_id = random.randrange(len(caps))
                sel = self.prompt_format.format(caps[cap_id])
            texts.append(sel)

        # 填充到固定长度（可选）
        if self.padding_to_max:
            need = max(0, self.max_num_samples - len(texts))
            if need > 0:
                texts += [self.padding_value] * need

        results['texts'] = texts
        return results


@TRANSFORMS.register_module()
class LoadText:

    def __init__(self,
                 text_path: str = None,
                 prompt_format: str = '{}',
                 multi_prompt_flag: str = '/',
                 class_text_path: str = None) -> None:
        self.prompt_format = prompt_format
        self.multi_prompt_flag = multi_prompt_flag
        self.class_texts = None
        path = class_text_path or text_path
        if path is not None:
            try:
                with open(path, 'r', encoding='utf-8') as f:
                    self.class_texts = json.load(f)
            except Exception as e:
                print(f'[WARN] LoadText failed to load texts from {path}: {e}')

    def __call__(self, results: Dict) -> Dict:
        class_texts_raw = results.get('texts', self.class_texts)
        if class_texts_raw is None:
            print('[WARN] LoadText: no texts available; emitting empty strings.')
            results['texts'] = []
            return results

        class_texts = _normalize_class_texts_for_current_sample(class_texts_raw, results)
        num_classes = _infer_num_classes(class_texts, results, max_num_samples=len(class_texts) if isinstance(class_texts, list) else 0)

        texts: List[str] = []
        for i in range(num_classes):
            caps = _get_class_texts(class_texts, i)
            if not caps:
                sel = ''
            else:
                # 按需取第一条或拼接
                sel = caps[0]
                if isinstance(sel, str) and self.multi_prompt_flag and isinstance(caps, list) and len(caps) > 1:
                    # 如果需要多条拼接为一个 prompt，可自行调整；默认取第一条
                    pass
            texts.append(self.prompt_format.format(sel))

        results['texts'] = texts
        return results
