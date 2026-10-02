# Copyright (c) OpenMMLab. All rights reserved.
import json
import os
import os.path as osp
import tempfile
import warnings
from collections import OrderedDict
from typing import Dict, List, Optional, Sequence, Union

import numpy as np
from mmengine.fileio import get_local_path
from mmengine.logging import MMLogger

from mmyolo.registry import METRICS
from mmdet.evaluation.metrics import LVISMetric 

try:
    import lvis

    if getattr(lvis, '__version__', '0') >= '10.5.3':
        warnings.warn(
            'mmlvis is deprecated, please install official lvis-api by "pip install git+https://github.com/lvis-dataset/lvis-api.git"',  # noqa: E501
            UserWarning)
    from lvis import LVIS, LVISEval, LVISResults
except ImportError:
    lvis = None
    LVISEval = None
    LVISResults = None


@METRICS.register_module()
class LVISDifficultyMetric(LVISMetric):
    """LVIS metric that also reports AP grouped by image difficulty.

    This metric expects the ground-truth annotation file (LVIS/COCO-style JSON)
    to contain an image-level field like `camo_level` (e.g. mild/mod/severe).

    It will compute:
    - overall AP (IoU 0.5:0.95)
    - AP on images where `difficulty_key` == each value in `difficulty_values`

    Notes:
    - Unknown difficulty values are ignored.
    - If a group has no images, the corresponding AP is reported as NaN.

    Args:
        ann_file (str): Path to the LVIS-style annotation file with difficulty labels.
        difficulty_key (str): Image field name, default 'camo_level'.
        difficulty_values (Sequence[str]): Difficulty buckets to report.
        difficulty_suffix (str): Suffix format in output keys.
        **kwargs: Other args forwarded to LVISMetric.
    """

    default_prefix: Optional[str] = 'lvis_diff'

    def __init__(
        self,
        ann_file: str,
        metric: Union[str, List[str]] = 'bbox',
        classwise: bool = False,
        proposal_nums: Sequence[int] = (100, 300, 1000),
        iou_thrs: Optional[Union[float, Sequence[float]]] = None,
        metric_items: Optional[Sequence[str]] = None,
        format_only: bool = False,
        outfile_prefix: Optional[str] = None,
        collect_device: str = 'cpu',
        prefix: Optional[str] = None,
        file_client_args: dict = None,
        backend_args: dict = None,
        difficulty_key: str = 'camo_level',
        difficulty_values: Sequence[str] = ('mild', 'mod', 'severe'),
    ) -> None:
        if lvis is None:
            raise RuntimeError(
                'Package lvis is not installed. Please run "pip install '
                'git+https://github.com/lvis-dataset/lvis-api.git".')

        super().__init__(
            ann_file=ann_file,
            metric=metric,
            classwise=classwise,
            proposal_nums=proposal_nums,
            iou_thrs=iou_thrs,
            metric_items=metric_items,
            format_only=format_only,
            outfile_prefix=outfile_prefix,
            collect_device=collect_device,
            prefix=prefix,
            file_client_args=file_client_args,
            backend_args=backend_args,
        )

        self.ann_file = ann_file

        self.difficulty_key = difficulty_key
        self.difficulty_values = list(difficulty_values)
        self._difficulty_to_img_ids: Dict[str, List[int]] = {
            v: []
            for v in self.difficulty_values
        }

        # Load mapping from the annotation file.
        with get_local_path(ann_file, backend_args=self.backend_args) as local_path:
            gt = LVIS(local_path)
            for img in gt.dataset.get('images', []):
                img_id = img.get('id')
                if img_id is None:
                    continue
                level = img.get(self.difficulty_key)
                if level in self._difficulty_to_img_ids:
                    self._difficulty_to_img_ids[level].append(int(img_id))

    def _eval_ap_for_img_ids(
        self,
        lvis_gt: LVIS,
        result_file: str,
        metric: str,
        img_ids: List[int],
    ) -> float:
        """Run LVIS eval on a subset of images and return AP."""
        if len(img_ids) == 0:
            return float('nan')

        img_id_set = set(img_ids)

        # Build a GT subset to guarantee evaluation is restricted to img_ids
        dataset = lvis_gt.dataset
        subset = {
            'info': dataset.get('info', {}),
            'licenses': dataset.get('licenses', []),
            'categories': dataset.get('categories', []),
            'images': [img for img in dataset.get('images', [])
                       if img.get('id') in img_id_set],
            'annotations': [ann for ann in dataset.get('annotations', [])
                            if ann.get('image_id') in img_id_set],
        }

        tmp = tempfile.NamedTemporaryFile(suffix='.json', delete=False, mode='w', encoding='utf-8')
        tmp_pred = tempfile.NamedTemporaryFile(suffix='.json', delete=False, mode='w', encoding='utf-8')
        try:
            json.dump(subset, tmp)
            tmp.flush()
            subset_gt = LVIS(tmp.name)

            # Filter prediction results to subset image ids to satisfy LVISResults assertion
            with open(result_file, 'r', encoding='utf-8') as rf:
                preds = json.load(rf)
            if not isinstance(preds, list):
                raise ValueError('Predictions file is not a list')
            preds = [p for p in preds if p.get('image_id') in img_id_set]
            json.dump(preds, tmp_pred)
            tmp_pred.flush()

            lvis_dt = LVISResults(subset_gt, tmp_pred.name)
            iou_type = 'bbox' if metric == 'proposal' else metric
            lvis_eval = LVISEval(subset_gt, lvis_dt, iou_type)
            lvis_eval.params.imgIds = subset_gt.get_img_ids()
            lvis_eval.evaluate()
            lvis_eval.accumulate()
            lvis_eval.summarize()
            results = lvis_eval.get_results()
            return float(results.get('AP', float('nan')))
        finally:
            tmp.close()
            os.unlink(tmp.name)
            tmp_pred.close()
            os.unlink(tmp_pred.name)

    def compute_metrics(self, results: list) -> Dict[str, float]:
        logger: MMLogger = MMLogger.get_current_instance()

        gts, preds = zip(*results)

        tmp_dir = None
        if self.outfile_prefix is None:
            tmp_dir = tempfile.TemporaryDirectory()
            outfile_prefix = osp.join(tmp_dir.name, 'results')
        else:
            outfile_prefix = self.outfile_prefix

        # Load LVIS ground truth from the original annotation file to ensure
        # image ids and any image-level fields (e.g. difficulty) are consistent
        # with the annotations used to create difficulty groups.
        with get_local_path(self.ann_file, backend_args=self.backend_args) as local_ann:
            logger.info(f'Loading LVIS ground truth from {local_ann}')
            lvis_gt = LVIS(local_ann)
            # keep a reference for potential later use
            self._lvis_api = lvis_gt

        if self.cat_ids is None:
            self.cat_ids = self._lvis_api.get_cat_ids()
        if self.img_ids is None:
            self.img_ids = self._lvis_api.get_img_ids()

        result_files = self.results2json(preds, outfile_prefix)

        eval_results = OrderedDict()
        if self.format_only:
            logger.info('results are saved in ' f'{osp.dirname(outfile_prefix)}')
            return eval_results

        lvis_gt = self._lvis_api

        # Rebuild category and image id lists from the authoritative ann_file
        if self.cat_ids is None:
            self.cat_ids = lvis_gt.get_cat_ids()
        else:
            # ensure cat_ids matches GT
            self.cat_ids = lvis_gt.get_cat_ids()
        if self.img_ids is None:
            self.img_ids = lvis_gt.get_img_ids()
        else:
            self.img_ids = lvis_gt.get_img_ids()

        # Rebuild difficulty -> img_ids mapping from the authoritative ann file
        self._difficulty_to_img_ids = {v: [] for v in self.difficulty_values}
        for img in lvis_gt.dataset.get('images', []):
            img_id = img.get('id')
            if img_id is None:
                continue
            level = img.get(self.difficulty_key)
            if level in self._difficulty_to_img_ids:
                self._difficulty_to_img_ids[level].append(int(img_id))

        # Log counts for debugging
        counts_str = ', '.join([f'{k}={len(v)}' for k, v in self._difficulty_to_img_ids.items()])
        logger.info(f'Difficulty image counts: {counts_str}')

        # Only supports bbox/segm style metrics like LVISMetric.
        for metric in self.metrics:
            if metric == 'proposal_fast':
                # Keep same behavior as LVISMetric for proposal_fast.
                logger.warning(
                    'LVISDifficultyMetric does not add difficulty grouping for proposal_fast; '
                    'use LVISMetric if you need proposal_fast metrics.')
                continue

            logger.info(f'Evaluating {metric}...')

            try:
                # LVISResults may throw when predictions are empty
                _ = LVISResults(lvis_gt, result_files[metric])
            except Exception:
                logger.info('The testing results of the whole dataset is empty.')
                break

            # overall AP
            overall_ap = self._eval_ap_for_img_ids(
                lvis_gt=lvis_gt,
                result_file=result_files[metric],
                metric=metric,
                img_ids=list(self.img_ids),
            )
            eval_results[f'{metric}_AP'] = float('{:.3f}'.format(overall_ap)) if np.isfinite(overall_ap) else overall_ap

            # grouped AP
            for level in self.difficulty_values:
                img_ids = self._difficulty_to_img_ids.get(level, [])
                ap = self._eval_ap_for_img_ids(
                    lvis_gt=lvis_gt,
                    result_file=result_files[metric],
                    metric=metric,
                    img_ids=img_ids,
                )
                key = f'{metric}_AP_{level}'
                eval_results[key] = float('{:.3f}'.format(ap)) if np.isfinite(ap) else ap

        if tmp_dir is not None:
            tmp_dir.cleanup()
        return eval_results
