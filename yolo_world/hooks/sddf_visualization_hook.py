# Copyright (c) 2026 Yifeng Zhan and the SDDF contributors.
# SPDX-License-Identifier: GPL-3.0-only
# SDDF licensing/provenance notice updated on 2026-10-11.
# Applicable terms and sources: see LICENSE and third_party/THIRD_PARTY_NOTICES.md.

import copy
import json
import os.path as osp
from typing import Any, Dict, List, Optional, Sequence, Set

import mmcv
from mmcv.ops import nms
from mmengine.dist import is_main_process
from mmengine.fileio import get
from mmengine.runner import Runner
from mmengine.utils import mkdir_or_exist
from mmdet.engine.hooks import DetVisualizationHook
from mmdet.structures import DetDataSample
from mmdet.visualization import DetLocalVisualizer
from mmyolo.registry import HOOKS, VISUALIZERS


@VISUALIZERS.register_module()
class SDDFLocalVisualizer(DetLocalVisualizer):
    """Draw prediction confidence as its original value in ``[0, 1]``."""

    @staticmethod
    def _format_prediction_label(name: str, score: float) -> str:
        return f'{name}: {score:.3f}'

    def _draw_instances(self, image, instances, classes, palette):
        if 'scores' not in instances:
            return super()._draw_instances(image, instances, classes, palette)

        draw_instances = copy.deepcopy(instances)
        label_names = []
        for index, label in enumerate(draw_instances.labels):
            if 'label_names' in draw_instances:
                name = draw_instances.label_names[index]
            else:
                name = classes[label] if classes is not None \
                    else f'class {label}'
            label_names.append(
                self._format_prediction_label(
                    str(name), float(draw_instances.scores[index])))

        draw_instances.label_names = label_names
        del draw_instances.scores
        return super()._draw_instances(image, draw_instances, classes, palette)


@HOOKS.register_module()
class SDDFVisualizationHook(DetVisualizationHook):
    """Save a small, representative set of detection visualizations.

    Images are sampled uniformly from the local test shard. Each output shows
    ground truth on the left and the highest-scoring predictions on the right.
    A JSON summary is written alongside the images.

    Args:
        max_samples: Maximum number of images to save. A non-positive value
            saves every sample. Defaults to 10.
        max_predictions: Maximum number of highest-scoring predictions drawn
            per image. A non-positive value keeps all predictions. Defaults
            to 1.
        nms_iou_threshold: IoU threshold for class-agnostic NMS applied only
            to the visualization copy. Defaults to 0.5.
    """

    def __init__(self,
                 max_samples: int = 10,
                 max_predictions: int = 1,
                 nms_iou_threshold: float = 0.5,
                 **kwargs) -> None:
        super().__init__(**kwargs)
        self.max_samples = max_samples
        self.max_predictions = max_predictions
        self.nms_iou_threshold = nms_iou_threshold
        self._seen_samples = 0
        self._saved_samples = 0
        self._target_indices: Set[int] = set()
        self._records: List[Dict[str, Any]] = []
        self._output_dir: Optional[str] = None

    @staticmethod
    def _uniform_indices(total: int, count: int) -> Set[int]:
        if total <= 0 or count == 0:
            return set()
        if count < 0 or count >= total:
            return set(range(total))
        if count == 1:
            return {total // 2}
        return {
            round(index * (total - 1) / (count - 1))
            for index in range(count)
        }

    def before_test(self, runner: Runner) -> None:
        if not is_main_process() or not self.draw:
            return

        sampler = getattr(runner.test_dataloader, 'sampler', None)
        try:
            total = len(sampler)
        except (TypeError, AttributeError):
            total = len(runner.test_dataloader.dataset)

        sample_count = self.max_samples if self.max_samples > 0 else -1
        self._target_indices = self._uniform_indices(total, sample_count)

        if self.test_out_dir is not None:
            output_dir = self.test_out_dir
            if not osp.isabs(output_dir):
                output_dir = osp.join(runner.work_dir, runner.timestamp,
                                       output_dir)
            mkdir_or_exist(output_dir)
            self._output_dir = output_dir

    def _class_names(self, labels) -> List[str]:
        classes = self._visualizer.dataset_meta.get('classes', ()) or ()
        names = []
        for label in labels.tolist():
            name = classes[label] if label < len(classes) else str(label)
            if name not in names:
                names.append(name)
        return names

    def _update_dataset_meta(self, data_sample: DetDataSample) -> None:
        """Use the prompt vocabulary as the class names for visualization."""
        texts = data_sample.metainfo.get('texts', None)
        if not isinstance(texts, (list, tuple)) or not texts:
            return

        classes = []
        for item in texts:
            if isinstance(item, str):
                classes.append(item)
            elif isinstance(item, (list, tuple)) and item:
                classes.append(str(item[0]))
            else:
                classes.append(str(len(classes)))

        dataset_meta = dict(self._visualizer.dataset_meta)
        dataset_meta['classes'] = tuple(classes)
        self._visualizer.dataset_meta = dataset_meta

    def _summarize(self, data_sample: DetDataSample, output_file: str,
                   sample_index: int) -> Dict[str, Any]:
        gt_instances = data_sample.get('gt_instances', None)
        pred_instances = data_sample.get('pred_instances', None)

        gt_count = len(gt_instances) if gt_instances is not None else 0
        gt_classes = []
        if gt_instances is not None and 'labels' in gt_instances:
            gt_classes = self._class_names(gt_instances.labels.cpu())

        pred_count = 0
        pred_classes = []
        top_score = None
        if pred_instances is not None and 'scores' in pred_instances:
            scores = pred_instances.scores.cpu()
            pred_count = len(pred_instances)
            if pred_count:
                top_score = round(float(scores.max().item()), 6)
                labels = pred_instances.labels.cpu()
                pred_classes = self._class_names(labels)

        return {
            'sample_index': sample_index,
            'image_id': data_sample.metainfo.get('img_id', None),
            'image_path': data_sample.img_path,
            'output_file': osp.basename(output_file),
            'ground_truth_count': gt_count,
            'ground_truth_classes': gt_classes,
            'prediction_count': pred_count,
            'prediction_classes': pred_classes,
            'top_score': top_score,
        }

    @staticmethod
    def _prepare_visualization_sample(
            data_sample: DetDataSample, max_predictions: int,
            nms_iou_threshold: float = 0.5) -> DetDataSample:
        visual_sample = data_sample.cpu()
        pred_instances = visual_sample.get('pred_instances', None)
        if pred_instances is not None and 'scores' in pred_instances:
            if len(pred_instances) and 'bboxes' in pred_instances:
                boxes = pred_instances.bboxes
                if hasattr(boxes, 'tensor'):
                    boxes = boxes.tensor
                _, keep = nms(boxes, pred_instances.scores,
                              nms_iou_threshold)
                pred_instances = pred_instances[keep]
            if max_predictions > 0 and len(pred_instances) > max_predictions:
                order = pred_instances.scores.argsort(descending=True)
                pred_instances = pred_instances[order[:max_predictions]]
            visual_sample.pred_instances = pred_instances

        for field in ('gt_instances', 'pred_instances', 'ignored_instances'):
            instances = visual_sample.get(field, None)
            if instances is None or 'bboxes' not in instances:
                continue
            if hasattr(instances.bboxes, 'tensor'):
                instances.bboxes = instances.bboxes.tensor
        return visual_sample

    def after_test_iter(self, runner: Runner, batch_idx: int, data_batch: dict,
                        outputs: Sequence[DetDataSample]) -> None:
        if not is_main_process() or not self.draw:
            return

        for data_sample in outputs:
            sample_index = self._seen_samples
            self._seen_samples += 1
            if sample_index not in self._target_indices:
                continue

            img_path = data_sample.img_path
            img_bytes = get(img_path, backend_args=self.backend_args)
            image = mmcv.imfrombytes(img_bytes, channel_order='rgb')
            self._update_dataset_meta(data_sample)
            visual_sample = self._prepare_visualization_sample(
                data_sample, self.max_predictions, self.nms_iou_threshold)

            output_file = None
            if self._output_dir is not None:
                basename = osp.basename(img_path)
                filename = f'{self._saved_samples + 1:03d}_{basename}'
                output_file = osp.join(self._output_dir, filename)

            self._visualizer.add_datasample(
                name=osp.basename(img_path),
                image=image,
                data_sample=visual_sample,
                draw_gt=True,
                draw_pred=True,
                show=self.show,
                wait_time=self.wait_time,
                out_file=output_file,
                pred_score_thr=self.score_thr,
                step=self._saved_samples,
            )

            self._saved_samples += 1
            if output_file is not None:
                self._records.append(
                    self._summarize(visual_sample, output_file, sample_index))

    def after_test(self, runner: Runner) -> None:
        if not is_main_process() or self._output_dir is None:
            return

        summary = {
            'max_predictions_per_image': self.max_predictions,
            'visualization_nms_iou_threshold': self.nms_iou_threshold,
            'saved_samples': self._saved_samples,
            'images': self._records,
        }
        summary_path = osp.join(self._output_dir, 'summary.json')
        with open(summary_path, 'w', encoding='utf-8') as file:
            json.dump(summary, file, ensure_ascii=False, indent=2)
