# Copyright (c) 2026 Yifeng Zhan and the SDDF contributors.
# SPDX-License-Identifier: GPL-3.0-only
# SDDF licensing/provenance notice updated on 2026-10-11.
# Applicable terms and sources: see LICENSE and third_party/THIRD_PARTY_NOTICES.md.

from pathlib import Path

import pytest
from mmengine.config import Config
from mmyolo.registry import MODELS


REPO_ROOT = Path(__file__).resolve().parents[1]
CONFIG_DIR = REPO_ROOT / 'configs' / 'sddf'


@pytest.mark.parametrize('scale', ['s', 'm', 'l'])
def test_sddf_config_can_be_loaded(scale: str) -> None:
    config_path = CONFIG_DIR / f'sddf_yolov8_{scale}_ovcod_d.py'
    cfg = Config.fromfile(config_path)

    assert cfg.model.type == 'SDDFDetector'
    assert cfg.model.bbox_head.type == 'SDDFYOLOv8Head'
    assert cfg.model.bbox_head.head_module.type == 'SDDFYOLOv8HeadModule'
    assert cfg.load_from.endswith(f'dosod_mlp3x_{scale}.pth')

    head_module = MODELS.build(cfg.model.bbox_head.head_module)
    assert head_module.__class__.__name__ == 'SDDFYOLOv8HeadModule'
    assert len(head_module.gate_convs_glu) == 3


def test_sddf_registry_has_no_legacy_dosod_aliases() -> None:
    import yolo_world  # noqa: F401

    assert MODELS.get('SDDFDetector') is not None
    assert MODELS.get('SDDFYOLOv8Head') is not None
    assert MODELS.get('SDDFYOLOv8HeadModule') is not None
    assert MODELS.get('DOSODDetector') is None
    assert MODELS.get('DOSODYOLOv8Head_codfinetune') is None


@pytest.mark.parametrize('name', [
    'FGCLIP2TextBackbone',
    'RepSDDFContrastiveHead',
    'RepSDDFYOLOv8HeadModule',
    'RepSDDFYOLOv8HeadModuleDRobotics',
    'RepSDDFYOLOv8Head',
    'RepSDDFDetector',
])
def test_unused_auxiliary_models_are_not_registered(name: str) -> None:
    import yolo_world  # noqa: F401

    assert MODELS.get(name) is None


def test_unused_auxiliary_tools_are_not_shipped() -> None:
    from yolo_world.models.detectors import SDDFDetector

    assert not (REPO_ROOT / 'tools' / 'generate_image_prompts.py').exists()
    assert not (REPO_ROOT / 'tools' / 'reparameterize_yoloworld.py').exists()
    assert 'deploy' not in SDDFDetector.__dict__


def test_test_entry_point_keeps_evaluation_but_rejects_deploy(monkeypatch, capsys) -> None:
    import runpy
    import sys

    parse_args = runpy.run_path(str(REPO_ROOT / 'tools' / 'test.py'))['parse_args']
    monkeypatch.setattr(sys, 'argv', ['test.py', 'config.py', 'checkpoint.pth'])
    args = parse_args()
    assert args.show_num == 10
    assert args.show_max_predictions == 1
    assert not hasattr(args, 'deploy')

    monkeypatch.setattr(
        sys, 'argv', ['test.py', 'config.py', 'checkpoint.pth', '--deploy'])
    with pytest.raises(SystemExit) as error:
        parse_args()
    assert error.value.code == 2
    assert 'unrecognized arguments: --deploy' in capsys.readouterr().err


def test_visualization_samples_are_uniformly_distributed() -> None:
    import inspect
    from yolo_world.hooks.sddf_visualization_hook import (
        SDDFLocalVisualizer, SDDFVisualizationHook)

    parameters = inspect.signature(SDDFVisualizationHook).parameters
    assert parameters['max_samples'].default == 10
    assert parameters['max_predictions'].default == 1
    assert SDDFLocalVisualizer._format_prediction_label(
        'Insect', 0.62849) == 'Insect: 0.628'
    indices = SDDFVisualizationHook._uniform_indices(total=100, count=5)
    assert indices == {0, 25, 50, 74, 99}
    assert SDDFVisualizationHook._uniform_indices(total=3, count=-1) == {
        0, 1, 2
    }


def test_visualization_limits_predictions_without_mutating_results() -> None:
    import torch
    from mmengine.structures import InstanceData
    from mmdet.structures import DetDataSample
    from yolo_world.hooks.sddf_visualization_hook import SDDFVisualizationHook

    sample = DetDataSample()
    sample.pred_instances = InstanceData(
        scores=torch.tensor([0.2, 0.9, 0.8, 0.7]),
        labels=torch.tensor([0, 1, 2, 3]),
        bboxes=torch.tensor([
            [0.0, 0.0, 1.0, 1.0],
            [10.0, 10.0, 20.0, 20.0],
            [30.0, 30.0, 40.0, 40.0],
            [50.0, 50.0, 60.0, 60.0],
        ]),
    )

    visual_sample = SDDFVisualizationHook._prepare_visualization_sample(
        sample, max_predictions=2)

    assert len(sample.pred_instances) == 4
    assert visual_sample.pred_instances.labels.tolist() == [1, 2]


def test_subtext_bank_is_injected_for_all_evaluation_entry_points() -> None:
    from yolo_world.hooks.subtext_inject_hook import SubTextBankInjectHook

    hook = SubTextBankInjectHook(class_text_path='unused.json')
    calls = []
    hook._maybe_inject = calls.append
    runner = object()

    hook.before_train(runner)
    hook.before_val(runner)
    hook.before_test(runner)

    assert calls == [runner, runner, runner]
