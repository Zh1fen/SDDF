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
    assert cfg.load_from.endswith(f'sddf_yolov8_{scale}_init.pth')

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
