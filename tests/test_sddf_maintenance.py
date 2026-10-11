# Copyright (c) 2026 Yifeng Zhan and the SDDF contributors.
# SPDX-License-Identifier: GPL-3.0-only
# SDDF licensing/provenance notice updated on 2026-10-11.
# Applicable terms and sources: see LICENSE and third_party/THIRD_PARTY_NOTICES.md.

"""CPU regression tests; no downloads or training datasets required."""

import copy
import json
import random
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest
import torch
from mmengine.config import Config
from mmengine.dataset import BaseDataset
from mmengine.registry import DefaultScope
from mmyolo.registry import MODELS
from torch import nn

from yolo_world.datasets.mm_dataset import MultiModalDataset
from yolo_world.datasets.lvis_text_dataset import LVISTextDataset
from yolo_world.datasets.text_utils import align_class_texts, load_class_texts
from yolo_world.datasets.transformers.mm_transforms import LoadText, RandomLoadText
from yolo_world.hooks.subtext_inject_hook import SubTextBankInjectHook
from yolo_world.models.dense_heads.sddf_contrastive_head import SDDFContrastiveHead


REPO_ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(autouse=True)
def limit_cpu_threads():
    previous = torch.get_num_threads()
    torch.set_num_threads(2)
    try:
        with DefaultScope.overwrite_default_scope('mmyolo'):
            yield
    finally:
        torch.set_num_threads(previous)


class DummyTextEncoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(()), requires_grad=False)
        self.dropout = nn.Dropout()
        self.calls = 0
        self.fail = False

    def forward(self, texts):
        self.calls += 1
        assert not self.training and not self.dropout.training
        if self.fail:
            raise RuntimeError('encoder failed')
        values = [[sum(map(ord, text)) for text in texts[0]]]
        return self.weight.new_tensor(values).unsqueeze(-1).repeat(1, 1, 8) * self.weight


class DummyBankHead(nn.Module):
    text_embed_dims = 8
    svd_enable = False
    svd_cfg = {}

    def __init__(self):
        super().__init__()
        self._sub_text_feats_raw = None
        self._sub_text_mask = None
        self.calls = 0

    def set_sub_text_bank(self, bank, mask):
        self.calls += 1
        self._sub_text_feats_raw = bank.detach().clone()
        self._sub_text_mask = mask.detach().clone()


def dummy_runner():
    model = nn.Module()
    model.backbone_text = DummyTextEncoder()
    model.bbox_head = nn.Module()
    model.bbox_head.head_module = DummyBankHead()
    model.frozen_bn = nn.BatchNorm1d(8)
    model.train()
    model.frozen_bn.eval()
    model.backbone_text.dropout.eval()
    return SimpleNamespace(model=model, rank=0, logger=Mock())


@pytest.mark.parametrize('fail', [False, True])
def test_hook_restores_mixed_training_modes_even_on_failure(fail):
    runner = dummy_runner()
    runner.model.backbone_text.fail = fail
    before = [module.training for module in runner.model.modules()]
    hook = SubTextBankInjectHook('unused.json')
    captions = {'0': ['class zero'], '1': ['class one']}
    if fail:
        with pytest.raises(RuntimeError, match='encoder failed'):
            hook._encode_and_inject(runner, captions)
        assert not hook._injected
    else:
        hook._encode_and_inject(runner, captions)
        assert hook._injected and len(hook.text_hash) == 64
        assert runner.model.bbox_head.head_module._sub_text_mask.all()
    assert [module.training for module in runner.model.modules()] == before


def test_hook_cache_tracks_text_encoder_model_dtype_and_bank():
    runner = dummy_runner()
    hook = SubTextBankInjectHook('unused.json', log_summary=False)
    captions = {'0': ['zero'], '1': ['one']}
    def inject():
        hook._encode_and_inject(runner, captions)
    inject()
    head = runner.model.bbox_head.head_module
    inject()
    assert head.calls == 1
    captions['0'] = ['changed zero']
    old_hash = hook.text_hash
    inject()
    assert head.calls == 2 and hook.text_hash != old_hash
    with torch.no_grad():
        runner.model.backbone_text.weight.add_(1)
    inject()
    assert head.calls == 3
    runner.model.double()
    inject()
    assert head.calls == 4 and head._sub_text_feats_raw.dtype == torch.float64
    head._sub_text_feats_raw = None
    inject()
    assert head.calls == 5
    runner = dummy_runner()
    inject()
    assert runner.model.bbox_head.head_module.calls == 1


def test_hook_does_not_silently_ignore_missing_descriptions_or_head():
    hook = SubTextBankInjectHook('unused.json', log_summary=False)
    runner = dummy_runner()
    with pytest.raises(ValueError, match='no sub-descriptions'):
        hook._encode_and_inject(runner, {'0': []})
    runner.model.bbox_head.head_module = nn.Identity()
    with pytest.raises(TypeError, match='does not support'):
        hook._encode_and_inject(runner, {'0': ['zero']})


def tiny_head_module():
    return MODELS.build(dict(
        type='SDDFYOLOv8HeadModule', num_classes=2, in_channels=[16, 32, 64],
        featmap_strides=[8, 16, 32], text_embed_dims=8, joint_space_dims=8,
        num_text_joint_learning_layers=1, svd_enable=False))


def test_copied_head_uses_its_own_projector_and_preserves_checkpoint_keys():
    original = tiny_head_module()
    original.set_sub_text_bank(torch.randn(2, 20, 8))
    copied = copy.deepcopy(original)
    assert list(copied.state_dict()) == list(original.state_dict())
    copied.load_state_dict(original.state_dict(), strict=True)
    for contrast in copied.cls_contrasts:
        assert contrast._projector_getter.__self__ is copied
        assert contrast._projector_getter() is copied.text_mlp
    raw = copied.cls_contrasts[0]._sub_text_feats_raw
    copied.cls_contrasts[0]._project_sub_text(raw).sum().backward()
    assert copied.text_mlp[0].weight.grad is not None
    assert original.text_mlp[0].weight.grad is None


@pytest.mark.parametrize('bad', [
    torch.zeros(0, 20, 8), torch.zeros(2, 20, 7),
    torch.full((2, 20, 8), float('nan')), torch.zeros(2, 20, 8, dtype=torch.long),
])
def test_head_rejects_invalid_bank(bad):
    with pytest.raises(ValueError):
        tiny_head_module().set_sub_text_bank(bad)


def test_invalid_mask_does_not_replace_an_existing_bank():
    contrast = SDDFContrastiveHead()
    contrast.set_sub_text_bank(torch.ones(2, 20, 8))
    old_bank = contrast._sub_text_feats_raw
    with pytest.raises(ValueError, match='mask'):
        contrast.set_sub_text_bank(torch.zeros(2, 20, 8), torch.ones(2, 20, 1))
    assert contrast._sub_text_feats_raw is old_bank


def test_projector_errors_propagate_and_coarse_logits_stay_unchanged():
    contrast = SDDFContrastiveHead()
    def broken_getter():
        raise RuntimeError('projector failed')
    contrast.set_projector_getter(broken_getter)
    with pytest.raises(RuntimeError, match='projector failed'):
        contrast._project_sub_text(torch.randn(2, 20, 8))
    image, text = torch.randn(2, 8, 4, 4), torch.randn(1, 2, 8)
    expected = (text @ image.flatten(2)).reshape(2, 2, 4, 4)
    assert torch.equal(contrast(image, text), expected)
    with pytest.raises(ValueError, match='text weights'):
        contrast(image, torch.randn(1, 2, 7))


@pytest.mark.parametrize('transform', [LoadText, RandomLoadText])
def test_required_text_files_fail_explicitly(tmp_path, transform):
    with pytest.raises(FileNotFoundError):
        transform(class_text_path=str(tmp_path / 'missing.json'))
    with pytest.raises(ValueError, match='requires class descriptions'):
        transform()({})


def test_description_mapping_validates_without_json_key_order_dependency(tmp_path):
    assert align_class_texts({'2': ['two'], '0': ['zero'], '1': ['one']}) == [
        ['zero'], ['one'], ['two']]
    assert align_class_texts({'10': ['ten'], '30': ['thirty']}, [30, 10]) == [
        ['thirty'], ['ten']]
    duplicate = tmp_path / 'duplicate.json'
    duplicate.write_text('{"0": ["first"], "0": ["second"]}', encoding='utf-8')
    with pytest.raises(ValueError, match='Duplicate'):
        load_class_texts(str(duplicate))


def test_random_text_sampling_contract_is_not_changed():
    transform = RandomLoadText(num_neg_samples=(0, 0), max_num_samples=40,
                               padding_to_max=True, padding_value='')
    sample = dict(texts=[[f'class {i}'] for i in range(87)],
                  gt_bboxes=np.array([[0., 0., 10., 10.]], dtype=np.float32),
                  gt_bboxes_labels=np.array([7], dtype=np.int64))
    random.seed(42)
    output = transform(sample)
    assert output['texts'] == ['class 7'] + [''] * 39
    # R05 is deliberately deferred: preserve the original packed GT field.
    assert output['gt_bboxes_labels'].tolist() == [7]
    assert output['gt_labels'].tolist() == [0]


def test_scale_configs_keep_shared_text_contract():
    configs = [Config.fromfile(REPO_ROOT / 'configs' / 'sddf' /
                               f'sddf_yolov8_{scale}_ovcod_d.py') for scale in ('s', 'm', 'l')]
    for cfg in configs:
        assert cfg.num_train_classes == 40 and cfg.num_test_classes == 87
        assert cfg.text_transform[0].type == 'RandomLoadText'
        assert cfg.text_transform[0].num_neg_samples == (0, 0)
        assert cfg.text_transform[0].max_num_samples == 40
        assert cfg.model.bbox_head.head_module.svd_cfg == configs[0].model.bbox_head.head_module.svd_cfg


def test_dataset_pipeline_is_not_shared_or_modified():
    class TinyDataset(BaseDataset):
        def load_data_list(self):
            return [dict(img_id=1)]
    dataset = TinyDataset()
    first, second = MultiModalDataset(dataset), MultiModalDataset(dataset)
    first.pipeline.transforms.append(lambda data: data)
    assert second.pipeline.transforms == []
    config = [dict(type='mmyolo.LoadText', prompt_format='{}')]
    snapshot = copy.deepcopy(config)
    first = MultiModalDataset(dataset, pipeline=config)
    second = MultiModalDataset(dataset, pipeline=config)
    first.pipeline.transforms[0].prompt_format = 'changed {}'
    assert second.pipeline.transforms[0].prompt_format == '{}'
    assert config == snapshot


def test_lvis_text_mapping_and_lazy_wrapper_use_annotation_order(tmp_path):
    categories = [dict(id=30, name='thirty', frequency='f'),
                  dict(id=10, name='ten', frequency='f'),
                  dict(id=20, name='twenty', frequency='f')]
    annotations = dict(categories=categories,
                       images=[dict(id=1, width=32, height=32,
                                    coco_url='http://images.cocodataset.org/example.jpg',
                                    neg_category_ids=[], not_exhaustive_category_ids=[])],
                       annotations=[dict(id=1, image_id=1, category_id=10,
                                         bbox=[2, 3, 10, 11], area=110, iscrowd=0)])
    annotation_path, text_path = tmp_path / 'annotations.json', tmp_path / 'texts.json'
    annotation_path.write_text(json.dumps(annotations), encoding='utf-8')
    text_path.write_text(json.dumps({'20': ['twenty'], '10': ['ten'], '30': ['thirty']}),
                         encoding='utf-8')
    dataset = LVISTextDataset(ann_file=str(annotation_path),
                              class_text_path=str(text_path), data_prefix={'img': ''},
                              pipeline=[], lazy_init=True, test_mode=True)
    wrapper = MultiModalDataset(dataset, lazy_init=True)
    sample = wrapper.get_data_info(0)
    assert sample['instances'][0]['bbox_label'] == 1
    assert sample['texts'] == [['thirty'], ['ten'], ['twenty']]
    assert wrapper.metainfo['classes'] == ('thirty', 'ten', 'twenty')
    assert sample['text_category_ids'] == [30, 10, 20]


def test_detector_missing_text_is_an_error_but_cached_tensor_inference_works():
    from yolo_world.models.detectors import SDDFDetector
    # Bypass construction to isolate text routing without downloading CLIP.
    model = SDDFDetector.__new__(SDDFDetector)
    nn.Module.__init__(model)
    model.backbone = nn.Identity()
    model.neck = nn.Identity()
    image = torch.ones(1, 3, 4, 4)
    with pytest.raises(ValueError, match='requires sample texts'):
        model.extract_feat(image, None)
    model.text_feats = torch.ones(1, 2, 8)
    image_features, text_features = model.extract_feat(image, None)
    assert image_features is image and text_features is model.text_feats


def test_hook_rebuild_restores_modes_if_bank_injection_fails():
    runner = dummy_runner()
    hook = SubTextBankInjectHook('unused.json', log_summary=False)
    before = [module.training for module in runner.model.modules()]
    def fail(bank, mask):
        raise RuntimeError('injection failed')
    runner.model.bbox_head.head_module.set_sub_text_bank = fail
    with pytest.raises(RuntimeError, match='injection failed'):
        hook._encode_and_inject(runner, {'0': ['zero']})
    assert not hook._injected
    assert [module.training for module in runner.model.modules()] == before


def test_neck_defaults_and_supplied_configs_are_isolated(monkeypatch):
    from yolo_world.models.necks.yolo_world_pafpn import YOLOWorldDualPAFPN, YOLOWorldPAFPN
    def initialize_parent(self, **kwargs):
        nn.Module.__init__(self)
        self.parent_cfg = kwargs
    monkeypatch.setattr(YOLOWorldPAFPN.__bases__[0], '__init__', initialize_parent)
    built = []
    def build(config):
        built.append(copy.deepcopy(config))
        return nn.Identity()
    monkeypatch.setattr(MODELS, 'build', build)
    arguments = dict(in_channels=[16, 32, 64], out_channels=[16, 32, 64],
                     guide_channels=8, embed_channels=[16, 32, 64], num_heads=[1, 1, 1])
    block, enhancer = dict(type='Example', options={'nested': [1]}), dict(type='Example')
    snapshot = copy.deepcopy((block, enhancer))
    first = YOLOWorldDualPAFPN(**arguments, block_cfg=block, text_enhancder=enhancer)
    second = YOLOWorldDualPAFPN(**arguments, block_cfg=block, text_enhancder=enhancer)
    first.block_cfg['options']['nested'].append(2)
    assert second.block_cfg['options']['nested'] == [1]
    assert (block, enhancer) == snapshot
    assert built[0]['text_channels'] == 8 and built[0]['num_feats'] == 3
    first.parent_cfg['norm_cfg']['eps'] = 99
    assert second.parent_cfg['norm_cfg']['eps'] == 0.001


def test_auxiliary_vision_backbone_uses_initialized_attributes(monkeypatch):
    from yolo_world.models.backbones.mm_backbone import AutoModel, HuggingVisionBackbone
    class TinyVision(nn.Module):
        def forward(self, pixel_values, output_hidden_states):
            assert output_hidden_states
            return SimpleNamespace(hidden_states=[pixel_values, pixel_values + 1],
                                   get=lambda key, default: default)
    monkeypatch.setattr(AutoModel, 'from_pretrained', lambda name: TinyVision())
    backbone = HuggingVisionBackbone('unused', out_indices=(1,))
    image = torch.zeros(1, 3, 4, 4)
    assert torch.equal(backbone(image)[0], image + 1)
    assert backbone.train() is backbone


@pytest.mark.parametrize('scale', ['s', 'm', 'l'])
def test_sddf_real_head_loss_and_backward_are_finite(scale):
    torch.manual_seed(20261011)
    cfg = Config.fromfile(REPO_ROOT / 'configs' / 'sddf' / f'sddf_yolov8_{scale}_ovcod_d.py')
    head_config = copy.deepcopy(dict(cfg.model.bbox_head))
    head_config.update(train_cfg=cfg.model.train_cfg, test_cfg=cfg.model.test_cfg)
    head = MODELS.build(head_config)
    head.head_module.set_sub_text_bank(torch.randn(87, 20, 512))
    images = tuple(torch.randn(2, channels, size, size, requires_grad=True)
                   for channels, size in zip(head.head_module.in_channels, (8, 4, 2)))
    samples = dict(bboxes_labels=torch.tensor([[0., 0., 10., 10., 50., 50.],
                                               [1., 7., 10., 10., 50., 50.]]),
                   img_metas=[dict(img_shape=(64, 64)), dict(img_shape=(64, 64))])
    losses = head.loss(images, torch.randn(1, 40, 512), samples)
    assert all(torch.isfinite(value).all() for value in losses.values())
    sum(losses.values()).backward()
    assert all(feature.grad is not None and torch.isfinite(feature.grad).all()
               for feature in images)
    assert head.head_module.text_mlp[0][0].weight.grad is not None
    head.eval()
    with torch.no_grad():
        outputs = head(images, torch.randn(1, 87, 512))
    assert all(value.shape[1] == 87 and torch.isfinite(value).all() for value in outputs[0])


def test_full_sddf_detector_train_predict_and_hook_without_downloads():
    from mmdet.structures import DetDataSample

    class TinyText512(nn.Module):
        def __init__(self):
            super().__init__()
            self.register_buffer('device_anchor', torch.zeros(1))

        def forward(self, texts):
            rows = [[sum(map(ord, text)) for text in row] for row in texts]
            features = self.device_anchor.new_tensor(rows).unsqueeze(-1)
            return features.repeat(1, 1, 512)

    cfg = Config.fromfile(REPO_ROOT / 'configs' / 'sddf' / 'sddf_yolov8_s_ovcod_d.py')
    model_config = copy.deepcopy(dict(cfg.model))
    # Only replace the CLIP encoder; use the real backbone, neck, and SDDF head.
    model_config['backbone_text'] = dict(type=TinyText512)
    model = MODELS.build(model_config)
    model.train()
    runner = SimpleNamespace(model=model, rank=0, logger=Mock())
    hook = SubTextBankInjectHook('unused.json', log_summary=False)
    captions = {str(i): [f'class {i}, description {j}' for j in range(20)] for i in range(87)}
    hook._encode_and_inject(runner, captions)
    assert model.training
    image = torch.randn(2, 3, 64, 64)
    samples = dict(bboxes_labels=torch.tensor([[0., 0., 10., 10., 50., 50.],
                                               [1., 7., 10., 10., 50., 50.]]),
                   img_metas=[dict(img_shape=(64, 64)), dict(img_shape=(64, 64))],
                   texts=[['class 0'] + [''] * 39, ['class 7'] + [''] * 39])
    losses = model(image, samples, mode='loss')
    assert all(torch.isfinite(value).all() for value in losses.values())
    sum(losses.values()).backward()
    assert model.bbox_head.head_module.text_mlp[0][0].weight.grad is not None
    model.eval()
    data_samples = [DetDataSample(metainfo=dict(
        img_shape=(64, 64), ori_shape=(64, 64), scale_factor=(1., 1.))) for _ in range(2)]
    for sample in data_samples:
        sample.texts = [f'class {i}' for i in range(87)]
    with torch.no_grad():
        predictions = model(image, data_samples, mode='predict')
    assert model.bbox_head.num_classes == 87
    assert len(predictions) == 2
    assert all(torch.isfinite(sample.pred_instances.scores).all() for sample in predictions)
    model.train()
    with torch.no_grad():
        model(image, samples, mode='loss')
    assert model.bbox_head.num_classes == 40
