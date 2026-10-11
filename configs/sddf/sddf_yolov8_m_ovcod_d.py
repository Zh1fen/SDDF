# Copyright (c) 2026 Yifeng Zhan and the SDDF contributors.
# SPDX-License-Identifier: GPL-3.0-only
# SDDF licensing/provenance notice updated on 2026-10-11.
# Applicable terms and sources: see LICENSE and third_party/THIRD_PARTY_NOTICES.md.

_base_ = '../../third_party/mmyolo/configs/yolov8/yolov8_m_syncbn_fast_8xb16-500e_coco.py'

custom_imports = dict(
    imports=[
        'yolo_world',
        'yolo_world.models.dense_heads.sddf_head',
        'yolo_world.datasets.safe_albu',
        'yolo_world.datasets.lvis_text_dataset',
        'yolo_world.hooks.subtext_inject_hook',
        'yolo_world.hooks.print_param_status_hook',
    ],
    allow_failed_imports=False,
)

# Model and optimization settings.
num_test_classes = 87
num_train_classes = 40
max_epochs = 80
final_stage_epochs = 10
val_interval = 5
randomness = dict(seed=42, deterministic=True)

text_channels = 512
joint_space_dims = text_channels
num_text_joint_learning_layers = 3

base_lr = 2e-4
weight_decay = 0.05
train_batch_size_per_gpu = 8
num_workers = 32
persistent_workers = False

find_unused_parameters = False
pretrained_checkpoint = 'weights/dosod_mlp3x_m.pth'
load_from = pretrained_checkpoint

# SDDF model.
model = dict(
    type='SDDFDetector',
    num_train_classes=num_train_classes,
    num_test_classes=num_test_classes,
    data_preprocessor=dict(type='YOLOWDetDataPreprocessor'),
    backbone_text=dict(
        type='HuggingCLIPLanguageBackbone',
        model_name='openai/clip-vit-base-patch32',
        frozen_modules=['all'],
    ),
    bbox_head=dict(
        type='SDDFYOLOv8Head',
        aux_cov_loss_weight=5.0,
        head_module=dict(
            type='SDDFYOLOv8HeadModule',
            text_embed_dims=text_channels,
            joint_space_dims=joint_space_dims,
            num_text_joint_learning_layers=num_text_joint_learning_layers,
            num_classes=num_train_classes,
            svd_enable=True,
            svd_cfg=dict(
                min_components=3,
                max_components=10,
                variance_threshold=0.95,
                use_scaled=True,
                align_sign=True,
            ),
            sfglu_d_temp=1.0,
        ),
    ),
    train_cfg=dict(assigner=dict(num_classes=num_train_classes)),
)

# Text prompts and pipelines.
class_text_path = 'data/OVCOD-D/texts/generated_class_texts_id.json'

text_transform = [
    dict(
        type='RandomLoadText',
        num_neg_samples=(0, 0),
        max_num_samples=num_train_classes,
        padding_to_max=True,
        padding_value=''),
    dict(
        type='mmdet.PackDetInputs',
        meta_keys=('img_id', 'img_path', 'ori_shape', 'img_shape', 'flip',
                   'flip_direction', 'texts')),
]

train_pipeline = [
    *_base_.pre_transform,
    dict(
        type='YOLOv5RandomAffine',
        max_rotate_degree=0.0,
        max_shear_degree=0.0,
        scaling_ratio_range=(1 - _base_.affine_scale, 1 + _base_.affine_scale),
        max_aspect_ratio=_base_.max_aspect_ratio,
        border_val=(114, 114, 114)),
    dict(
        type='SafeAlbu',
        transforms=_base_.albu_train_transforms,
        bbox_params=dict(
            type='BboxParams',
            format='pascal_voc',
            label_fields=['gt_bboxes_labels', 'gt_ignore_flags']),
        keymap={'img': 'image', 'gt_bboxes': 'bboxes'},
    ),
    dict(type='YOLOv5KeepRatioResize', scale=_base_.img_scale),
    dict(
        type='LetterResize',
        scale=_base_.img_scale,
        allow_scale_up=True,
        pad_val=dict(img=114.0),
    ),
    *_base_.last_transform[1:-1],
    *text_transform,
]

train_pipeline_stage2 = [
    *_base_.pre_transform,
    dict(
        type='YOLOv5RandomAffine',
        max_rotate_degree=0.0,
        max_shear_degree=0.0,
        scaling_ratio_range=(1 - _base_.affine_scale * 0.5, 1 + _base_.affine_scale * 0.5),
        max_aspect_ratio=_base_.max_aspect_ratio,
        border_val=(114, 114, 114),
    ),
    dict(
        type='SafeAlbu',
        transforms=_base_.albu_train_transforms,
        bbox_params=dict(
            type='BboxParams',
            format='pascal_voc',
            label_fields=['gt_bboxes_labels', 'gt_ignore_flags'],
        ),
        keymap={'img': 'image', 'gt_bboxes': 'bboxes'},
    ),
    dict(type='YOLOv5KeepRatioResize', scale=_base_.img_scale),
    dict(
        type='LetterResize',
        scale=_base_.img_scale,
        allow_scale_up=True,
        pad_val=dict(img=114.0),
    ),
    *_base_.last_transform[1:-1],
    *text_transform,
]


test_pipeline = [
    *_base_.test_pipeline[:-1],
    dict(type='LoadText'),
    dict(
        type='mmdet.PackDetInputs',
        meta_keys=('img_id', 'img_path', 'ori_shape', 'img_shape',
                   'scale_factor', 'pad_param', 'texts')),
]

# OVCOD-D data paths.
train_ann = 'data/OVCOD-D/annotations/train.json'
val_ann = 'data/OVCOD-D/annotations/test.json'
train_img_prefix = 'data/OVCOD-D/images/train/'
val_img_prefix = 'data/OVCOD-D/images/test/'

train_dataloader = dict(
    batch_size=train_batch_size_per_gpu,
    num_workers=num_workers,
    persistent_workers=persistent_workers,
    pin_memory=True,
    sampler=dict(type='DefaultSampler', shuffle=True),
    collate_fn=dict(type='yolow_collate'),
    dataset=dict(
        type='MultiModalDataset',
        ann_file=train_ann,
        class_text_path=class_text_path,
        test_mode=False,
        pipeline=train_pipeline,
        dataset=dict(
            type='yolo_world.datasets.lvis_text_dataset.LVISTextDataset',
            ann_file=train_ann,
            class_text_path=class_text_path,
            data_root='',
            data_prefix=dict(img=train_img_prefix),
            filter_cfg=dict(filter_empty_gt=False, min_size=32),
            test_mode=False,
            pipeline=[],
        ),
    ),
)

val_dataloader = dict(
    batch_size=1,
    num_workers=2,
    persistent_workers=False,
    pin_memory=True,
    sampler=dict(type='DefaultSampler', shuffle=False),
    dataset=dict(
        type='MultiModalDataset',
        ann_file=val_ann,
        class_text_path=class_text_path,
        test_mode=True,
        pipeline=test_pipeline,
        dataset=dict(
            type='yolo_world.datasets.lvis_text_dataset.LVISTextDataset',
            ann_file=val_ann,
            data_root='',
            data_prefix=dict(img=val_img_prefix),
            test_mode=True,
            pipeline=[],
        ),
    ),
)

test_dataloader = val_dataloader

val_evaluator = dict(
    type='mmdet.LVISMetric',
    ann_file=val_ann,
    metric='bbox',
)
test_evaluator = val_evaluator

# Runtime and optimization.
default_hooks = dict(
    param_scheduler=dict(max_epochs=max_epochs),
    checkpoint=dict(
        type='CheckpointHook',
        interval=val_interval,
        save_best='lvis/bbox_AP',
        rule='greater',
        max_keep_ckpts=5,
    ),
)

custom_hooks = [
    dict(
        type='EMAHook',
        ema_type='ExpMomentumEMA',
        momentum=0.0001,
        update_buffers=True,
        strict_load=False,
        priority=49,
    ),
    dict(
        type='mmdet.PipelineSwitchHook',
        switch_epoch=max_epochs - final_stage_epochs,
        switch_pipeline=train_pipeline_stage2,
    ),
    dict(
        type='SubTextBankInjectHook',
        class_text_path=class_text_path,
        align_to_dataset=False,
    ),
    dict(
        type='PrintParamStatusHook',
    ),
]

train_cfg = dict(
    max_epochs=max_epochs,
    val_interval=val_interval,
    dynamic_intervals=[((max_epochs - final_stage_epochs), 1)],
)

optim_wrapper = dict(
    optimizer=dict(
        type='AdamW',
        lr=base_lr,
        weight_decay=weight_decay,
        batch_size_per_gpu=train_batch_size_per_gpu,
    ),
    paramwise_cfg=dict(
        bias_decay_mult=0.0,
        norm_decay_mult=0.0,
        custom_keys={
            'backbone.text_model': dict(lr_mult=0.01),
            'backbone': dict(lr_mult=0.5),
            'neck': dict(lr_mult=0.5),
            'head_module.text_mlp': dict(lr_mult=0.01),
            'logit_scale': dict(weight_decay=0.0)
        },
    ),
    constructor='YOLOWv5OptimizerConstructor',
    clip_grad=dict(max_norm=10.0),
)
