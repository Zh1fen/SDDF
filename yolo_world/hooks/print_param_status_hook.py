# Copyright (c) 2026 Yifeng Zhan and the SDDF contributors.
# SPDX-License-Identifier: GPL-3.0-only
# SDDF licensing/provenance notice updated on 2026-10-11.
# Applicable terms and sources: see LICENSE and third_party/THIRD_PARTY_NOTICES.md.

from mmengine.hooks import Hook
from mmengine.registry import HOOKS

@HOOKS.register_module()
class PrintParamStatusHook(Hook):
    """在训练开始前打印模型可训练/冻结参数情况。"""
    priority = 60

    def before_train(self, runner) -> None:
        model = getattr(runner, 'model', None)
        if model is None:
            return
        # unwrap DDP
        try:
            m = model.module
        except Exception:
            m = model
        total = 0
        trainable = 0
        runner.logger.info('=== Model parameter trainable status ===')
        for name, p in m.named_parameters():
            n = p.numel()
            total += n
            if p.requires_grad:
                trainable += n
                tag = 'TRAINABLE'
            else:
                tag = 'FROZEN'
            runner.logger.info(f'{tag:9s} {name:60s} shape={tuple(p.shape)} device={p.device}')
        runner.logger.info(f'Summary: trainable={trainable}/{total} params ({trainable/total:.4%})')
