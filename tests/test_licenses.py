# Copyright (c) 2026 Yifeng Zhan and the SDDF contributors.
# SPDX-License-Identifier: GPL-3.0-only
# SDDF licensing/provenance notice updated on 2026-10-11.
# Applicable terms and sources: see LICENSE and third_party/THIRD_PARTY_NOTICES.md.

"""Check licensing materials without importing training dependencies."""

from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[1]


def test_complete_gpl_license_is_bundled() -> None:
    license_text = (REPO_ROOT / 'LICENSE').read_text(encoding='utf-8')

    assert license_text.lstrip().startswith('GNU GENERAL PUBLIC LICENSE')
    assert 'Version 3, 29 June 2007' in license_text
    assert 'END OF TERMS AND CONDITIONS' in license_text
    assert license_text.count('GNU GENERAL PUBLIC LICENSE') == 1
    assert 'MIT License' not in license_text
    assert (REPO_ROOT / 'LICENSES' / 'MMYOLO-GPL-3.0.txt').read_text(
        encoding='utf-8') == license_text


def test_readme_and_third_party_materials_are_consistent() -> None:
    readme = (REPO_ROOT / 'README.md').read_text(encoding='utf-8')
    notices = (REPO_ROOT / 'third_party' / 'THIRD_PARTY_NOTICES.md').read_text(
        encoding='utf-8')
    apache = (REPO_ROOT / 'LICENSES' / 'Apache-2.0.txt').read_text(encoding='utf-8')

    assert '[![License: GPLv3]' in readme
    assert '[![License: MIT]' not in readme
    assert 'GPL-3.0-only' in readme
    assert '(third_party/THIRD_PARTY_NOTICES.md)' in readme
    for project in ('YOLO-World', 'DOSOD', 'MMYOLO', 'MMDetection'):
        assert project in notices
    assert 'Apache License' in apache
    assert 'Copyright 2018-2023 OpenMMLab' in apache
    assert 'assets/' in notices
    assert 'checkpoints' in notices


def test_source_files_point_to_their_provenance() -> None:
    notices = (REPO_ROOT / 'third_party' / 'THIRD_PARTY_NOTICES.md').read_text(
        encoding='utf-8')

    for directory in ('yolo_world', 'tools', 'configs', 'tests'):
        for path in (REPO_ROOT / directory).rglob('*'):
            if not path.is_file() or path.suffix not in ('.py', '.sh'):
                continue
            if '__pycache__' in path.parts:
                continue
            relative_path = path.relative_to(REPO_ROOT).as_posix()
            header = '\n'.join(path.read_text(encoding='utf-8').splitlines()[:12])
            assert 'third_party/THIRD_PARTY_NOTICES.md' in header, relative_path
            assert f'`{relative_path}`' in notices, relative_path


def test_bundled_mmyolo_configs_do_not_require_a_clone() -> None:
    readme = (REPO_ROOT / 'README.md').read_text(encoding='utf-8')
    config_root = REPO_ROOT / 'third_party' / 'mmyolo' / 'configs'
    bundled_license = REPO_ROOT / 'third_party' / 'mmyolo' / 'LICENSE'

    assert 'git clone --branch v0.6.0' not in readme
    assert bundled_license.read_text(encoding='utf-8') == (
        REPO_ROOT / 'LICENSES' / 'MMYOLO-GPL-3.0.txt').read_text(encoding='utf-8')
    for scale in ('s', 'm', 'l'):
        assert (config_root / 'yolov8' / (
            f'yolov8_{scale}_syncbn_fast_8xb16-500e_coco.py')).is_file()
    assert (config_root / '_base_' / 'default_runtime.py').is_file()
