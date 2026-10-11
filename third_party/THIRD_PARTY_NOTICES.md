# Third-Party Code and Licensing Notices

## Scope and SDDF contributions

This document describes the source distributed in this repository and accompanies
the GNU GPL version 3 text in `LICENSE`.

Unless explicitly linked otherwise, local paths in this document are relative
to the SDDF repository root, not the directory containing this document.

Copyright (c) 2026 Yifeng Zhan and the SDDF contributors, for their contributions.
Existing upstream copyrights are retained. The SDDF author representative confirmed
on 2026-10-11 that the coauthors authorize the source release and inclusion of the
paper figures. That confirmation does not transfer any upstream copyright.

The combined SDDF derivative program is distributed under GPL version 3.
SDDF-authored source contributions are licensed under `GPL-3.0-only`.
This is not a replacement of the licenses on independent third-party components.
Original MIT, Apache, GPL, copyright, patent, and attribution notices, where
applicable to included upstream material, must remain with that material.

## Upstream projects

| Project | Source and verified reference | Repository license | Local material |
| --- | --- | --- | --- |
| YOLO-World | [AILab-CVC/YOLO-World](https://github.com/AILab-CVC/YOLO-World/tree/4f70adbaacf5685bd9ec5bea85f1f91057f6fc0b), reference commit `4f70adbaacf5685bd9ec5bea85f1f91057f6fc0b` | GPLv3; [reference LICENSE](https://github.com/AILab-CVC/YOLO-World/blob/4f70adbaacf5685bd9ec5bea85f1f91057f6fc0b/LICENSE) | Much of `yolo_world/` and several `tools/` scripts; local optional checkout `third_party/YOLO-World/` |
| DOSOD | [D-Robotics-AI-Lab/DOSOD](https://github.com/D-Robotics-AI-Lab/DOSOD/tree/c50129b5badf6ed7bb85e692ab493d8bdb58da6a), audit reference `c50129b5badf6ed7bb85e692ab493d8bdb58da6a` | GPLv3; [reference LICENSE](https://github.com/D-Robotics-AI-Lab/DOSOD/blob/c50129b5badf6ed7bb85e692ab493d8bdb58da6a/LICENSE) | SDDF detector/head adaptations and joint-space text projection |
| MMYOLO | [open-mmlab/mmyolo](https://github.com/open-mmlab/mmyolo/tree/v0.6.0), `v0.6.0` | GPLv3; [original LICENSE](https://github.com/open-mmlab/mmyolo/blob/v0.6.0/LICENSE), copied to `LICENSES/MMYOLO-GPL-3.0.txt` | Config inheritance and runtime dependency; locally retained `third_party/mmyolo/configs/` |
| MMDetection | [open-mmlab/mmdetection](https://github.com/open-mmlab/mmdetection/tree/v3.3.0), runtime `v3.3.0` | Apache-2.0; [original LICENSE](https://github.com/open-mmlab/mmdetection/blob/v3.3.0/LICENSE), copied to `LICENSES/Apache-2.0.txt` | Dataset, head, and transform interfaces; OpenMMLab-derived utilities/entry points; optional local source checkout |

The existing MMYOLO configuration snapshot and `third_party/mmyolo/LICENSE`
are included in SDDF source releases. A separate MMYOLO clone is unnecessary;
the runtime Python package is still installed as `mmyolo==0.6.0` using pip.
This is a configuration snapshot, not the full MMYOLO repository. The optional
local YOLO-World and MMDetection checkouts remain excluded from Git.

Existing local configuration differences, recorded on 2026-10-11 and preserved
without changing their contents in this packaging update:

- `third_party/mmyolo/configs/_base_/default_runtime.py`: additional commented-out
  experiment logging configuration compared with the installed MMYOLO 0.6.0 copy.
- `third_party/mmyolo/configs/yolov8/yolov8_s_syncbn_fast_8xb16-500e_coco.py`:
  an additional image-loading transform and commented-out SGD momentum/nesterov
  settings compared with that reference. These local differences are retained
  to preserve the already validated SDDF training configuration.

The reference commits identify versions checked during the 2026-10-11 provenance
review, not a claim that every historical file was originally copied from those
exact commits. The original DOSOD import commit and the exact commit of the local
MMDetection source snapshot were not recorded in the available project history.

The upstream YOLO-World and DOSOD files contain Tencent copyright notices; the
segmentation head additionally identifies Lin Song, and some preprocessing,
dataset utility, and training/testing entry-point files identify OpenMMLab.
These notices are retained rather than reassigned to SDDF.

YOLO-World and DOSOD include Apache-2.0 package metadata that differs from their
GPLv3 repository LICENSE files. This project does not treat that inconsistent
metadata as a separate permissive relicensing grant. Applicable file-level
OpenMMLab / Apache notices are nevertheless preserved.

## File-level provenance

The following comparison was made before the licensing comments added on
2026-10-11. "Unchanged" describes the comparison to the locally available
YOLO-World reference, not an assertion about all earlier history.

| Distributed file | YOLO-World reference comparison |
| --- | --- |
| `yolo_world/__init__.py` | Unchanged source |
| `yolo_world/datasets/__init__.py` | Unchanged source |
| `yolo_world/datasets/mm_dataset.py` | Adapted / maintained in SDDF |
| `yolo_world/datasets/transformers/__init__.py` | Adapted / maintained in SDDF |
| `yolo_world/datasets/transformers/mm_mix_img_transforms.py` | Adapted / maintained in SDDF |
| `yolo_world/datasets/transformers/mm_transforms.py` | Adapted / maintained in SDDF |
| `yolo_world/datasets/utils.py` | Adapted / maintained in SDDF |
| `yolo_world/datasets/yolov5_cc3m_grounding.py` | Unchanged source |
| `yolo_world/datasets/yolov5_lvis.py` | Unchanged source |
| `yolo_world/datasets/yolov5_mixed_grounding.py` | Unchanged source |
| `yolo_world/datasets/yolov5_obj365v1.py` | Unchanged source |
| `yolo_world/datasets/yolov5_obj365v2.py` | Unchanged source |
| `yolo_world/datasets/yolov5_v3det.py` | Unchanged source |
| `yolo_world/engine/__init__.py` | Unchanged source |
| `yolo_world/engine/optimizers/__init__.py` | Unchanged source |
| `yolo_world/engine/optimizers/yolow_v5_optim_constructor.py` | Unchanged source |
| `yolo_world/models/__init__.py` | Adapted / maintained in SDDF |
| `yolo_world/models/assigner/__init__.py` | Unchanged source |
| `yolo_world/models/assigner/task_aligned_assigner.py` | Unchanged source |
| `yolo_world/models/backbones/__init__.py` | Unchanged source |
| `yolo_world/models/backbones/mm_backbone.py` | Adapted / maintained in SDDF |
| `yolo_world/models/data_preprocessors/__init__.py` | Unchanged source |
| `yolo_world/models/data_preprocessors/data_preprocessor.py` | Adapted / maintained in SDDF |
| `yolo_world/models/dense_heads/__init__.py` | Adapted / maintained in SDDF |
| `yolo_world/models/dense_heads/yolo_world_head.py` | Adapted / maintained in SDDF |
| `yolo_world/models/dense_heads/yolo_world_seg_head.py` | Unchanged source |
| `yolo_world/models/detectors/__init__.py` | Adapted / maintained in SDDF |
| `yolo_world/models/detectors/yolo_world.py` | Adapted / maintained in SDDF |
| `yolo_world/models/layers/__init__.py` | Unchanged source |
| `yolo_world/models/layers/yolo_bricks.py` | Unchanged source |
| `yolo_world/models/necks/__init__.py` | Unchanged source |
| `yolo_world/models/necks/yolo_world_pafpn.py` | Adapted / maintained in SDDF |
| `yolo_world/version.py` | Unchanged source |
| `tools/dist_test.sh` | Adapted / maintained in SDDF |
| `tools/dist_train.sh` | Adapted / maintained in SDDF |
| `tools/generate_text_prompts.py` | Unchanged source |
| `tools/test.py` | Adapted / maintained in SDDF |
| `tools/train.py` | Adapted / maintained in SDDF |

OpenMMLab copyright notices in `yolo_world/models/data_preprocessors/data_preprocessor.py`,
`yolo_world/datasets/utils.py`, `tools/train.py`, and `tools/test.py` are
retained. These files also have YOLO-World and/or SDDF adaptations; the root GPL
distribution terms do not erase the original Apache-2.0 obligations.

Additional or renamed project files:

| Distributed file | Source / adaptation |
| --- | --- |
| `yolo_world/datasets/lvis_text_dataset.py` | SDDF dataset adapter using MMDetection's LVISV1Dataset |
| `yolo_world/datasets/text_utils.py` | SDDF class-description validation and category-order alignment utilities |
| `yolo_world/datasets/safe_albu.py` | SDDF adapter using Albumentations and OpenMMLab interfaces |
| `yolo_world/hooks/print_param_status_hook.py` | SDDF training diagnostic hook |
| `yolo_world/hooks/sddf_visualization_hook.py` | SDDF visualization using OpenMMLab visualization interfaces |
| `yolo_world/hooks/subtext_inject_hook.py` | SDDF subtext injection |
| `yolo_world/models/dense_heads/sddf_contrastive_head.py` | YOLO-World / DOSOD contrastive-head structure; SDDF adaptations |
| `yolo_world/models/dense_heads/sddf_head.py` | DOSOD / YOLO-World / MMYOLO head structure; SDDF adaptations |
| `yolo_world/models/dense_heads/sddf_text_bank.py` | SDDF text-bank implementation extracted from the adapted SDDF head |
| `yolo_world/models/detectors/sddf.py` | DOSOD detector and YOLO-World; renamed and adapted for SDDF |
| `tools/generate_ovcod_d_annotations.py` | SDDF dataset conversion utility |
| `configs/sddf/sddf_yolov8_l_ovcod_d.py` | SDDF configuration extending MMYOLO / DOSOD model configuration |
| `configs/sddf/sddf_yolov8_m_ovcod_d.py` | SDDF configuration extending MMYOLO / DOSOD model configuration |
| `configs/sddf/sddf_yolov8_s_ovcod_d.py` | SDDF configuration extending MMYOLO / DOSOD model configuration |
| `tests/test_sddf_smoke.py` | SDDF tests |
| `tests/test_sddf_maintenance.py` | SDDF lifecycle, input-contract and backward regression tests |
| `tests/test_licenses.py` | SDDF licensing regression tests, added in this licensing update |

SDDF changes include the detector/head names and integration, subtext banks,
SVD-derived prototypes, specificity-aware dynamic fusion and SF-GLU gating,
dataset adapters, injection hooks, visualization, annotation conversion,
training/testing integration, and S/M/L OVCOD-D configurations.
Upstream model class names were renamed during the SDDF adaptation; renaming does
not remove upstream license obligations.

Licensing/provenance comments were added on 2026-10-11. This licensing update
does not change executable model, training, dataset, or evaluation logic.

## Runtime dependencies and external model code

Installed dependencies such as PyTorch, Transformers, NumPy, Albumentations,
Pillow, MMCV, MMEngine, and LVIS retain their own distribution licenses and notices.
Importing these packages is not a claim that their entire source is bundled or
owned by SDDF. If dependency source, wheels, or binaries are redistributed,
their specific versions and notices must be reviewed and included separately.

Unused FGCLIP2 remote-code loading, SDDF reparameterized deployment variants,
and image-prompt/checkpoint-conversion utilities were removed on 2026-10-11.
The normal SDDF training and evaluation implementations are retained.

Maintenance changes on 2026-10-11 add hook mode restoration and cache checks,
deepcopy-safe projector callbacks, isolated neck configuration defaults,
explicit invalid-input errors, and regression tests. Training text sampling,
SVD prototype construction, SF-GLU and auxiliary-loss formulas are retained.

The pre-change first-party review covered all 54 Python/shell files under `yolo_world/`,
`tools/`, `configs/`, and `tests/`, including copyright/source-link searches,
imports, and comparison with the available YOLO-World reference and selected
DOSOD files. No additional explicitly attributed copied project was found.
This is a bounded provenance inspection, not proof that every unattributed
fragment is original or a full audit of transitive dependencies.

## Non-code materials

- `assets/`: paper figures included with the SDDF authors' permission for
  repository documentation. The source-code GPL does not grant a separate
  blanket reuse license for figures or their underlying images.
- OVCOD-D: external dataset; use its own distribution terms and the terms of its
  underlying data sources. No dataset relicensing is performed here.
- DOSOD initialization checkpoints and CLIP/other pretrained models: external
  downloads, not bundled with this source release. Access to a download does not
  itself establish redistribution rights; follow the respective model terms.

## Redistribution checklist

1. Include root `LICENSE`, `third_party/THIRD_PARTY_NOTICES.md`, and `LICENSES/`
   in source releases.
2. Preserve original copyright and license notices and identify source changes.
3. When bundling any `third_party/` source/configuration, include its original
   LICENSE and applicable NOTICE files. The current configs-only MMYOLO snapshot
   has been supplied with a copy of its GPLv3 LICENSE for archive distribution.
4. Do not describe the combined SDDF derivative program as MIT or as closed-source
   permissively licensed software.
5. Provide GPL-covered corresponding source when distributing covered binaries;
   dependency notices and any additional applicable obligations still apply.
6. Review non-code materials and any new upstream components separately.
7. Previously shared archives and published tags are not updated automatically
   by changing the working tree. Replace or clearly supersede obsolete release
   artifacts; do not rewrite historical authorship or promise retroactive fixes.

If a contributor identifies an unrecorded source or conflicting permission,
review that item before including it in a new public release.
