# SDDF: Specificity-Driven Dynamic Focusing for Open-Vocabulary Camouflaged Object Detection (CVPR 2026)

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Paper](https://img.shields.io/badge/Paper-ArXiv-red.svg)](http://arxiv.org/abs/2603.26109)
[![Venue: CVPR 2026](https://img.shields.io/badge/Venue-CVPR_2026-blue.svg)](#)
[![Dataset](https://img.shields.io/badge/Dataset-HuggingFace-yellow.svg)](https://huggingface.co/datasets/Zhan1fen/OVCOD-D)
[![Dataset](https://img.shields.io/badge/Dataset-ModelScope-green.svg)](https://www.modelscope.cn/datasets/yifengzhan/OVCOD-D)

> **🚧 Update:**
> - **[2026/04/13]:** The OVCOD-D benchmark dataset is released on [Hugging Face](https://huggingface.co/datasets/Zhan1fen/OVCOD-D) and [ModelScope](https://www.modelscope.cn/datasets/yifengzhan/OVCOD-D)!
> - **[2026/03/25]:** Repository created. Our paper has been accepted by CVPR 2026! [**[ArXiv Paper]**](http://arxiv.org/abs/2603.26109)

## 📖 Introduction
Open-vocabulary object detection (OVOD) aims to detect known and unknown objects in the open world. However, camouflaged objects pose significant challenges due to high visual similarity with the background. We propose **SDDF**, which leverages specificity-aware sub-descriptions and a dynamic focusing mechanism to enhance the detector's discrimination capability.

## 📊 OVCOD-D Benchmark
[![Hugging Face](https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-Datasets-orange)](https://huggingface.co/datasets/Zhan1fen/OVCOD-D)

![Benchmark Pipeline](assets/benchmark_new_01.png)
*Figure: Construction pipeline of OVCOD-D dataset. We extend COD10K-D, NC4K-D, and cleaned CAMO-D with YOLO-style detection labels and an additional red imported fire ant nest subset, then reorganize them into 40 base and 47 novel classes. Qwen3-VL-Plus generates fine-grained image descriptions from which we derive a semantic prompt library for open-vocabulary camouflaged object detection.*

## ⚙️ Architecture
![SDDF Framework](assets/framework_01.png)
*Figure: Overall architecture of the proposed specificity-driven open-vocabulary camouflaged object detector.*

## Installation

The following environment has been verified with Python 3.8, PyTorch 2.1.2,
CUDA 12.1, MMCV 2.1.0, MMDetection 3.3.0, MMEngine 0.10.3, and MMYOLO
0.6.0. Install a PyTorch build compatible with your CUDA driver first.

```bash
conda create -n sddf python=3.8 -y
conda activate sddf

# Example for CUDA 12.1. Select another command from pytorch.org if needed.
pip install torch==2.1.2 torchvision==0.16.2 --index-url https://download.pytorch.org/whl/cu121

pip install -U openmim
mim install "mmcv==2.1.0"
pip install -r requirements.txt

mkdir -p third_party
git clone --branch v3.3.0 https://github.com/open-mmlab/mmdetection.git third_party/mmdetection
git clone --branch v0.6.0 https://github.com/open-mmlab/mmyolo.git third_party/mmyolo
pip install -e third_party/mmdetection
pip install -e third_party/mmyolo
```

The editable installs are intentional: the configs inherit MMYOLO files from
`third_party/mmyolo`, while Python should import the matching local source
trees. The provided launch scripts add the SDDF repository root to
`PYTHONPATH`; no global `PYTHONPATH` export is required.

## Dataset

Download OVCOD-D directly from either
[Hugging Face](https://huggingface.co/datasets/Zhan1fen/OVCOD-D) or
[ModelScope](https://www.modelscope.cn/datasets/yifengzhan/OVCOD-D), and place
the extracted dataset at `data/OVCOD_RAN/`, which is the path used by the
released configs.

```bash
git lfs install
git clone https://huggingface.co/datasets/Zhan1fen/OVCOD-D data/OVCOD_RAN
```

Dataset files are ignored by Git and should not be committed to this
repository.

## DOSOD Initialization Checkpoints

SDDF uses the official DOSOD S/M/L checkpoints for initialization. Download
them from the [D-Robotics/DOSOD Hugging Face repository](https://huggingface.co/D-Robotics/DOSOD)
and keep their original filenames:

```bash
mkdir -p weights
wget -P weights https://huggingface.co/D-Robotics/DOSOD/resolve/main/dosod_mlp3x_s.pth
wget -P weights https://huggingface.co/D-Robotics/DOSOD/resolve/main/dosod_mlp3x_m.pth
wget -P weights https://huggingface.co/D-Robotics/DOSOD/resolve/main/dosod_mlp3x_l.pth
```

Do not mix checkpoints across scales: the S, M, and L backbones have different
channel widths. Checkpoint files are ignored by Git.

## Training and Evaluation

Run single-node distributed training from the repository root. The second
argument is the number of GPUs.

```bash
bash tools/dist_train.sh configs/sddf/sddf_yolov8_s_ovcod_d.py 1
bash tools/dist_train.sh configs/sddf/sddf_yolov8_m_ovcod_d.py 1
bash tools/dist_train.sh configs/sddf/sddf_yolov8_l_ovcod_d.py 1
```

Evaluate a checkpoint with:

```bash
bash tools/dist_test.sh configs/sddf/sddf_yolov8_l_ovcod_d.py \
    /path/to/checkpoint.pth 1
```

Install the development dependencies and run the lightweight configuration and
registry checks before submitting changes:

```bash
pip install -r requirements/dev_requirements.txt
pytest -q tests/test_sddf_smoke.py
```

## 🏆 Main Results

### 1. Comparison with Open-Vocabulary Object Detectors
Evaluated on the union of base and novel classes on the OVCOD-D dataset.

| Method | Backbone | Params | Pre-train | AP | AP<sub>50</sub> | AP<sub>75</sub> | AP<sub>m</sub> | AP<sub>l</sub> |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Grounding DINO-T | Swin-T | 172M | O365, GoldG | 34.8 | 43.9 | 37.7 | - | - |
| YOLOE-M | YOLOv8-M | 94M | O365, GoldG | 39.9 | 47.7 | 42.7 | - | - |
| YOLO-World-L | YOLOv8-L | 110M | O365, GoldG | 45.7 | 63.2 | 48.9 | 22.9 | 48.4 |
| DOSOD-L | YOLOv8-L | 108M | O365, GoldG | 53.4 | 73.1 | 56.2 | 26.4 | 56.3 |
| **SDDF-L (Ours)** | **YOLOv8-L** | **109M** | **O365, GoldG** | **56.4** | **76.4** | **60.7** | **34.4** | **59.0** |

### 2. Comparison with SOTA COD Methods
Comparison with State-of-the-Art Camouflaged Object Detection methods.

| Method | Backbone | AP | AP<sub>50</sub> | AP<sub>75</sub> |
| :--- | :---: | :---: | :---: | :---: |
| SINet-V2 | ResNet-50 | 40.2 | 69.3 | 39.4 |
| FSPNet | Swin-T | 47.9 | 76.2 | 49.4 |
| CamoFormer | Swin-T | 55.6 | 80.2 | 59.0 |
| HDPNet | ViT-B | 56.3 | **81.5** | 59.6 |
| **SDDF-L (Ours)** | **YOLOv8-L** | **56.4** | 76.4 | **60.7** |

## 🖼️ Qualitative Results
![Qualitative Results](assets/qualitative.png)
*Figure: Visualization of detection bounding boxes and heatmap representations.*

## 📧 Contact
If you have any questions, please feel free to contact us or open an issue.

## 📝 Citation
If you find our work helpful for your research, please consider citing:

```bibtex
@article{liang2026sddf,
  title={SDDF: Specificity-Driven Dynamic Focusing for Open-Vocabulary Camouflaged Object Detection},
  author={Liang, Jiaming and Zhan, Yifeng and Liu, Chunlin and Zheng, Weihua and Peng, Bingye and Liang, Qiwei and Cai, Boyang and Mai, Xiaochun and Nie, Qiang},
  journal={arXiv preprint arXiv:2603.26109},
  year={2026}
}
```
