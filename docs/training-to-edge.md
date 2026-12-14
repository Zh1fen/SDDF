# SDDF on the Edge: From Training to Inference on RDK X5

**English** · [简体中文](training-to-edge.zh-CN.md) &nbsp; · &nbsp; [SDDF](../README.md) / [RDK X5](../deployment/rdkx5)

**Train on GPU** → `.pth` &nbsp; → &nbsp; **Build on x86-64** → `.onnx` → `.bin` &nbsp; → &nbsp; **Run on RDK X5** → AP & FPS

Follow one SDDF-S checkpoint from GPU training to inference on the RDK X5. You’ll measure AP in PyTorch, export the model to ONNX, compile a quantized BIN, then measure AP and throughput on the board.

Already have a trained checkpoint? Start at [step 3](#3-export-to-onnx-and-compile-a-quantized-bin). For SDDF-M or SDDF-L, change both `SIZE=s` assignments to `m` or `l` and use the matching checkpoint.

## 1. Set up the code and dataset

Clone SDDF with its deployment submodule on your training machine.

```bash
git clone --recurse-submodules https://github.com/Zh1fen/SDDF.git
cd SDDF
```

If you already have an SDDF checkout, run `git submodule update --init deployment/rdkx5` from its root. Run the remaining commands from the **SDDF root directory**.

Set up the training environment on a Linux machine with an NVIDIA GPU. These commands use CUDA 12.1.

```bash
conda create -n sddf python=3.8 -y
conda activate sddf
pip install torch==2.1.2 torchvision==0.16.2 --index-url https://download.pytorch.org/whl/cu121
pip install mmcv==2.1.0 -f https://download.openmmlab.com/mmcv/dist/cu121/torch2.1/index.html
pip install -r requirements.txt
```

Download OVCOD-D from ModelScope and arrange the images, annotations, and class descriptions as shown below. The training configuration also loads the `openai/clip-vit-base-patch32` text encoder. [Download OVCOD-D](https://www.modelscope.cn/datasets/yifengzhan/OVCOD-D)

```text
data/OVCOD-D/
├── images/train/
├── images/test/
├── annotations/train.json
├── annotations/test.json
└── texts/generated_class_texts_id.json
```

## 2. Train SDDF-S and measure PyTorch AP

Set `GPUS` to the number of GPUs you’ll use. Training starts from the matching DOSOD checkpoint and saves the results under `work_dirs/`.

```bash
SIZE=s
GPUS=8
CONFIG="configs/sddf/sddf_yolov8_${SIZE}_ovcod_d.py"
RUN="work_dirs/sddf-${SIZE}"
mkdir -p weights
wget -nc -P weights "https://huggingface.co/D-Robotics/DOSOD/resolve/main/dosod_mlp3x_${SIZE}.pth"
bash tools/dist_train.sh "$CONFIG" "$GPUS" --work-dir "$RUN"
```

Once training finishes, list the checkpoints saved for the best validation AP and choose one to deploy.

```bash
find "$RUN" -type f -name 'best*.pth'
```

Replace the sample path with the file you picked. Record `lvis/bbox_AP` from the test log. Use this same checkpoint in step 3 so you can compare AP before and after quantization.

```bash
PTH="work_dirs/sddf-${SIZE}/your_checkpoint.pth"
bash tools/dist_test.sh "$CONFIG" "$PTH" "$GPUS" --no-save-vis
```

## 3. Export to ONNX and compile a quantized BIN

Use an x86-64 Linux or WSL 2 machine with Docker. A CPU is sufficient for compilation. If you’re switching machines, clone the repository with its submodule as in step 1 and copy your checkpoint over. Set `PTH` to its path on the **build machine**. [WSL and Docker setup (Chinese)](https://github.com/Zh1fen/SDDF-RDKX5/blob/main/docs/build.md)

```bash
SIZE=s
PTH="work_dirs/sddf-${SIZE}/your_checkpoint.pth"
RDK=deployment/rdkx5
git submodule update --init "$RDK"
bash "$RDK/recipes/prepare.sh"
bash "$RDK/recipes/sddf/build.sh" "$SIZE" "$PTH"
```

`prepare.sh` sets up the official OpenExplorer X5 CPU v1.2.8 image. Then `build.sh` runs both stages in sequence.

1. **ONNX export.** The exporter loads the checkpoint, incorporates the text features for all 87 OVCOD-D classes, and combines the detection branches into one ONNX graph.
2. **Quantization and compilation.** The compiler uses 48 OVCOD-D training images to estimate activation ranges. The mixed-precision configuration uses INT16 for sensitive nodes. The compiler then produces a BIN for the RDK X5.

For SDDF-S, look in `deployment/rdkx5/build/sddf-s/`.

| File | What it contains |
| --- | --- |
| `sddf-s-sf-glu-bpu.onnx` | The ONNX graph passed to the compiler |
| `output/sddf-s-sf-glu-bpu.bin` | The model for inference and evaluation on the board |
| `build.log` | Export, calibration, and compilation logs |

All three profiles use the same ONNX graph. Before quantization, the exporter rewrites the SF-GLU peak selection with BPU-supported operations, so each BIN runs as one BPU subgraph. Check `graph.json` for the node counts and bit widths.

To build all three from your checkpoint, use this command in place of the default mixed-precision build.

```bash
bash "$RDK/recipes/sddf/build.sh" "$SIZE" "$PTH" --precision all
```

## 4. Try images and video on the board

In the same terminal on the build machine, set `BOARD` to your SSH username and the board’s IP address. The board uses the system Python and BPU runtime supplied with RDK OS.

```bash
BOARD=user@192.168.1.50
bash "$RDK/recipes/deploy_board.sh" "$BOARD" "$SIZE"
ssh -t -L 8765:127.0.0.1:8765 "$BOARD" 'cd ~/sddf-rdkx5 && python3 web/server.py'
```

Open the [web demo](http://127.0.0.1:8765/) on your computer. Select the model you deployed and try the owl or butterfly sample. Drop an MP4 or WebM into the preview and click **开始检测** (Start detection). The browser sends sampled frames to the board. The header shows the model, precision and inference FPS. Press `Ctrl+C` in the terminal to stop the demo before benchmarking.

## 5. Measure AP and throughput on the RDK X5

Check that `rsync` is installed on both machines. Run the following commands on the build machine to evaluate the exact BIN from step 3.

```bash
BIN="$PWD/$RDK/build/sddf-$SIZE/output/sddf-$SIZE-sf-glu-bpu.bin"
bash "$RDK/recipes/sddf/evaluate.sh" "$BOARD" "$SIZE" "$BIN"
```

To benchmark the other two BINs from the same build, run both commands in order.

```bash
for q in int8 int16; do
  BIN="$PWD/$RDK/build/sddf-$SIZE/$q/output/sddf-$SIZE-$q.bin"
  bash "$RDK/recipes/sddf/evaluate.sh" "$BOARD" "$SIZE" "$BIN" || break
done
```

The script prepares the test data on the first run. The board processes all 4,354 OVCOD-D test images, then the build machine collects the predictions and computes LVIS bounding-box AP across 87 classes.

The throughput test runs the same BIN on a single 640×640 NV12 image with 1 and 8 workers. Each setting runs twice, with 8 warm-up frames and 200 timed frames per round.

The terminal prints the results directory. For SDDF-S, open `deployment/rdkx5/results/evaluation/s/run-*/metrics.json` to see AP, FPS, and latency. Compare AP with step 2 on the same scale. For example, 0.4864 is 48.64 AP points.

With the released SDDF-S checkpoint, we measured **48.64 AP** in PyTorch and **46.21 AP** with the mixed-precision BIN. The RDK X5 reached **21.62 FPS with 1 worker** and **23.05 FPS with 8 workers**. Download the [full HTML report](https://github.com/Zh1fen/SDDF-RDKX5/blob/main/docs/evaluation.html) and open it in a browser to compare sizes and quantization profiles.
