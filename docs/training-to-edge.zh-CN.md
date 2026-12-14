# SDDF 端侧部署实战｜从模型训练到 RDK X5 推理

[English](training-to-edge.md) · **简体中文** &nbsp; · &nbsp; [SDDF](../README.md) / [RDK X5](../deployment/rdkx5)

**GPU 训练** → `.pth` &nbsp; → &nbsp; **开发机编译** → `.onnx` → `.bin` &nbsp; → &nbsp; **RDK X5 推理** → AP 与 FPS

跟着这篇指南，你会用同一份 SDDF-S 权重测两次 AP。第一次在 GPU 上测训练好的模型，第二次在 RDK X5 上测经过 ONNX 导出和量化编译的 BIN，最后再看看板子每秒能跑多少帧。

要跑 M 或 L，把命令里的 `SIZE=s` 改成 `m` 或 `l`。已经有 SDDF 权重的话，可以直接从[第 3 步](#3-把权重导出成-onnx再量化成-bin)开始。

## 1. 准备代码和数据

在训练机上打开终端，下载 SDDF 和它的部署子模块。

```bash
git clone --recurse-submodules https://github.com/Zh1fen/SDDF.git
cd SDDF
```

已经有 SDDF 仓库的话，在仓库根目录运行 `git submodule update --init deployment/rdkx5` 即可。后面的命令都从 **SDDF 根目录**运行。

在带 NVIDIA GPU 的 Linux 机器上安装训练环境。下面用仓库的 CUDA 12.1 配置。

```bash
conda create -n sddf python=3.8 -y
conda activate sddf
pip install torch==2.1.2 torchvision==0.16.2 --index-url https://download.pytorch.org/whl/cu121
pip install mmcv==2.1.0 -f https://download.openmmlab.com/mmcv/dist/cu121/torch2.1/index.html
pip install -r requirements.txt
```

从 ModelScope 下载 OVCOD-D，把图片、标注和类别描述放到下面的位置。训练配置还会加载 `openai/clip-vit-base-patch32` 文本编码器。[OVCOD-D 下载页](https://www.modelscope.cn/datasets/yifengzhan/OVCOD-D)

```text
data/OVCOD-D/
├── images/train/
├── images/test/
├── annotations/train.json
├── annotations/test.json
└── texts/generated_class_texts_id.json
```

## 2. 训练并记下 PyTorch AP

先把 `GPUS` 设成实际使用的卡数。训练从对应尺寸的 DOSOD 权重开始，输出写进 `work_dirs/`。

```bash
SIZE=s
GPUS=8
CONFIG="configs/sddf/sddf_yolov8_${SIZE}_ovcod_d.py"
RUN="work_dirs/sddf-${SIZE}"
mkdir -p weights
wget -nc -P weights "https://huggingface.co/D-Robotics/DOSOD/resolve/main/dosod_mlp3x_${SIZE}.pth"
bash tools/dist_train.sh "$CONFIG" "$GPUS" --work-dir "$RUN"
```

训练结束后，列出按验证集 AP 保存的权重，选出要部署的那份。

```bash
find "$RUN" -type f -name 'best*.pth'
```

把下一行的示例路径换成刚才找到的文件。用它跑一次测试，记下日志里的 `lvis/bbox_AP`。后面量化也用这份权重，这样才能对上量化前后的 AP。

```bash
PTH="work_dirs/sddf-${SIZE}/your_checkpoint.pth"
bash tools/dist_test.sh "$CONFIG" "$PTH" "$GPUS" --no-save-vis
```

## 3. 把权重导出成 ONNX，再量化成 BIN

这一步用装了 Docker 的 x86-64 Linux 或 WSL 2 电脑，CPU 就够了。在编译机的 **SDDF 根目录** 打开终端。如果还没拉取代码，先执行第 1 步的克隆命令，再把选好的 `.pth` 复制过来。下面的 `PTH` 填它在**编译机**上的实际路径。[WSL 和 Docker 安装步骤](https://github.com/Zh1fen/SDDF-RDKX5/blob/main/docs/build.md)

```bash
SIZE=s
PTH="work_dirs/sddf-${SIZE}/your_checkpoint.pth"
RDK=deployment/rdkx5
git submodule update --init "$RDK"
bash "$RDK/recipes/prepare.sh"
bash "$RDK/recipes/sddf/build.sh" "$SIZE" "$PTH"
```

`prepare.sh` 准备官方 OpenExplorer X5 CPU v1.2.8 镜像。接下来的 `build.sh` 一次做完两件事：

1. **导出 ONNX。** 脚本读取权重，把 OVCOD-D 的 87 类文本信息算进模型，合并检测用的计算图，得到可以交给编译器的 ONNX。
2. **量化并编译。** 编译器先用 48 张 OVCOD-D 训练图观察中间数值的范围，再按混合精度配置编译。对误差敏感的节点使用 INT16，最后生成 RDK X5 可以加载的 BIN。

以 S 为例，打开 `deployment/rdkx5/build/sddf-s/` 就能找到这些文件：

| 文件 | 什么时候用 |
| --- | --- |
| `sddf-s-sf-glu-bpu.onnx` | 查看送进量化编译器的模型 |
| `output/sddf-s-sf-glu-bpu.bin` | 上板推理和评测 |
| `build.log` | 查看导出、校准和编译记录 |

导出时，脚本用 BPU 支持的运算重写 SF-GLU 峰值选择。三档精度共用这份 ONNX，编出来的每个 BIN 都只有一个 BPU 子图。打开 `graph.json` 可以查看节点数和实际位宽。

默认编译混合精度。要用自己的权重同时编出三档，把上面的编译命令换成这一条。

```bash
bash "$RDK/recipes/sddf/build.sh" "$SIZE" "$PTH" --precision all
```

## 4. 上板试跑图片和视频

在编译机的同一个终端里，把 `BOARD` 改成平时登录 RDK 的用户名和 IP。板子使用 RDK OS 自带的 Python 和 BPU 运行时。

```bash
BOARD=user@192.168.1.50
bash "$RDK/recipes/deploy_board.sh" "$BOARD" "$SIZE"
ssh -t -L 8765:127.0.0.1:8765 "$BOARD" 'cd ~/sddf-rdkx5 && python3 web/server.py'
```

在电脑浏览器打开 [检测网页](http://127.0.0.1:8765/)，选刚部署的尺寸，点猫头鹰或蝴蝶样图。再拖入一段 MP4 或 WebM，点“开始检测”。浏览器会把采样帧发给板子，画面上方显示模型、量化精度和推理 FPS。看完后在终端按 `Ctrl+C`，接着测速。

## 5. 测量化后的 AP 和板端 FPS

确认编译机和板子都装了 `rsync`。继续在编译机运行下面两行，最后一个参数指向第 3 步刚编译的 BIN。

```bash
BIN="$PWD/$RDK/build/sddf-$SIZE/output/sddf-$SIZE-sf-glu-bpu.bin"
bash "$RDK/recipes/sddf/evaluate.sh" "$BOARD" "$SIZE" "$BIN"
```

如果编了三档，接着测 INT8 和 INT16 优先版。

```bash
for q in int8 int16; do
  BIN="$PWD/$RDK/build/sddf-$SIZE/$q/output/sddf-$SIZE-$q.bin"
  bash "$RDK/recipes/sddf/evaluate.sh" "$BOARD" "$SIZE" "$BIN" || break
done
```

脚本第一次会准备测试数据。板子跑完 OVCOD-D 的 4,354 张测试图，电脑回收预测并计算 87 类的 LVIS bbox AP。测速用同一张 640×640 NV12 图，分别测 1 和 8 个 worker，每种设置跑两轮，每轮预热 8 帧、计时 200 帧。这里的 FPS 是同一个 BIN 的推理吞吐量。

结束时终端会打印本次结果目录。以 S 为例，打开 `deployment/rdkx5/results/evaluation/s/run-*/metrics.json` 看 AP、FPS 和延迟。和第 2 步比较时，把两边的 AP 换成同一单位，例如 0.4864 对应 48.64 点。

用发布的 SDDF-S 权重复测时，项目记录的 PyTorch AP 是 **48.64**，混合精度 BIN AP 是 **46.21**，板端吞吐量是 **21.62 FPS（1 worker）** 和 **23.05 FPS（8 workers）**。M、L 和其他量化档的结果在[完整评测报告](https://github.com/Zh1fen/SDDF-RDKX5/blob/main/docs/evaluation.html)里，下载 HTML 后用浏览器打开即可。
