# FR-UNet｜服务器批量生成 Kaggle 剩余伪标签

目标是复现新 part_01 的生成方法，对 `part_02` 至 `part_08` 目录内全部原图生成单通道 PNG 和原尺寸浮点概率图，完成统计及质量检查。约 7000 张，以各目录实际数量为准。保留旧标签和已完成的新 part_01。只在复现环节读取 part_01 的十张样本，批量入口不接受分片 1。不要按 E9 的 920 张清单或旧训练的 7701 对过滤。

## 1. 同步代码、准备环境与核对权重

在服务器已有的 GeoBridge-TS 仓库根目录执行。使用独立 Python 3.11 环境，先安装与服务器驱动匹配的 [CUDA 版 PyTorch](https://pytorch.org/get-started/locally/)。若已有可用的 cv2，可跳过 OpenCV 安装。

```bash
git pull --ff-only
git rev-parse HEAD
(cd weights/fr_unet && sha256sum -c SHA256.txt)
python -m pip install -r requirements.txt
python -c "import cv2" || python -m pip install opencv-python-headless
nvidia-smi
python -c "import cv2, torch, numpy, PIL; print(torch.__version__, torch.version.cuda, cv2.__version__, numpy.__version__, PIL.__version__); assert torch.cuda.is_available()"
```

若 Git 不能快进，保留服务器改动，查明分支差异。若校验失败，核对是否拉取了包含二进制文件的提交。**唯一推理权重**为 `weights/fr_unet/preview_finetuned.pth`，29,690,754 字节，SHA256 为 `a3169256d5412806e856f3911b98d6b75ba296523efabd91f7afc46a68df75c8`。代码在加载前再次核验。不得用官方基础文件改名代替。

[权重记录](../weights/fr_unet/README.md) 说明了训练来源。官方 CHASEDB1 模型经 DRIVE 8 张训练、1 张验证选模后才用于新 part_01。这里直接加载已保存参数，不需要微调。FR-UNet 只生成离线文件。

### 上游代码和原始权重

| 项目 | 获取位置 |
| --- | --- |
| 官方仓库 | [lseventeen/FR-UNet](https://github.com/lseventeen/FR-UNet) |
| 网络定义 | [models/fr_unet.py 直链](https://raw.githubusercontent.com/lseventeen/FR-UNet/master/models/fr_unet.py) |
| 模型依赖 | [models/utils.py 直链](https://raw.githubusercontent.com/lseventeen/FR-UNet/master/models/utils.py) |
| CHASEDB1 原始权重 | [官方页面](https://github.com/lseventeen/FR-UNet/blob/master/pretrained_weights/CHASEDB1/checkpoint-epoch40.pth) · [直接下载](https://raw.githubusercontent.com/lseventeen/FR-UNet/master/pretrained_weights/CHASEDB1/checkpoint-epoch40.pth) |
| 官方参考 | [data_process.py](https://github.com/lseventeen/FR-UNet/blob/master/data_process.py) · [config.yaml](https://github.com/lseventeen/FR-UNet/blob/master/config.yaml) |

项目内 `third_party/FR-UNet/models/` 和 `LICENSE` 已包含推理所需代码与许可，优先使用本次 Git 提交的版本。只有需要核查官方来源时才执行以下可选下载，存入独立临时目录，不覆盖项目代码和微调权重。

```bash
REF=$(mktemp -d)
git clone --depth 1 https://github.com/lseventeen/FR-UNet.git "$REF/upstream"
curl -fL --retry 3 https://raw.githubusercontent.com/lseventeen/FR-UNet/master/pretrained_weights/CHASEDB1/checkpoint-epoch40.pth -o "$REF/chase_checkpoint.pth"
(cd "$REF" && echo 'a451f687980e8f2b11b5922fdb05f62f6c72fb8344811a0a736409792d0eacf4  chase_checkpoint.pth' | sha256sum -c -)
```

## 2. 定位分片，先检查容量

`BASE` 指向同时包含 `part_01`、`part_02` 等目录的 `kaggle(good)` 根目录。以下命令从历史 E6 清单第一行推导该路径。若服务器另有挂载或运行目录，查阅实际 `data/prepared.json` 的 `paths.E6` 或定位原图后设置正确的 `BASE`。路径包含括号或空格，后续都使用双引号。

```bash
HIST=runs/fives_e6_e8_20261221_initial
BASE=$(python - "$HIST" <<'PY'
import json, sys
from pathlib import Path
meta = json.loads((Path(sys.argv[1])/'data/prepared.json').read_text(encoding='utf-8-sig'))
with open(meta['paths']['E6'], encoding='utf-8-sig') as f:
    photo = Path(json.loads(next(f))['image_path'])
assert photo.parent.name == 'part_01' and photo.is_file()
print(photo.parent.parent)
PY
)
test -n "$BASE" && test -d "$BASE/part_01" && ls -ld "$BASE"/part_0{1..8}
df -h "$BASE"
```

确认路径和读写权限后再继续。脚本只扫描每个分片顶层的 JPEG、JPG、PNG，按文件名排序。先检查其他扩展名和各片数量，若存在未支持的原图或重复主文件名，先核实再继续。以原图像素数估算 NPY 大小，额外预留 PNG、日志和临时空间。

```bash
python - "$BASE" <<'PY'
from pathlib import Path
from PIL import Image
import sys
pixels = 0
for i in range(1, 9):
    folder = Path(sys.argv[1])/f'part_{i:02}'
    files = [p for p in folder.iterdir() if p.is_file()]
    photos = [p for p in files if p.suffix.lower() in ('.jpg', '.jpeg', '.png')]
    print(folder.name, len(photos), '其他文件数', len(files)-len(photos))
    assert photos and len(photos) == len({p.stem.lower() for p in photos})
    if i > 1:
        for p in photos:
            with Image.open(p) as im:
                pixels += im.width * im.height
print('NPY GiB, float16 / float32', round(pixels*2/2**30, 2), round(pixels*4/2**30, 2))
PY
```

## 3. 实际推理过程

以 [kaggle_part01.py](../scripts/fr_unet/kaggle_part01.py) 的 `load_model`、`prep`、`predict`、`restore` 为准。代码从原批次脚本整理，沿用当时的图像处理方法。

1. 构建 `FR_UNet()`，通过 `torch.load(..., map_location='cpu', weights_only=True)['state_dict']` 严格加载微调参数，使用 CUDA、channels_last、eval 和 inference_mode。
2. Pillow 先记录原始宽高，调用 `draft('RGB', (800, 600))` 允许 JPEG 解码器降采样，再转灰度 L。draft 是解码提示，实际解码宽高随图片而变。
3. 取灰度图高度 45%～55% 区间、每隔 4 行的列中位数，阈值取 9 和该曲线第 80 百分位的 10% 中较大者。超过阈值的列多于一半时用左右端估算中心及视野宽，否则取图像中心和图宽的 82%。
4. 等比缩放系数取 `min(620 / 视野宽, 648 / 解码高度)`，缩小时用面积插值，放大用三次插值。围绕中心水平裁切，取保留区域的最小和最大灰度，做 `(x-min)/max(1,max-min)`。上下居中，外部零填充成 672×672。
5. 每张图应用原向和水平翻转各四种 90° 旋转。GPU 每批两个变换，CUDA FP16 自动混合精度，对输出取 Sigmoid、逆变换，八路概率转 float32 后求均值。
6. 去掉填充，将保留区域写回缩放后的原坐标，未覆盖部分为 0。双线性插值恢复原始宽高。保存此时的连续概率，二值图直接按恢复后的 float32 概率 ≥ 0.5 取 255，其余为 0。没有 DTI、连通域筛选或额外形态学处理。

默认 `--dtype float16` 只影响 NPY 保存精度，节省一半空间。在阈值附近存在舍入，读回 float16 再阈值化可能有少数像素不同。需要无损保留恢复后的 float32 值时，首次检查和后续运行均指定 `--dtype float32`。

## 4. 复现十张并核对，随后才可批量生成

```bash
AUDIT="$BASE/FR_UNet_audit"
DTYPE=float16
CUDA_VISIBLE_DEVICES=0 python -B -u scripts/fr_unet/batch.py check --base "$BASE" --dtype "$DTYPE"
cat "$AUDIT/check/agreement.csv"
```

固定随机种子 20261217，从排序后的 part_01 原图中抽 10 张。默认参考 `新分割_part_01/<原图主名>.png`，兼容 `新分割part_01`，另存时可给 `check` 加 `--reference "/实际参考目录"`。脚本不会改写参考文件。

- 核对 `check/check.json` 的参考目录、权重哈希和推理配置。查 `agreement.csv` 每张图的重合 Dice、两次前景像素数和变化像素数。尺寸或参考像素非法会报错。双方都空时 Dice 未定义，须单独检查。
- 查看 `check/<主名>.png` 原尺寸差异图。白色为两次重合，红色为仅原有，蓝色为仅本次，黑色为共同背景。对照原图和已有标签放大检查视盘附近和周边细血管，确认前景方向、坐标、血管宽度及裁切位置一致。
- 同输入同权重预期 Dice 接近 1。明显偏差、整体偏移、反色、成片红蓝或断裂时停止，核对参考批次、权重、JPEG 解码、缩放、填充、阈值、后处理和运行环境，修复后重新执行检查。这是两次推理的一致性，不能据此报告 Kaggle 医学分割 Dice 为 0.8。
- `run` 会检查是否已有相同配置的复现记录。程序不会替接手者判断偏差是否可接受。确认这次检查成功且图像一致后，再单独执行下一节。

## 5. 后台运行、查看进度和恢复

```bash
LOG="$AUDIT/run_$(date +%Y%m%d_%H%M%S).log"
CUDA_VISIBLE_DEVICES=0 nohup python -B -u scripts/fr_unet/batch.py run \
  --base "$BASE" --dtype "$DTYPE" >"$LOG" 2>&1 </dev/null &
echo "PID=$!  LOG=$LOG"
```

项目也提供后台启动和状态脚本。它们默认使用项目旁边的 `kaggle(good)`，也可以通过 `FR_UNET_BASE` 指定根目录。脚本会把 PID、日志和进度写入 `FR_UNet_audit`，适合断开 SSH 后继续运行。

```bash
FR_UNET_BASE="$BASE" CUDA_VISIBLE_DEVICES=0 bash scripts/start_fr_unet_batch.sh --dtype "$DTYPE"
FR_UNET_BASE="$BASE" bash scripts/status_fr_unet_batch.sh
watch -n 30 "FR_UNET_BASE='$BASE' bash scripts/status_fr_unet_batch.sh"
```

默认依次处理分片 2～8。同一数据根目录只允许一个进程写入。`--parts 2 3` 可限定分片，适合定向重试。若重新登录，先恢复 `BASE`、`AUDIT`、`DTYPE` 变量，并从审计目录选择对应日志。

```bash
cat "$AUDIT/progress.json"
tail -n 40 "$LOG"
watch -n 30 "cat '$AUDIT/progress.json'"
```

`progress.json` 每图更新，记录分片、当前序号、总进度、失败数、每图秒数、剩余秒数和预计北京时间。续跑前期跳过很多文件时，预计耗时可能偏短。每片第一张、每 50 张和末张刷新日志及 `images.csv`。进程中断时重新执行同一条后台命令即可。

- 已登记结果核对输入及两个输出 SHA256、推理配置后跳过。已有完整记录的 `.partial` 可在恢复时完成改名。无记录的同名成品、校验不符或文件不全会保留并报错。
- 失败原因在日志和 `part_0N/images.csv` 的 `error` 列。先处理损坏原图、权限、磁盘空间或显存问题。若确认单张输出损坏，停止进程，将该图的 PNG、NPY、对应审计 JSON 和残余临时文件一起备份到独立隔离目录，再重跑对应分片。保留原图、旧标签和已完成的 part_01。
- 修改权重、推理脚本或精度会改变运行配置。不要将不同配置混到同一批。失败图会使进程在本轮统计写完后以非零状态退出。修复后可重新运行全部分片，已有有效结果只做校验。

## 6. 输出与验收

每个输出均相对 `BASE`，`part_02` 至 `part_08` 各一套。

| 路径示例 | 内容 |
| --- | --- |
| `新分割_part_02/<主名>.png` | 与原图同宽高、同坐标的灰度 0/255 掩膜 |
| `FR_UNet_probabilities/part_02/<主名>.npy` | 高 × 宽、0～1 的浮点概率，阈值化之前的结果 |
| `FR_UNet_audit/part_02/<主名>.json` | 输入和输出哈希、前景比例、权重与推理配置 |
| `FR_UNet_audit/part_02/images.csv` | 逐图路径、前景比例、异常、跳过标记和错误原因 |
| `FR_UNet_audit/part_02.csv` | 分片统计、权重路径与哈希、耗时 |
| `FR_UNet_audit/last_run.json` | 最近一次运行的分片、合计、配置与本轮总耗时 |

验收时读取 `last_run.json`，确认覆盖 2～8 全部分片。若最后一次只重试个别分片，以各片 CSV 为准，或再次按全部分片命令校验。保留原运行日志，续跑统计的耗时仅代表本次进程。

```bash
python -m json.tool "$AUDIT/last_run.json"
python - "$AUDIT" <<'PY'
import csv, sys
from pathlib import Path
root = Path(sys.argv[1])
for n in range(2, 9):
    part = f'part_{n:02}'
    with (root/(part+'.csv')).open(encoding='utf-8-sig') as f:
        print(next(csv.DictReader(f)))
    with (root/part/'images.csv').open(encoding='utf-8-sig') as f:
        for row in csv.DictReader(f):
            if row['error'] or row['empty']=='True' or row['unusual']=='True':
                print(row['image'], row['ratio'], row['error'])
PY
```

最后向用户报告每片和总体的原图数、成功数、失败数、缺失掩膜数、缺失概率图数、空掩膜数、异常面积数、尺寸不匹配数、权重信息与耗时。`success` 包含已核验跳过的 `skipped`，不要重复相加。`failed`、`missing`、`missing_probability`、`mismatch` 应为 0，成功数应与实际原图数相同。`empty` 为前景为零，`unusual` 为前景占整张图比例低于 0.3% 或高于 18%，二者可重叠。这些阈值仅用于人工复核。逐一检查异常并抽查各片正常图的血管走向、粗细和边缘，保留异常清单和处理说明，完成交接。
