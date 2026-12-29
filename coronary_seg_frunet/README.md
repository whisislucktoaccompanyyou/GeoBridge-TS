# 2D 冠状动脉 X 线造影血管分割方案（FR-UNet · DCA1 零样本迁移版）

> **模块隔离说明**：本目录（`coronary_seg_frunet/`）为完全独立的自包含工具包，不修改也不依赖上级项目 `GeoBridge-TS` 中的任何代码或配置，可直接同步到服务器供大模型/脚本调用，用于批量分割 2D 冠脉 X 线造影图像。

---

## 1. 方案概述与实测效果

本方案采用开源全分辨率血管分割网络 **FR-UNet**（IEEE JBHI 2022，[`lseventeen/FR-UNet`](https://github.com/lseventeen/FR-UNet)）搭配仅在 **DCA1**（134 张冠脉 X 线造影）上训练的公开预训练权重，结合**多尺度 8 折 D4 测试时增强（TTA）+ 官方双阈值迭代（DTI）+ 纯骨架拓扑去导管后处理**，在跨数据集零样本盲测（CHUAC 前 5 张原图 `189×189` → `512×512`，对比 `CHUAC/Photoshop` 医生人工标注）中取得如下实测指标：

| 图像 | Dice | IoU (Jaccard) | Precision | Recall | Specificity | Accuracy |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `1.png` | 0.7947 | 0.6594 | 0.8022 | 0.7874 | 0.9930 | 0.9859 |
| `2.png` | 0.7927 | 0.6567 | 0.8421 | 0.7488 | 0.9959 | 0.9890 |
| `3.png` | 0.7247 | 0.5683 | 0.8054 | 0.6587 | 0.9963 | 0.9886 |
| `4.png` | 0.7864 | 0.6480 | 0.7953 | 0.7776 | 0.9865 | 0.9734 |
| `5.png` | 0.7843 | 0.6451 | 0.7817 | 0.7869 | 0.9928 | 0.9862 |
| **Mean (1–5)** | **0.7766** | **0.6355** | **0.8053** | **0.7519** | **0.9929** | **0.9846** |

---

## 2. 目录文件清单

```text
coronary_seg_frunet/
├── README.md              # 本文档（方法原理、权重下载、服务器使用说明）
├── fr_unet_model.py       # 纯 PyTorch 版 FR-UNet 网络定义（已移除 timm 依赖）
├── segment_coronary.py    # 一键推理/批量分割 CLI 脚本（含自动下载权重、GPU/CPU 推理、去导管后处理）
├── evaluate_masks.py      # 二值掩膜指标评测脚本（Dice/IoU/Precision/Recall/Specificity/Accuracy）
├── requirements.txt       # 最小依赖清单
├── .gitignore             # 忽略大体积权重与临时输出，避免污染上级仓库
└── weights/               # （服务器上下载权重后放置于此，当前仓库不含权重文件）
    └── checkpoint-epoch40.pth
```

---

## 3. 预训练权重下载说明（重要：未随仓库打包）

由于预训练权重 `checkpoint-epoch40.pth` 体积为 **88.86 MB（88,858,027 bytes）**，为避免增大代码仓库体积，**本目录未放入该 `.pth` 文件**，请在服务器上按以下任一方式下载：

- **权重来源**：[`lseventeen/FR-UNet`](https://github.com/lseventeen/FR-UNet) 官方发布的 `pretrained_weights/DCA1/checkpoint-epoch40.pth`
- **训练数据**：仅 **DCA1**（134 张冠脉造影逐像素标注，**不含 CHUAC 或其他测试集数据**；⚠️ **切勿误下该仓库中的 `pretrained_weights/CHUAC/` 权重**，以免在 CHUAC 评测时造成数据泄露！）
- **下载直链**：
  `https://github.com/lseventeen/FR-UNet/raw/master/pretrained_weights/DCA1/checkpoint-epoch40.pth`
- **目标存放路径**：`coronary_seg_frunet/weights/checkpoint-epoch40.pth`
- **SHA-256 校验值**：
  `D908DFFEEC457568488C61DE6DFFE5801A6F00A02C7533048264978EC6312734`

### 服务器下载命令（三选一）

**方式 A（推荐，脚本内置下载并自动校验 SHA-256）**：
```bash
cd coronary_seg_frunet
python segment_coronary.py --download_weights
```

**方式 B（Linux 服务器使用 `wget`）**：
```bash
mkdir -p coronary_seg_frunet/weights
wget -O coronary_seg_frunet/weights/checkpoint-epoch40.pth \
  "https://github.com/lseventeen/FR-UNet/raw/master/pretrained_weights/DCA1/checkpoint-epoch40.pth"
sha256sum coronary_seg_frunet/weights/checkpoint-epoch40.pth
```

**方式 C（`curl`）**：
```bash
mkdir -p coronary_seg_frunet/weights
curl -L -o coronary_seg_frunet/weights/checkpoint-epoch40.pth \
  "https://github.com/lseventeen/FR-UNet/raw/master/pretrained_weights/DCA1/checkpoint-epoch40.pth"
```

---

## 4. 环境安装与快速运行

### 4.1 安装依赖
如果服务器已有 PyTorch（CUDA 或 CPU），通常只需补齐基础图像处理库：
```bash
pip install -r coronary_seg_frunet/requirements.txt
```
> 注：脚本已内置 `bunch.Bunch` 反序列化兼容垫片，且 `fr_unet_model.py` 已去除 `timm` 依赖，无需额外安装 `bunch`、`timm`、`ttach` 或 `ruamel.yaml`。

### 4.2 常用分割命令

1. **批量分割整个文件夹（自动优先使用 GPU CUDA）**：
```bash
python coronary_seg_frunet/segment_coronary.py \
  --input /path/to/angiogram_images \
  --output /path/to/output_masks \
  --out_size 512 \
  --save_overlay
```
   - 输出二值掩膜：`/path/to/output_masks/pred_<原文件名>.png`（单通道灰度 PNG，前景血管 `255`，背景 `0`）。
   - 若指定 `--save_overlay`，同步在 `/path/to/output_masks/overlays/` 生成原图叠加图（红色=保留的冠脉血管，蓝色=自动剔除的造影导管及非血管伪影），便于快速人工或视觉模型质检。

2. **单张图片分割**：
```bash
python coronary_seg_frunet/segment_coronary.py \
  --input /path/to/1.png \
  --output /path/to/output_masks
```

3. **保持原图分辨率输出**（不强制缩放为 512×512）：
```bash
python coronary_seg_frunet/segment_coronary.py \
  --input /path/to/images \
  --output /path/to/output_masks \
  --out_size 0
```

4. **高速模式（关闭 8 折 D4 TTA，速度提升约 8 倍，GPU 上单图 < 0.1 秒）**：
```bash
python coronary_seg_frunet/segment_coronary.py \
  --input /path/to/images \
  --output /path/to/output_masks \
  --no_tta
```

5. **若新数据集不含顶部造影导管、或无圆形黑角、或包含多条互不相连的血管树**：
   可按需关闭对应后处理开关：
   - `--no_prune_catheter`：关闭顶部造影导管自动切除
   - `--no_fov_mask`：关闭圆形视野黑角屏蔽
   - `--no_single_tree`：关闭“仅保留主连通冠脉树”过滤（适用于多分支断开场景）

6. **可选：批量评测预测掩膜（若有真值掩膜）**：
```bash
python coronary_seg_frunet/evaluate_masks.py \
  --pred_dir /path/to/output_masks \
  --gt_dir /path/to/gt_masks \
  --pred_pattern "pred_{id}.png" \
  --gt_pattern "angio{id}ok.png" \
  --ids 1 2 3 4 5 \
  --save_csv /path/to/output_masks/metrics_report.csv
```

---

## 5. 核心算法流程细节（供服务器大模型理解与调优参考）

1. **多尺度输入预处理（严格对齐 FR-UNet 官方训练口径）**
   - 原始灰度图经双三次插值（Bicubic）缩放到 3 个尺度：`300×300`（DCA1 原生像素尺度）、`384×384`、`512×512`。
   - 每个尺度执行单图线性归一化 `(x - min) / (max - min + 1e-6)` 至 `[0, 1]`，并零填充至 16 的整数倍。
   - 之所以不做全局 CLAHE 送入网络，是因为官方 DCA1 权重是在原始线性归一化灰度分布上训练的，直接保持官方归一化分布可获得最锐利的管径边界与最低背景误报。

2. **8 折 D4 二面体测试时增强（TTA）与多尺度概率融合**
   - 每个尺度做 4 方向旋转（0°/90°/180°/270°）× 水平翻转共 8 次前向推理，反变换后取平均概率图（与官方 `tester.py` 的 `d4_transform` 一致；GPU 上 8 视图自动打包为单个 batch 并行前向）。
   - 将三个尺度的概率图双三次插值回目标分辨率后加权融合：`P = 0.20 * P_300 + 0.40 * P_384 + 0.40 * P_512`。
   - 乘以圆形视野掩膜 `FOV`（灰度 `> 10` 最大连通域 + 形态学闭运算填充圆点孔洞 + 12 px 腐蚀 + 8 px 外框裁边），彻底屏蔽四周黑角与准直器暗边。

3. **官方双阈值迭代（DTI）**
   - 高阈值种子 `P >= 0.45`，低阈值连通区 `P >= 0.30`，保留所有与高阈值种子 8 邻域连通的低阈值像素，在不增加背景噪点的前提下显著恢复细小末梢分支的连续性。
   - **调参提示**：若新数据整体更淡/漏检偏多，可将 `--h_thresh 0.40 --l_thresh 0.25`；若误检偏多，可调回官方默认值 `--h_thresh 0.50 --l_thresh 0.40`。

4. **主冠脉树提取与纯骨架拓扑去导管**
   - **主树过滤**：保留最大连通域（主冠脉树）及视野内部距主树 `≤ 10 px`（按 `out_size/512` 自适应缩放）的微断续末梢，一次性去除孤立金属电极圆点、左侧肋骨边缘线、图像底部导丝及孤立反流造影团。
   - **顶部造影导管切除**：对主树提取 1 像素骨架，临时修剪 `< 24 px` 短毛刺以定位真实解剖分叉点（冠脉开口）；检索在 FOV 顶部边缘带内拥有自由端点（度=1）且长度 `≥ 45 px` 的无分支骨架链（即从顶部伸入的造影导管），在冠脉开口分叉点前留出 4 px 保护圈后，按像素到保留骨架/导管骨架的欧氏距离（Voronoi 划分）平滑切除导管像素。

---

## 6. 给服务器大模型的直接执行清单

如果你是部署在服务器上的 AI 助手，按以下 3 步即可直接对目标造影图完成高质量血管分割：

1. 检查 `coronary_seg_frunet/weights/checkpoint-epoch40.pth` 是否存在；若不存在，执行 `python coronary_seg_frunet/segment_coronary.py --download_weights`。
2. 调用 `python coronary_seg_frunet/segment_coronary.py --input <输入图或目录> --output <输出目录> --device auto --save_overlay`。
3. 抽查 `<输出目录>/overlays/` 中的叠加图：
   - 若造影导管从图像**左侧/底部**而非顶部进入，或无导管，可加 `--no_prune_catheter` 并视情况单独处理；
   - 若图像包含多条分离血管树（如左右冠同帧不连通），可加 `--no_single_tree`；
   - 若需输出概率软图用于伪标签蒸馏/置信度加权（例如 `GeoBridge-TS` 伪标签训练），加上 `--save_prob` 即可在 `<输出目录>/probs/` 获取 0–255 概率灰度图。
