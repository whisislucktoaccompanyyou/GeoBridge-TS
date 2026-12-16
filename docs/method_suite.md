# DRIVE 与 STARE 双向 RGB 血管分割

## 第一次运行

在项目根目录使用 Python 3.11 及以上版本和符合服务器 CUDA 环境的 PyTorch。依赖沿用 `requirements.txt`。Bash 入口用 `python3` 启动，可通过 `GEOBRIDGE_PYTHON` 指定解释器。

```bash
python -m pip install -r requirements.txt
bash scripts/start_method_suite.sh --smoke
cp -n config/method_suite.example.toml config/method_suite.local.toml
```

编辑本机的 `[paths]`，填写 `drive_root`、`stare_images`、`stare_masks`、`kaggle_root` 和 `output_dir`。默认优先读取本地配置，其次使用示例配置，也可用 `--config` 指定完整 TOML。配置文件内相对路径从该文件所在目录解析，命令行路径从当前工作目录解析。

```bash
# 正式数据检查，仅读取所选方法所需的数据，不执行梯度更新
bash scripts/start_method_suite.sh --methods all --directions both --check-only

# 首轮筛选，一张可见 GPU 上顺序执行 13 个配置 × 2 个方向
python scripts/run_method_suite.py \
    --methods all --directions both --seed 2026 --mode sequential

# 只启动一个方法、一个方向，指定 GPU 和输出位置
bash scripts/start_method_suite.sh --methods patch_rsf \
    --directions drive_to_stare --seed 2026 --gpus 0 --output-dir runs/patch

# 相同配置恢复，已完成且指纹相符的任务跳过
bash scripts/start_method_suite.sh --methods patch_rsf \
    --directions drive_to_stare --seed 2026 --gpus 0 --output-dir runs/patch --resume

# 可选的两卡分配和多种子复验
bash scripts/start_method_suite.sh --methods manual_baseline wnet_no_gamma wnet_gamma \
    --directions both --seeds 2027 2028 --mode multi_gpu --gpus 0,1 \
    --wnet-weights "$WNET_WEIGHTS" --output-dir runs/repeats
```

GPU 编号指当前可见设备。只有明确指定多张不同 GPU 且使用并行模式时，才会按任务轮转分组，每卡一个串行进程。单卡可用 `--device cuda:0`，CPU 可用 `--device cpu`，默认自动选择。一个输出根目录同时只允许一个启动器写入。用同一条命令增加 `--resume` 续跑，修改方法配置、数据或权重后另选输出目录。

`--smoke` 会在输出目录下的 `smoke/` 创建独立的 20+20+4 张模拟图，缩至 32 像素、2 层、2 个基础通道，人工训练只更新两步，预训练遍历 4 张模拟 Kaggle 图。默认使用 CPU。模拟指标只检查文件与流程。若本地配置已指定大模型权重，请用 `--config config/method_suite.example.toml --smoke` 单独检查小模型。可将 `--check-only` 与 `--smoke` 组合。

## 七个方法和对照

`--methods` 后可用空格列出任意多个 ID。每个任务独立建模、采样、优化和测试。统一人工基线 `manual_baseline` 为整图 RGB U-Net。下列 7 种方法和 5 个对照加上基线共 13 个配置。

| 方法 ID | 训练与推理 | 对照 ID |
| --- | --- | --- |
| `patch_rsf` | 原分辨率 256² 裁块，半数尝试以源域血管像素为中心。旋转与尺度傅里叶卷积 U-Net，原图滑窗默认重叠 50%，边缘补齐，概率等权平均 | `patch_unet` 完全相同裁块与推理 |
| `wnet_gamma` | RGB 三通道分别采样 Gamma。一级 U-Net 的概率与 RGB 拼成 4 通道送入二级。总损失为二级损失加 0.5 倍一级损失，取二级输出 | `wnet_no_gamma` 使用同一权重设置 |
| `pseudo_pretrain` | 审核后的 Kaggle X/P 全网络预训练，保留末步学生，重建优化器后仅以人工训练集微调 | `manual_baseline` |
| `ssl_pretrain` | 仅用 Kaggle X 进行加性高斯噪声去噪重建，Smooth L1 损失。训练结束严格移植编码器，分割解码器保持初始权重 | `manual_baseline` |
| `dual_head` | 共享 U-Net 特征，两个独立输出头。人工和 X/P 每步各一张，测试只执行人工头 | `dual_head_single` 保持两条数据流及权重，改为共用一个头 |
| `style_kaggle` | 从 X 建立 RGB 均值与标准差库，固定种子在线抽取，源图 FOV 内按强度混合统计匹配结果。几何和人工标注保持不变 | `style_off` |
| `structure_aux` | 人工主头监督分割，独立辅助头学习可信 P 的骨架和归一化内部距离。忽略视野外和小连通域，背景与边缘降权，可叠乘清单提供的置信图 | `structure_off` |

`patch_rsf` 根据 [RSF-Conv 的旋转与尺度傅里叶卷积思想](https://doi.org/10.1109/TNNLS.2025.3560082) 做离散适配。实数二维傅里叶基生成共享核，在正方形的八种旋转/反射和膨胀率 1、2 上计算响应，各尺度取方向最大值后对尺度求均值。测试验证 D4 等变性和两倍最近邻放大后对应尺度响应的等变关系。有限离散尺度及池化不保证整网对任意连续缩放等变，实验结果应注明该实现。

## 真实数据和审计

沿用仓库已有文件命名，可覆盖以下命令行路径。

| 参数 | 目录或清单 |
| --- | --- |
| `--drive-root` | 目录内含 `training/images/*_training.tif`、`training/1st_manual/*_manual1.gif`、`training/mask/*_training_mask.gif`。使用有公开标注的 20 张训练图 |
| `--stare-images`、`--stare-masks` | `<id>.ppm` 和 `<id>.ah.ppm`，按 AH 人工标注的 ID 对齐 20 张 |
| `--kaggle-root` | 直接读取 `part_01/*.jpeg` 至 `part_08/*.jpeg`，以及同级 `part_01_分割/<id>_vessel_mask.png` 等。兼容目录后缀 `_分割_`。可用 `--kaggle-parts part_01 part_02` 指定实际分片 |
| `--kaggle-input-manifest` | 可选，项目 `input.jsonl` 中的无人工标注训练原图。自监督和风格仅依赖 X，单独启动时不会读取 P |
| `--kaggle-pseudo-manifest` | 可选，项目 `accepted.jsonl` 中带原图和伪标签哈希、来源与坐标的 X/P。两种清单内的相对数据路径均以 `kaggle_root` 为基准，未设置时用当前目录 |

全部方法一起运行时要提供两种清单，或让对应的空清单项回退到原始分片。X/P 使用已保存的大模型伪标签，按 ID、原图路径和可用的受试者与哈希信息核对。直接从文件夹导入时来源记为 `local_import`，需由数据提供者核实离线 P 的模型来源。新入口不调用伪标签 API、G0、SB 或 GPG，不读合成缓存 Y。

每次启动先按 EXIF 统一原图方向，核查标签大小、单通道或灰度等值人工 RGB、二值像素和 FOV。目标血管标注只在最终评估时解码，已完成任务恢复时复核测试标签哈希。Kaggle 去重以全部 40 张原图为参考，使用文件 SHA256 和 64 位 DCT 感知哈希，默认汉明距离不超过 4 的候选排除。对 P 复查前景比例、视野外比例及连通域。近重复筛查可能遗漏强裁剪、旋转、重绘等变体，尺寸和 EXIF 也不能证明同尺寸掩膜的解剖对齐。请核对 `data/kaggle/audit.jsonl` 和 `report.json` 中的排除原因和实际可用数。8k 是数据来源的目标规模，质检后不会补造样本。

## 训练约定和权重

- 每个方向独立按 `data.split_seed=2026` 划分 16 张源域训练、4 张源域验证、20 张目标域最终测试。多训练种子保持同一源域划分。DRIVE 使用官方 FOV，STARE 和 Kaggle 从各自 RGB 估计 FOV，所有方法保持一致。整图默认 512² 等比填充，预测恢复到原图坐标。全程阈值 0.5。
- 主损失为 FOV 内 BCE 加 Soft Dice。预训练默认无放回遍历一轮有效池，固定取末步。人工训练默认 50 轮、每轮 160 步，每条活跃分支每步 1 张。只按源域验证学生的逐图平均 Dice 选最佳检查点，平分保留较早者。训练预算和辅助权重见 TOML。
- EMA 默认统一开启，可用 `--no-ema` 关闭。方法 3 在人工微调完成后从最终学生复制教师，此时更新数为 0。其余配置在人工监督开始前复制学生，自监督方法先移植编码器，随后每个训练步跟踪学生。教师不参与指标、选模或额外损失。
- `--wnet-weights` 可传入可信的外部 W-Net 纯状态字典或 `model`、`state_dict` 包装的状态字典，严格匹配两级结构。空配置会警告并记录随机初始化，指定路径失败会写 `weights_check.json` 并中止。禁止使用包含目标域监督的权重，本套件生成的人工监督检查点会被拒绝。第三方裸权重的训练数据来源需另行核实。
- `--e1-weights` 默认留空，方法 3 从 X/P 开始预训练。可复用本套件的 `pseudo_pretrained.pt`，要求 `metadata` 匹配 RGB U-Net 架构、深度、宽度、3 通道、画布尺寸、模拟标志及经审计的 X/P 池摘要。旧灰度 E1 不兼容。实际加载使用严格状态字典，优化器重新创建。
- 断点保存学生、EMA、优化器、各数据池采样器、阶段、步数、累计损失、曲线和随机状态。仅使用自己可信运行目录中的恢复文件。

## 结果文件

成功运行后，输出根目录会自动生成 `method_suite_results.xlsx`，包含已完成任务的双向指标、方法索引和逐图记录。表中 Kaggle 数量表示质检后可用的原图或配对池大小，实际独立训练图数不可从步数推断。Excel 差值以百分点表示，CSV 差值使用 0–1 量纲。可在训练退出后单独执行 `python scripts/export_method_suite.py --run-dir "$OUT"`，从已完成的测试记录重新生成 CSV 和 Excel，无需加载模型。对模拟运行，传入实际含有 `dataset_summary.csv` 的 `smoke/` 目录。

输出根目录的 `dataset_summary.csv` 按方法、方向、种子各一行。十项指标为 Dice、IoU、clDice、Precision、Recall、Specificity、Accuracy、ROC-AUC、PR-AUC、MCC。PR-AUC 使用按同分概率合并的梯形积分。按原图 FOV 内逐图计算后等权平均，未定义值留空并列出有效图数。`dice_over_070` 严格比较 Dice > 0.70。`delta_manual`、`delta_matched_manual`、`delta_control` 分别为当前 Dice 减统一人工基线、匹配人工基线、指定消融的 Dice，按 0–1 量纲记录。匹配要求方向、种子、数据与训练设置一致，缺项留空。双头的单头对照也使用 X/P，纯人工参照为 `manual_baseline`。

每个任务位于 `<输出目录>/<方法>/<方向>/seed_<种子>/`。

- `config.json`、`environment.json`、`weights.json`、`cross_domain_manifest.jsonl` 记录配置、命令、软件版本、权重和划分。涉及 Kaggle 的任务另存 `kaggle.jsonl`，风格库及参数在 `style.json`。
- `training_curve.csv` 和 `training_curve.png` 记录阶段损失与源域验证轨迹。`checkpoints/*_last.pt` 用于恢复，`best.pt` 用于最终学生测试，`final.pt` 保留末步状态。方法 3、4 另存预训练权重。
- `test/metrics.csv`、`test/summary.json`、`*.prob.npy`、`*.prob.png`、`*.mask.png`、`*.error.png`、`*.overlay.png` 保存测试数据。误差图绿色为真阳性，红色为漏检，蓝色为误检。
