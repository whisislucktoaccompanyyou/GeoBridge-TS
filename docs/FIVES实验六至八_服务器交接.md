# FIVES 实验六至八｜服务器交接与验收

## 1. 给接手者

在 GeoBridge-TS 项目根目录工作。先核对 [实验方案](FIVES实验六至八_伪标签与少标注验证方案.md) 第 1～7 节和 [独立配置](../config/fives_e6_e8.json)。本次没有启动真实训练。请在 Linux 服务器验收真实 222 清单、双 GPU 调度和真实教师预测。只做验收时，执行到第 3 节即可。正式训练按用户安排开始。

- 入口为 `scripts/run_fives_e6_e8.py`。数据准备见 `data/fives_e6_e8.py`，训练和诊断见 `training/fives_e6_e8.py`，教师导入见 `training/fives_teacher.py`，汇总见 `training/fives_e6_e8_reports.py`。
- 复用旧四方法的缓存、模型、损失、原图评分和调度函数。无需运行旧启动脚本或重建历史目录。所有写入指向新批次目录。不要用旧结果路径作输出，不要删改历史缓存或清单。
- 大模型负责调度。新 part_01 的像素掩膜来自 FR-UNet 及公开 CHASEDB1 权重。原调用细节需要从实际记录补全。本入口只接受已有离线结果，不会下载权重、训练教师或请求外部服务。
- 未自动加入实验五、随机筛选对照 E7-R 或方案第 8 节。E7 与 E6 的差值同时受样本数量和构成影响，不能单独归因为筛选好坏。

## 2. 配置和数据前提

建议在已安装项目依赖的 Python 3.11+ 环境运行。确认 PyTorch 与服务器 CUDA 兼容、可见两张 GPU，并为本批次准备独立磁盘空间。每个学生保留三域原图概率、掩膜、叠加图及检查点。按本机图像尺寸和种子数预估容量。

```bash
python -V
python -c "import torch, scipy, skimage, PIL, numpy, xlsxwriter; print(torch.__version__, torch.cuda.device_count())"
nvidia-smi
df -h .
```

| 配置项 | 默认值和注意事项 |
| --- | --- |
| history_dir | `runs/fives_four_methods_20261220_newpseudo/data`。优先核验 `kaggle.jsonl` 与 `report.json`，有 `kaggle_replaced.jsonl` 时交叉比对 |
| fallback_manifest | 如主清单或报告缺失，使用 222 的 `kaggle_replaced.jsonl` 和 `runs/fives_four_methods_20261217/data/kaggle.jsonl` 重建对应关系。主清单哈希错误会中止 |
| 人工清单 | 222 中的 `training_pool.jsonl`、`train_{4,16,64,580}.jsonl`、`validation.jsonl` 及 `fives_test.jsonl`、`drive_test.jsonl`、`stare_test.jsonl`。优先路径还会核验报告列出的其他清单，包括历史 8、32 档 |
| 原始文件 | 历史清单引用的原图、伪标签、人工真值、原图 FOV 仍需可读。若绝对路径变动，先恢复只读挂载。配置内相对路径从项目根目录解析 |
| split_seed / sample_seed / seeds | 分别控制验证划分、人工子集和训练初始化。默认 2026 / 2026 / [2026] 复用 222 的图像 ID。多种子可设 [2026, 2027, 2028]。改变人工抽样种子时另建批次，分开报告 |
| primary_method / primary_count | 主分析为 FIVES 上 E6 的 64 张组。其余结果为探索性。默认非劣效界值 0.0100，绝对目标 0.8000。正式运行前确认并冻结 |
| e7_old_count / e7_fixed_manifest | 默认 K 为 920。可改 K 或指定含 K 条旧候选的 JSONL，每行至少含规范化的 `sample_id`，推荐附 `image_sha256` 和 `label_sha256`。固定清单优先于自动名额。缺额、无效 ID、重复 ID 都应排查 |
| human_controls | 默认为 []。需要评估伪标签贡献和纯人工全量距离时，在首次预检前改为 [64, 580]。每个种子另加两个从随机初始化开始的 H 任务，使用相同微调流程。历史实验一的学习率和预热方式不同，不自动充当 H |
| pseudo_provenance | 按原始调用记录补充后处理和人工质检投入。正式抽查时登记人次、耗时和发现的问题。不得把未知设置写成作者仓库默认值 |

建议保留仓库默认配置，另复制一份用于正式服务器批次。首次预检后配置会绑定批次目录，任何参数或输入变更都要使用新目录。下文命令共用以下变量，恢复和查进度时沿用同一组取值。

```bash
PYTHON=${GEOBRIDGE_PYTHON:-python}
ENTRY=scripts/run_fives_e6_e8.py
CFG=config/fives_e6_e8.json
RUN=runs/fives_e6_e8_20261221_initial
```

## 3. 先验收，再训练

### CPU 小样本

```bash
"$PYTHON" -m pytest -q tests/test_fives_e6_e8.py tests/test_fives_four_methods.py
"$PYTHON" "$ENTRY" --config "$CFG" --output-dir "$RUN" --smoke
"$PYTHON" "$ENTRY" --config "$CFG" --output-dir "$RUN" --smoke --resume
"$PYTHON" "$ENTRY" --config "$CFG" --output-dir "$RUN" --smoke --export-only
```

模拟在 `$RUN/smoke/` 下单进程运行，含三种方法、4 和 8 两档、H 对照和模拟教师。检查 `mock_reports/results.json` 的 `mock=true`。重复执行已有模拟需加 `--resume` 或更换目录。模拟只验证程序逻辑，不能作为真实结果。

### 正式预检

```bash
"$PYTHON" "$ENTRY" --config "$CFG" --output-dir "$RUN" --check-only
"$PYTHON" "$ENTRY" --config "$CFG" --output-dir "$RUN" --status
```

预检不启动模型训练。会读取大批图像，重建本批次缓存并计算形态、结构目标和人工验证重采样诊断。首次耗时取决于磁盘和 CPU。后续恢复会复核源文件与缓存哈希。

- [ ] `server_status.json` 为 `checked`，`data/report.json` 的 `mock` 为 false。E6 和 E8 的 `pool_hashes` 一致，均为固定 part_01 的 920 对。E7 前 920 对完全相同，默认共 1840 对，图像 ID 和图像哈希无重复。
- [ ] 检查 `data/selection.json` 的特征定义、版本、中位数、四分位距和分片名额。`selection.jsonl` 的 features 顺序依次为前景占比、骨架密度、面积与骨架长度之比、小于 8 像素的八连通分量前景占比。零四分位距项跳过。分数越小表示形态越接近新标签，不能当作真值 Dice。
- [ ] 先盲看 `data/blind/` 中的原图、绿色叠加及局部放大，再对照 `data/review_key.jsonl`。默认从新标签、入选旧标签、未入选有效旧标签各抽 24 张。记录错位、漏检、过粗和断裂。调整筛选规则须另开批次，禁止依据测试结果调整。
- [ ] 验证集 20 张，训练池 580 张，4 ⊂ 16 ⊂ 64 ⊂ 580，按 A/D/G/N 均衡。测试依次为 FIVES 官方 200 张、DRIVE 公开训练部分 20 张、STARE-AH 20 张。核对三域原图哈希与 FOV，不把测试图加入训练和筛选。
- [ ] `data/validation_resampling.csv` 记录真值缩小再还原的损失，仅用于解释重采样影响。`plan.json` 默认每种子 3 个共享预训练、12 个微调、12 个学生评估，启用 H 后另增对应任务。

## 4. 启动、查看状态和恢复

选择一次跑全或先跑低预算。两条启动命令只执行一条。入口前台运行，下面用 nohup 留存日志。每张可见 GPU 同时至多一个任务。任务目录下有 `console.log`、`progress.json` 和 `status.json`，失败时检查 `error.txt`。

```bash
# 路径一，直接跑完整计划
nohup "$PYTHON" -u "$ENTRY" --config "$CFG" --output-dir "$RUN" --gpus 0,1 > "$RUN/server.log" 2>&1 < /dev/null &

# 路径二，仅预训练和 4、16、64 三档训练及验证，不评估测试集
nohup "$PYTHON" -u "$ENTRY" --config "$CFG" --output-dir "$RUN" --gpus 0,1 --screen-only > "$RUN/screen.log" 2>&1 < /dev/null &
```

```bash
# 查看进度
"$PYTHON" "$ENTRY" --config "$CFG" --output-dir "$RUN" --status

# 初筛结束后补齐全量组，或恢复完整计划
nohup "$PYTHON" -u "$ENTRY" --config "$CFG" --output-dir "$RUN" --gpus 0,1 --resume >> "$RUN/server.log" 2>&1 < /dev/null &
```

初筛中断后如仍只想完成初筛，恢复命令同时带 `--screen-only --resume`。等待旧进程退出后再恢复，避免两个调度器同时写同一目录。已完成任务按状态和产物复用，未完成任务从 `last.pt` 恢复。出现输入、配置、初始化权重或断点指纹错误时，保留原目录排查，不要手工修改指纹。

预训练为 23103 步。E6/E7 使用分割、骨架、内部距离，E8 只分割。`three_epochs.pt` 对应默认 2760、5520、2760 步，仅作诊断。每档微调独立加载同方法的末步 `selected.pt`，剔除辅助头后严格加载主干与分割头。微调共 8000 步，在第 0 步、每 200 步和末步按验证 Dice 选模，平分保留较早者。

检查 `jobs/<任务名>/training_result.json`、`trace.csv`、`visits.csv` 和 `training_curve.csv`。同种子 E6/E8 的初始主干哈希、图像顺序及增强参数必须一致。选中步为 0 表示没有采用微调更新。`training_fit/` 衡量对训练伪标签的拟合，`validation/` 包含逐图诊断，预训练另存 0.10～0.90 的阈值扫描。放大图红色表示漏检，蓝色表示误检。学生固定用 0.5 阈值。全部训练选模完成后才开始学生测试。

## 5. 单独评估 T

入口导入同图离线预测。请从真实运行日志核对权重 SHA-256、代码版本、灰度化、归一化、尺寸、填充裁切、阈值、DTI、增强和其他后处理。核对 CHASEDB1 权重与三域测试图的重叠风险，先在已有样例上复现。没有合格预测可跳过本节，报表保持“未验证”。

准备一个 JSON 文件。下方为结构示意，所有尖括号内容需据实替换，predictions 按三套测试清单逐图填写，共 240 条。路径相对该 JSON 文件。只确认公开权重复现流程时使用 `replica`。确认确为原调用流程时才设 `protocol` 为 `actual` 且 `verified_actual` 为 true。

```json
{
  "mock": false,
  "protocol": "replica",
  "verified_actual": false,
  "model": "FR-UNet",
  "weights_dataset": "CHASEDB1",
  "weights_sha256": "<64 位十六进制>",
  "code_version": "<提交号或代码版本>",
  "grayscale": "<实际处理>",
  "normalization": "<实际参数>",
  "size": "<逐图尺寸处理>",
  "padding_crop": "<实际坐标规则>",
  "threshold": "<实际阈值>",
  "dti": "<是否使用及参数>",
  "tta": "<是否使用及参数>",
  "postprocessing": "<实际后处理>",
  "orchestration": "<调度、选模或融合记录>",
  "overlap_review": "<核查依据和未知风险>",
  "sample_check": "<既有样例复核记录>",
  "predictions": [
    {
      "sample_id": "<测试清单的 sample_id>",
      "image_sha256": "<同一行的 image_sha256>",
      "mask": "masks/<sample_id>.png",
      "probability": "prob/<sample_id>.npy"
    }
  ]
}
```

- `mask` 为实际部署二值 PNG，单通道 0/255。可选 `probability` 为二维浮点 NPY，范围 [0,1]，每个域需完整提供或整域省略。禁止从二值结果伪造概率。
- 默认两个文件均为 EXIF 校正后的原图尺寸。若二者都保存在相同的正方形等比填充画布，可在该行附加 `transform`，包含 `canvas, left, top, width, height, original_width, original_height` 七个像素整数。按真实坐标去填充，掩膜最近邻、概率双线性恢复。任意分块、重叠或其他裁切须先在外部还原至原图。不得套用固定 DRIVE 尺寸。
- 同一批次冻结一套教师推理配置及文件指纹，见 `teacher/inference.json`。若有多个候选，先在验证集选定主流程并记录其他结果。不要用测试分数选择教师。

```bash
"$PYTHON" "$ENTRY" --config "$CFG" --output-dir "$RUN" --teacher-only /absolute/path/predictions.json
"$PYTHON" "$ENTRY" --config "$CFG" --output-dir "$RUN" --export-only
```

## 6. 交付结果和验收口径

- `jobs/evaluate_<种子>_<方法>_<张数>/<域>/` 保存原图坐标逐图预测、`metrics.csv` 和 `summary.json`。T 的实际后处理结果在 `teacher/<域>/metrics.csv`，有概率才生成统一阈值对照 `threshold_05.csv`。
- `reports/summary.csv`、三域独立 CSV、`per_seed.csv`、`results.json`、标注量曲线和相同病例对照图为最终交付。结果保持 0～1 量纲，百分点展示时乘 100。逐图按 ID 配对，先在同一图上平均种子差值，再固定种子做 10000 次病例重抽样。有可靠患者 ID 时按患者成组抽样。区间反映给定训练重复下的病例波动。单种子仅作初筛。
- 只在 FIVES 主分析行判定主假设。S−F 的双侧 95% 区间下限严格大于 −0.0100，且同一 S 的 S−T 下限严格大于 0，才满足联合条件。S−H 和均值是否严格大于 0.8000 单列。真实教师缺失或仅有复现版时，联合结果必须为“未验证”。未运行匹配人工组时不归因于伪标签。
- 64 对 580 张减少 88.97% 训练标注。计入共同验证标注为 84 对 600 张，减少 86.00%。另报教师权重来源、质检投入、无法核查患者身份及既往测试结果参与提出假设的局限。
- 交接时请返回批次路径、配置、数据指纹、预检结果、训练与测试状态、三域报告和异常清单。若出现缺图、重复 ID、未定义 Dice、缓存或权重不匹配，先保留错误现场。其他未定义指标见 `results.json` 的 `anomalies`，不以零替代。
