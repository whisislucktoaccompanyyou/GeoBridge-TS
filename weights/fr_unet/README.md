# FR-UNet 离线伪标签生成权重

本目录的 `preview_finetuned.pth` 用于复现新 part_01 的分割流程。它只供离线生成标签使用。实验九的学生模型从 E8 或 E6 的预训练检查点加载。

## 文件来源和校验

- 已从本地历史工作目录 `CTA大模型_分割/.retina_work/` 复制原始文件。`kaggle_part01_manifest.json` 记录了 1000 张图的生成来源，`final_frozen_predictions.json` 中的权重摘要与当前文件一致。原工作目录和眼底数据不随项目分发。
- 文件大小为 29,690,754 字节，SHA256 为 `a3169256d5412806e856f3911b98d6b75ba296523efabd91f7afc46a68df75c8`。仅该 pth 文件已从 Git 忽略规则中排除，按普通二进制文件管理。
- 基础模型使用 [FR-UNet 官方 CHASEDB1 epoch 40 权重](https://raw.githubusercontent.com/lseventeen/FR-UNet/master/pretrained_weights/CHASEDB1/checkpoint-epoch40.pth)，原下载名 `chase_checkpoint.pth`，SHA256 为 `a451f687980e8f2b11b5922fdb05f62f6c72fb8344811a0a736409792d0eacf4`。原始权重只在追溯微调来源时需要。官方链接不能下载这个项目的微调文件。

在项目根目录执行校验，必须看到 `preview_finetuned.pth: OK`。

```bash
(cd weights/fr_unet && sha256sum -c SHA256.txt)
```

## 微调记录和使用范围

历史脚本使用 DRIVE 26、27、30、33、34、35、36、39 号训练，40 号验证。随机种子 131，每步 24 个 64×64 灰度块，AdamW 初始学习率 0.0001，余弦退火，共 600 步，每 100 步验证。损失为视野内 0.65 × BCE 加 0.35 × Dice 损失。保存的是第 200 步的参数，单张验证图 40 的 Dice 约 0.8131。该数值不能代表整套 DRIVE 或无人工标注的 Kaggle 的真实精度。

[历史微调脚本](../../scripts/fr_unet/finetune_preview.py) 整理为显式路径参数，另存 `preview_reproduced.pth`，仅供追溯。正式生成标签无需重新微调。[推理脚本](../../scripts/fr_unet/kaggle_part01.py) 校验 SHA256 后，从 `state_dict` 严格加载模型。[服务器操作手册](../../docs/FR-UNet_服务器批量生成伪标签.md) 包含十张复现、分片推理及质量检查。

## 上游版本和许可

[上游仓库](https://github.com/lseventeen/FR-UNet) 的 `master` 版本模型代码已随项目保存在 [third_party/FR-UNet](../../third_party/FR-UNet/)，保留 [MIT 许可证](../../third_party/FR-UNet/LICENSE) 和 Copyright (c) 2022 liuwentao。原始下载记录未确认具体提交号，复现时以本项目保存的文件和 Git 提交为准，不要用最新分支直接覆盖。

MIT 声明适用于所附代码。权重还涉及 CHASEDB1 预训练和 DRIVE 微调。对外公开或再分发前，应分别核实上游权重与相关数据集的使用和再分发条款。将原图、标注、逐图预测及运行记录保留在受控服务器上。
