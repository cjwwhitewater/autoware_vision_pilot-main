# NK-POV 共享更改文档

创建日期：2026-05-29  
适用仓库：以 `Models` 为根目录的 NK-POV / POV Models GitHub 仓库  
重点方向：SceneSeg 三类语义分割模型的训练工程化、loss 优化、实验记录与后续结构优化

## 1. 文档用途

本文件用于项目组共享记录每次 GitHub 提交的改动范围、版本号、训练配置、训练结果和后续动作。后续每次提交建议同步更新本文，避免实验结论只留在个人终端、TensorBoard 或本地临时文件中。

当前仓库根目录即原项目的 `Models` 目录，主要包含：

- `training/`：训练脚本与 trainer 实现。
- `model_components/`：SceneSeg、Scene3D、EgoLanes 等模型结构组件。
- `data_utils/`：数据加载、增强、指标与工具。
- `data_parsing/`：多数据集预处理脚本。
- `inference/`、`visualizations/`、`exports/`：推理、可视化和模型导出相关代码。
- `my_requirements.txt`：当前共享环境配置参考。

## 2. 协作记录规范

建议每次 GitHub 提交至少记录以下字段：

| 字段 | 说明 |
| --- | --- |
| 版本号 | 建议使用 `v主版本.次版本.修订号`，例如 `v0.2.1`。 |
| Git 提交 | 填写 commit hash，未提交前可写 `待提交`。 |
| 改动范围 | 具体到目录或关键文件，例如 `training/scene_seg_trainer.py`。 |
| 内容概述 | 说明改了什么、为什么改。 |
| 实验配置 | 数据集、loss、batch size、采样策略、checkpoint、训练轮数等。 |
| 训练结果 | best overall、best foreground、last validation、per-domain 结论等。 |
| 风险与下一步 | 是否影响可复现性、是否需要复跑、是否需要组员验证。 |

## 3. 当前版本记录

| 版本 | 日期 | Git 提交 | 改动范围 | 内容概述 | 实验状态 |
| --- | --- | --- | --- | --- | --- |
| `v0.1.0` | 2026-05-13 | 历史本地修改 | `model_components/scene_context.py`、`data_utils/load_data_scene_seg.py`、`training/scene_seg_trainer.py`、`training/train_scene_seg.py`、`training/test_validate_scene_seg.py` | 完成 SceneSeg 训练工程化修复：真实 batch、DataLoader、向量化标签/IoU/可视化、可恢复 checkpoint。 | 已通过语法与离线分析脚本验证，服务器 CE baseline 已验证有效。 |
| `v0.2.0` | 2026-05-19 至 2026-05-21 | 历史本地修改 | `training/scene_seg_trainer.py`、`training/train_scene_seg.py` | 增加 loss ablation 入口：`weighted_ce`、`weighted_ce_dice`、`weighted_focal`、`weighted_focal_dice`，并增加 per-domain validation、best overall / best foreground 记录。 | CE baseline 已完成。 |
| `v0.2.1` | 2026-05-21 至 2026-05-24 | 历史本地修改 | `training/scene_seg_trainer.py` | 加固 CE+Dice：Dice 不再构造 one-hot，CE/Focal/Dice 共用 `log_softmax`，移除 `probs.new_tensor(0.0)` 累加点，增加 loss 有限性调试检查。 | CE+Dice 严格对照仍需继续定位长时间 CUDA 异常。 |
| `v0.3.0` | 2026-05-29 | f1a7087 | 仓库根目录、`README.md`、`.gitignore`、`LICENSE`、`my_requirements.txt`、`NK-POV-README.md` | 将 GitHub 仓库范围收敛为 `Models`，补充共享环境配置和协作文档。 | 待组员拉取并确认可运行。 |
| `v0.3.1` | 2026-06-02 | 待提交 | `training/train_scene_seg.py`、`training/test_validate_scene_seg.py`、`data_utils/load_data_scene_seg.py` | 针对 validation 阶段 worker / 页面文件 / 显存峰值问题增加稳定性开关：训练和验证 worker 分离、validation batch 独立设置、可关闭 pin memory / visualization、CUDA memory 日志、validation 后可选 empty cache，并将 Augmentations 改为每进程懒加载复用。 | 待在 4060 8GB 和 3080 10GB 环境复跑验证。 |
| `v0.3.2` | 2026-06-12 | 待提交 | `training/train_scene_seg.py`、`analysis/analyze_sceneseg_run.py`、`analysis/analyze_sceneseg_run_light.py` | 将新实验输出根目录迁移到 `D:/个人/组内/POV-output`；默认只保留 `best_overall`、`best_foreground` 和滚动覆盖的 `latest_epoch` checkpoint，旧式 `iter_*` 改为 `--save-step-checkpoints` 可选；补充轻量分析脚本以适配无 pandas 环境。 | Clean CE+Dice A 已完成并归档，后续进入 loss ablation。 |

## 4. SceneSeg 当前任务定位

SceneSeg 是 POV 中的前视安全感知分割模型。训练时输出 3 类：

- `background`：背景元素、天空、未标注区域、道路边界等。
- `foreground`：车辆、行人、骑行者、动物、异常障碍物等安全相关前景目标。
- `road`：可行驶路面。

当前优化重点不是只追求 overall IoU，而是提升 foreground 的稳定性。已有实验显示，foreground 是最容易受类别不均衡、数据集 domain 差异、恶劣天气与标注风格差异影响的类别。

## 5. 工程化改动摘要

以下内容整理自 `analysis/SceneSeg_training_fix_log_2026-05-13.md` 和后续分析文档。

### 5.1 真实 batch 训练

原始 `SceneContext.forward()` 对 batch 维有硬编码，导致 SceneSeg 实际只能单样本前向，再用梯度累积模拟 batch。当前已改为按 `batch_size` 动态 reshape，使模型支持真实批量输入。

收益：

- `--batch-size` 表示真实 device batch size。
- `--grad-accum-steps` 单独控制梯度累积。
- 训练吞吐和 GPU 利用率明显优于原始单样本流程。

### 5.2 DataLoader 化

新增 `SceneSegTorchDataset`，训练与验证统一通过 PyTorch `DataLoader` 读取样本，支持：

- `batch_size`
- `num_workers`
- `pin_memory`
- `persistent_workers`
- train / val split
- train 阶段在线增强

这一步解决了原来主线程逐张读图、逐张解析标签、GPU 等 CPU/I/O 的问题。

### 5.3 标签、IoU 和可视化向量化

原始代码中标签构造、IoU 计算和预测可视化包含大量 Python 像素级循环。当前已改为：

- 用 NumPy 布尔掩码构造三类 ground truth。
- 用 batch tensor 和布尔运算计算 per-class IoU / overall IoU。
- 用 mask 到 RGB colormap 的张量索引生成可视化。

收益主要体现在验证阶段和可视化保存阶段，减少周期性卡顿。

### 5.4 可恢复 checkpoint

原始代码只保存 `model.state_dict()`，无法恢复 optimizer、epoch 和 global step。当前保存两类文件：

- `*.pth`：仅模型权重，兼容推理和可视化脚本。
- `*_resume.pth`：完整训练状态，包含模型、优化器、epoch、global step、best 指标和 loss 配置。

训练中还会显式保存：

- `best_overall.pth`
- `best_overall_resume.pth`
- `best_foreground.pth`
- `best_foreground_resume.pth`

这样后续分析不再只看 final epoch，而是以 best checkpoint 为准。

### 5.5 指标与日志增强

当前训练脚本新增或明确记录：

- `Val/Overall_IoU`
- `Val/Class_Average_IoU`
- `Val/Foreground_PR`
- `Val/Pixel_Accuracy`
- `Val/{DATASET}/...` per-domain validation
- `metrics.json`
- `train.log`

`train.log` 会记录原始命令、工作目录、Python / PyTorch / CUDA 信息、训练参数、异常栈和完成时间，便于组员复盘。

## 6. 训练结果记录

### 6.1 工程修改前联合训练：May04_20-56-18_CJW（作者源码）

这次训练是在工程化修复前的旧代码上完成，可作为历史参照，但不作为当前严格 baseline。

| 指标 | 最佳 step | 最佳值 | 最终 step | 最终值 | 从最佳回落 |
| --- | ---: | ---: | ---: | ---: | ---: |
| overall | 250751 | 0.91910 | 333823 | 0.84570 | 0.07340 |
| background | 250751 | 0.94300 | 333823 | 0.88718 | 0.05581 |
| foreground | 250751 | 0.64373 | 333823 | 0.49740 | 0.14633 |
| road | 250751 | 0.84976 | 333823 | 0.75443 | 0.09533 |

诊断：

- final epoch 不是最佳模型，必须保存和比较 best checkpoint。
- foreground 后期退化最大，是 SceneSeg 当前最重要短板。
- 训练 loss 已很低，但 validation 不同步提升，说明 weighted CE loss 不是最终安全目标的充分代理。
- 修改前完整联合训练约 119 小时，该耗时不代表当前工程化代码速度。

### 6.2 工程修复后的 CE baseline：May20_CE-baseline-12h-batch2

该实验用于验证工程化修复是否有效，不用于评价 Dice / Focal / ASPP 等算法改动。

关键配置：

| 项目 | 值 |
| --- | --- |
| loss | `weighted_ce` |
| class weight cap | `--class-weight-max 0` |
| sampling | `dataset_balanced` |
| batch size | 训练中途因显存由 4 降到 2 |
| train samples | 33428 |
| val samples | 3711 |
| datasets | ACDC、IDDAW、MUSES、MAPILLARY、COMMA10K |

主要指标：

| 指标 | 数值 |
| --- | --- |
| best overall | 0.93651 @ step 120000 |
| best foreground | 0.58843 @ step 128000 |
| last overall | 0.93156 @ step 136000 |
| last foreground | 0.55443 @ step 136000 |
| last class average IoU | 0.80111 |
| last pixel accuracy | 0.96367 |
| last foreground precision | 0.74711 |
| last foreground recall | 0.96056 |

与修改前 May04 final 对比：

| 对比项 | 修改前 May04 final | 工程化 CE baseline final | 变化 |
| --- | ---: | ---: | ---: |
| overall | 0.84570 | 0.93156 | +0.08586 |
| foreground | 0.49740 | 0.55443 | +0.05703 |

结论：

- 工程化修复显著改善训练稳定性和 final overall。
- best checkpoint 机制有效，最佳点和最终点可以明确区分。
- foreground 仍未真正解决，best foreground 仍低于旧 May04 历史 best foreground `0.64373`。
- 当前 CE baseline 的 foreground recall 很高、precision 偏低，更像误检偏多，而不是漏检严重。

### 6.3 CE baseline 的 per-domain foreground 结果

最后一次 validation 的 foreground 结果：

| 数据集 | foreground IoU | precision | recall | 诊断 |
| --- | ---: | ---: | ---: | --- |
| IDDAW | 0.69041 | 0.84119 | 0.97313 | 当前最好，说明模型能在部分 domain 上学到稳定 foreground。 |
| COMMA10K | 0.53346 | 0.77630 | 0.95312 | 中等，recall 高，precision 仍需看误检。 |
| MAPILLARY | 0.52368 | 0.69606 | 0.96309 | 中等偏低，precision 明显偏低。 |
| ACDC | 0.46431 | 0.63623 | 0.92281 | 明显拖后腿，疑似恶劣天气或标注风格导致误检。 |
| MUSES | 0.44065 | 0.68012 | 0.92693 | 明显拖后腿，需要重点看可视化和标注映射一致性。 |

后续实验需要重点关注 ACDC / MUSES 是否仍拖累 aggregate foreground。

## 7. Loss + Dice 改动记录

### 7.1 改动动机

SceneSeg 当前的动态 weighted CE 形式近似：

- background: `num_pixels / (background_pixels + 5120)`
- foreground: `num_pixels / (foreground_pixels + 5120)`
- road: `num_pixels / (road_pixels + 5120)`

weighted CE 是逐像素分类目标，容易优化，但不一定直接对应 IoU / 区域重叠质量。Dice loss 直接优化预测区域与真实区域的重叠，适合 foreground 像素占比低、形状细碎、类别不均衡的分割任务。

当前实现采用 foreground-weighted soft Dice：

- background、road 权重为 `1.0`。
- foreground 权重为 `--foreground-dice-weight`，默认 `2.0`。
- 总 loss 为 `weighted CE + dice_weight * Dice`。

### 7.2 新增 loss 类型

`training/scene_seg_trainer.py` 支持：

- `weighted_ce`：工程修复后的 CE baseline，用于控制实验。
- `weighted_ce_dice`：weighted CE + foreground-weighted Dice。
- `weighted_focal`：后续 hard pixel / hard example 对照入口。
- `weighted_focal_dice`：focal + Dice 组合入口。

新增训练参数：

| 参数 | 默认值 | 说明 |
| --- | --- | --- |
| `--loss-type` | `weighted_ce_dice` | 选择 loss 类型。 |
| `--dice-weight` | `0.5` | Dice loss 在总 loss 中的权重。 |
| `--foreground-dice-weight` | `2.0` | Dice loss 内部 foreground 类权重。 |
| `--focal-gamma` | `2.0` | Focal loss gamma。 |
| `--class-weight-max` | `25.0` | 裁剪每图动态 class weight；设为 `0` 或负数关闭。 |
| `--debug-loss-checks` | 关闭 | 短程调试用，对 loss 相关张量做有限性检查。 |

### 7.3 CE+Dice 稳定性加固

首次启用 `weighted_ce_dice` 时曾出现 `CUDA error: unspecified launch failure`。当前已做如下加固：

- Dice loss 不再构造 `F.one_hot(targets, num_classes=3)`，改为逐类计算。
- CE、Focal、Dice 共用一次 `F.log_softmax(logits, dim=1)`。
- Dice 从共享的 `log_probs.exp()` 得到概率，减少额外 softmax kernel。
- 移除 `probs.new_tensor(0.0)` 累加写法，改为每类 Dice 项 `torch.stack(dice_terms).sum()`。
- 在进入 CUDA 前检查 class weights 的形状、NaN/Inf 和负值。
- 增加 `--debug-loss-checks`，用于短程 sanity run，同步检查 logits、log probabilities、pixel weights、Dice loss 和 total loss 是否有限。

注意：截至 2026-05-24，`weighted_ce_dice --class-weight-max 0` 长时间训练仍可能在 CUDA 同步点报 `unspecified launch failure`。该问题不是启动即现，更像长时间训练中的 CUDA kernel、显存压力、驱动/GPU 稳定性、pinned memory、TensorBoard figure 或极端 batch 数值共同触发。当前不应把未完整跑完的 CE+Dice 训练当作最终实验结果。

建议下一步：

- 用 `--debug-loss-checks` 和 `CUDA_LAUNCH_BLOCKING=1` 做短程定位。
- 从同一 checkpoint 改为 `--class-weight-max 25` 做稳定性隔离。
- 临时把 `--vis-every` 调大，例如 `--vis-every 1000000`，隔离 TensorBoard figure 写入影响。

## 8. 推荐训练指令

以下命令假设当前工作目录就是 GitHub 仓库根目录，也就是本文件所在的 `Models` 目录。请把 `E:/path/to/processed_root` 替换为实际处理好的数据根目录。该根目录下应包含 `ACDC/`、`IDDAW/`、`MUSES/`、`Mapillary_Vistas/`、`comma10k/` 等子目录。新实验建议统一保存到 `D:/个人/组内/POV-output`，避免继续堆到旧的 `output-test` 中。

### 8.1 工程修复后的 CE baseline

PowerShell：

```powershell
python training/train_scene_seg.py -s D:/个人/组内/POV-output/scene_seg_ckpt_engineering_ce/ -r E:/path/to/processed_root --batch-size 4 --val-batch-size 2 --grad-accum-steps 1 --num-workers 4 --val-num-workers 0 --num-epochs 10 --loss-type weighted_ce --class-weight-max 0 --sampling-strategy dataset_balanced --vis-every 0 --disable-pin-memory --empty-cache-after-validation
```

Linux / bash：

```bash
python training/train_scene_seg.py \
  -s /path/to/POV-output/scene_seg_ckpt_engineering_ce/ \
  -r /path/to/processed_root/ \
  --batch-size 4 \
  --val-batch-size 2 \
  --grad-accum-steps 1 \
  --num-workers 4 \
  --val-num-workers 0 \
  --num-epochs 10 \
  --loss-type weighted_ce \
  --class-weight-max 0 \
  --sampling-strategy dataset_balanced \
  --vis-every 0 \
  --disable-pin-memory \
  --empty-cache-after-validation
```

用途：

- 验证 DataLoader、真实 batch、checkpoint、per-domain validation、日志落盘是否稳定。
- 作为后续 loss 对照的控制组。
- 与 Dice 严格对照时，除 `--loss-type` 和 Dice 相关参数外，其他关键参数尽量保持一致。

### 8.2 Dice loss 严格对照

PowerShell：

```powershell
python training/train_scene_seg.py -s D:/个人/组内/POV-output/scene_seg_ckpt_engineering_ce_dice/ -r E:/path/to/processed_root --batch-size 4 --val-batch-size 2 --grad-accum-steps 1 --num-workers 4 --val-num-workers 0 --num-epochs 10 --loss-type weighted_ce_dice --dice-weight 0.5 --foreground-dice-weight 2.0 --class-weight-max 0 --sampling-strategy dataset_balanced --vis-every 0 --disable-pin-memory --empty-cache-after-validation
```

Linux / bash：

```bash
python training/train_scene_seg.py \
  -s /path/to/POV-output/scene_seg_ckpt_engineering_ce_dice/ \
  -r /path/to/processed_root/ \
  --batch-size 4 \
  --val-batch-size 2 \
  --grad-accum-steps 1 \
  --num-workers 4 \
  --val-num-workers 0 \
  --num-epochs 10 \
  --loss-type weighted_ce_dice \
  --dice-weight 0.5 \
  --foreground-dice-weight 2.0 \
  --class-weight-max 0 \
  --sampling-strategy dataset_balanced \
  --vis-every 0 \
  --disable-pin-memory \
  --empty-cache-after-validation
```

用途：

- 只把 loss 从 `weighted_ce` 改为 `weighted_ce_dice`，观察 Dice 对 foreground 的净效果。
- 重点看 foreground IoU、precision、recall，不只看 overall。
- 如果 foreground recall 上升但 precision 明显下降，说明 Dice 可能加重 foreground 过预测，应降低 `dice_weight` / `foreground_dice_weight`，或优先尝试 `--class-weight-max 25`。

### 8.3 从 checkpoint 恢复训练

```powershell
python training/train_scene_seg.py -s D:/个人/组内/POV-output/scene_seg_ckpt_engineering_ce_dice_resume/ -r E:/path/to/processed_root -c D:/个人/组内/POV-output/scene_seg_ckpt_engineering_ce_dice/latest_epoch_resume.pth --batch-size 4 --val-batch-size 2 --grad-accum-steps 1 --num-workers 4 --val-num-workers 0 --loss-type weighted_ce_dice --dice-weight 0.5 --foreground-dice-weight 2.0 --class-weight-max 0 --sampling-strategy dataset_balanced --vis-every 0 --disable-pin-memory --empty-cache-after-validation
```

如果仍在外层 POV 大目录运行，而不是在 `Models` 仓库根目录运行，把命令里的 `training/train_scene_seg.py` 改为 `Models/training/train_scene_seg.py`。

## 9. 实验结果填写模板

后续每次训练完成后，在这里追加一节。

### 实验名称：待填写

| 字段 | 内容 |
| --- | --- |
| 版本号 | `vX.Y.Z` |
| Git commit | 待填写 |
| 输出目录 | 待填写 |
| 数据根目录 | 待填写 |
| 关键参数 | loss、class-weight-max、batch-size、grad-accum、sampling-strategy、num-workers |
| checkpoint | best overall / best foreground / resume checkpoint |
| best overall | value @ step |
| best foreground | value @ step |
| last validation | overall、foreground、class average、precision、recall |
| per-domain 诊断 | ACDC、IDDAW、MUSES、MAPILLARY、COMMA10K |
| 与 CE baseline 对比 | 提升、持平、退化，误检/漏检变化 |
| 结论 | 保留、回退、调参或进入下一实验 |
