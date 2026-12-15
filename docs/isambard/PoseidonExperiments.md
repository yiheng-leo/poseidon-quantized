# Poseidon 实验进度 · Isambard

## 2026-12-15 交接摘要

| 实验线 | 已有结果 | 对账入口（Isambard 仓库相对路径） |
| --- | --- | --- |
| Poseidon 三 seed 正式矩阵 | NS-PwC、CE-RM、Wave-Gauss 的 AWQ、GPTQ、BRECQ、PPQ、SBPQ、SBPQ\* 各 27/27。SAFE-SVD 两种 selector 合计 54/54，论文取 `safe`。SBPQ\* 补评估 `9071005`、`9071006`、`9071007` 均成功退出 | 各数据集的 `results/<数据集>/result.json`、`logs/poseidon-isambard-sbpq-mc-base-loss-sobolev10-3seed-v1/plan.json` 和 `scripts/report_poseidon_latex.py` |
| VICON 初始对比 | 14 个基线或变体 × 3 档，加上原始 SBPQ 和 SBPQ\* 各 3 档，共 48/48 | `results/VICON/isambard-vicon-baselines-default-v1/` 和 `logs/poseidon-isambard-vicon-sbpq-pair-default-v1/plan.json` |
| MPP 初始对比 | AWQ、GPTQ、BRECQ、PPQ、原版 SBPQ 各 3 档，seed 42，共 15/15，与同一 FP 比较 | `results/MPP/isambard-seed42-348-v1/evaluation/safesvd-val-ongt-v1/summary.json` |
| VICON / MPP 超参数 sweep | 59/60。VICON 29/30、MPP 30/30。VICON 原版 SBPQ 4-bit 的 init8、2000 步作业 `9304007_23` 超时，缺模型和评估 | `logs/sbpq-transfer-tune-20261213-v1/final-results.json` |
| SBPQ\* 机制验证 | 121/121，包括 97 个首批对照和 24 个后续对照，覆盖训练、重舍入和逐层恢复 | `logs/sbpq-star-mechanisms-20261213-v1/summary.json` |
| SBPQ\* 组合实验 | 6/6。两种模型各 3、4、8-bit，seed 42，实际位宽均在对应 GPTQ 的 0.0001 bit 内。汇总作业 `9407420` 成功 | `logs/sbpq-star-combined-gptq-budget-s42-20261215-v1/summary.json` |

VICON 4-bit 的正式测试中，SBPQ\* 的相对 Sobolev 误差增幅为 25.65%，GPTQ 为 32.88%。六组的 Base Loss 均高于对应 GPTQ。MPP 三档的两项误差均低于上一轮 SBPQ\*，其中 3、4-bit 有同实际位宽的跨轮对照。逐档位宽、三方误差、旧 8-bit 预算差异和作业号见[组合实验结果](SBPQTransferTuning.md#组合实验结果)。

## 2026-12-04 14:40 历史快照（北京时间）

### Poseidon SBPQ*（Base Loss + 10 × Sobolev）

三个数据集的 3／4／8-bit 与 `1-default`、`7-7`、`42-42` 共 27 组量化均已完成。原评估 `9043638`、`9043640`、`9043642` 因 `load_report` 收到字符串路径而报 `AttributeError`。在该轮 `launch.py` 修复为 `Path(report)` 后，复用对应 FP profile 补跑 24 组缺失评估。Wave-Gauss 的 `1-default` 三档沿用已核验的先导结果。

| 数据集 | 新评估 Slurm ID | Slurm 状态 | 已核验测试结果 | 待评估 |
| --- | --- | --- | ---: | --- |
| NS-PwC | `9071005` | `RUNNING` | 6／9 | `42-42` 的 3／4／8-bit |
| CE-RM | `9071006` | `RUNNING` | 6／9 | `42-42` 的 3／4／8-bit |
| Wave-Gauss | `9071007` | `COMPLETED`，耗时 24:35 | 9／9 | — |

新模型位于 `results/<数据集>/isambard-sbpq-mc-base-loss-sobolev10-3seed-v1/`。Wave-Gauss 先导模型位于 `results/Wave-Gauss/isambard-sbpq-mc-base-loss-sobolev10-v1/`。原计划和新作业回执分别位于 `logs/poseidon-isambard-sbpq-mc-base-loss-sobolev10-3seed-v1/plan.json` 和同目录的 `eval-retry-jobs.tsv`。评估增量写入各数据集的 `result.json`。

Wave-Gauss 三 seed 对照如下。斜线前后为原版 SBPQ 和 SBPQ*。百分数是在各 seed 上先计算绝对相对 FP 变化，再汇总为均值 ± 样本标准差。

| 目标 bits | 实际 bits（原版／SBPQ*） | Base Loss（%，原版／SBPQ*） | Sobolev（%，原版／SBPQ*） |
| ---: | --- | --- | --- |
| 3 | 3.009 ± 0.021／2.987 ± 0.011 | 8.564 ± 0.206／8.355 ± 0.529 | 1169.676 ± 20.431／534.844 ± 93.616 |
| 4 | 3.980 ± 0.007／3.972 ± 0.001 | 4.670 ± 0.473／4.194 ± 0.253 | 705.552 ± 32.080／321.894 ± 1.583 |
| 8 | 7.908 ± 0.001／7.907 ± 0.001 | 0.186 ± 0.028／0.143 ± 0.033 | 24.264 ± 2.641／22.005 ± 1.749 |

### Poseidon 正式对比与导表

| 方法 | 核验覆盖 | Isambard 计划或产物入口 |
| --- | --- | --- |
| AWQ、GPTQ、BRECQ | 各 27／27 | `logs/poseidon-isambard-ptq-baselines-3seed-v1/plan.json`，含复用路径。实际位宽读同 profile 的 `result.avg_weight_bits` |
| PPQ layerwise | 27／27 | `logs/poseidon-isambard-3seed-v1-plan.json`。正式三 seed 表使用共用 gamma 的配置 |
| 原版 SBPQ | 27／27 | `logs/poseidon-isambard-sbpq-3seed-budget-v1/plan.json`。新两个 seed 共 18 组，配套评估 `8953764`、`8953766`、`8953768` 已完成。`1-default` 使用计划所指的参考模型 |
| SAFE-SVD | 54／54 | `logs/poseidon-isambard-safe-svd-3seed-v1/plan.json`。三个数据集、三个校准 seed、三个 rank ratio、两个 selector。LaTeX 表使用 `safe`，原报告保留 `legacy` |
| SBPQ* | 21／27 | 见上节，Wave-Gauss 完整，NS-PwC 和 CE-RM 各 6／9 |

统一评估使用 SAFE-SVD `test/ongt`，推理 batch 256，物理指标 batch 10，三个数据集的测试 `final_time` 分别为 20、20、15。`results/<数据集>/result.json` 以 plan 中的 profile ID 为准，核对其中的 FP 基线和模型产物身份。NS-PwC 指标键为 `base_loss`、`sobolev_s012`、`continuity`、`vorticity_err`，CE-RM 与 Wave-Gauss 为 `base_loss`、`sobolev_s01`。JSON `change_percent` 保留方向，论文表用 `100 × abs(compressed − FP) / (abs(FP) + 1e-12)`。

在 Isambard 项目根目录重新生成论文表。

```bash
python3 scripts/report_poseidon_latex.py --output logs/poseidon_results_three_seed.tex
```

表按名义压缩比 `1/4`、`1/8`、`3/32` 分组，对应量化 8、4、3 bit。每个数据集都有自己的 `Size` 列，量化方法显示评估的有效位宽，SAFE-SVD 和 FP32 显示模型参数量（百万）。`n/3` 表示生成当时的 seed 覆盖，核查实时状态以 JSON 为准。

### VICON 默认 seed 基线

量化数组 `9056202` 和逐项 `aftercorr` 评估数组 `9056203` 均为 42／42 `COMPLETED`，逐项检查了完成状态和非空 `evaluation.json`。矩阵是 14 个方法或变体 × 3／4／8-bit，激活 32-bit，固定默认校准，配置中的训练与校准 seed 均为 42。计划与回执在 `logs/poseidon-isambard-vicon-baselines-default-v1/`，每项的压缩模型、元数据和单独评估在 `results/VICON/isambard-vicon-baselines-default-v1/<方法>/w<bits>a32-default/`。SBPQ 有两个已成功导出模型的 4 步 GPU 烟测，产物在 `logs/poseidon-isambard-vicon-quant-v1/smoke-full-default-tK6HBG81/` 和 `smoke-vicon-sbpq-DCzKNH3Q/`，正式基线矩阵的 42 项由上述 14 个基线组成。

## 2026-11-29 历史快照

2026-11-29 13:58（北京时间）。SBPQ `7-7`、`42-42` 的 18 项量化全部在运行，产物记录均为 `preparing`，暂无本轮最终位宽和测试结果。三项 SAFE-SVD 评估均在等待各自的量化数组。CE-RM 和 Wave-Gauss 的六组 `1-default` 自动定标结果已核验，正式矩阵 PPQ 的 27 组量化和评估也已核验。

[3／4／8-bit 正式矩阵](PoseidonFormalMatrix.md) 的 81 组量化和原轮 SAFE-SVD 评估均已完成。清单记录了各数据集的评估覆盖和当前评估源码版本的覆盖。

## SBPQ 7-7、42-42 按数据集配方扩展

从各数据集对应的 FP 模型开始量化。目标 3、4、8 bit 的步数上限分别为 4000、2000、200。训练 seed 与随机校准 seed 配对为 7／7 和 42／42。每组使用原正式矩阵的同 seed 校准轨迹，预检核对了 16 条轨迹、1,056 个时间对和 33 个 batch 的校准指纹。

| 数据集 | 量化数组 | SAFE-SVD 评估 | 固定 `likelihood_scale` | Sobolev order | 停止方式 |
| --- | --- | --- | ---: | ---: | --- |
| NS-PwC | `8953763` | `8953764`，`afterok:8953763` | 0.0625 | 2 | 固定步数 |
| CE-RM | `8953765` | `8953766`，`afterok:8953765` | 0.000226311693851053 | 1 | 沿用位宽与总目标早停 |
| Wave-Gauss | `8953767` | `8953768`，`afterok:8953767` | 0.001582666820991347 | 1 | 沿用位宽与总目标早停 |

每个数组的 `_0/_1/_2` 为 `7-7` 的 3／4／8 bit，`_3/_4/_5` 为 `42-42` 的 3／4／8 bit。CE-RM 和 Wave-Gauss 固定使用各自在 `1-default` 实测的自动定标系数，三套数据均使用原 MC likelihood。输出位于 `results/<数据集>/isambard-sbpq-3seed-budget-v1/`，计划与回执位于 `logs/poseidon-isambard-sbpq-3seed-budget-v1/`。评估沿用 SAFE-SVD `test/ongt`、推理 batch 256、物理指标 batch 10，测试 ft20／ft20／ft15，并复用各自的 FP profile。

13:58 快照中，各量化数组均为 0／6 完成、6／6 运行。三项评估均为 `PENDING (Dependency)`。每个训练目录已生成运行状态和计时记录，优化计时均为 0。

## SBPQ 训练前自动定标

六组使用原 MC likelihood 和 `--likelihood_scale nspwc_fp_base_loss`。校准使用 `1-default`、固定前 16 条训练轨迹、ft10、batch 32，共 1,056 个时间对。训练使用 init8、MC10、`prior_scale=1`、学习率 `3.75e-5`、Sobolev order 1，并沿用总训练目标稳定且实际位宽在 `target ± 0.05` 时早停的规则。8-bit 的 200 步上限短于早停所需的 297 步。

每组缓存 FP 输出时计算当前数据集的 FP 校准 `base_loss`，固定使用 `0.0625 × 0.0014613111235314245 / FP 校准 base_loss`。分子锚点来自同协议的 NS-PwC 校准集。每个模型的 `sbpq_likelihood_scale_calibration.json` 保存定标记录。

| 数据集 | 3-bit · 4000 步 | 4-bit · 2000 步 | 8-bit · 200 步 | FP 校准 `base_loss` | 实际 `likelihood_scale` | SAFE-SVD 评估 |
| --- | --- | --- | --- | ---: | ---: | --- |
| CE-RM | `8936467_0` | `8936467_1` | `8936467_2` | 0.4035670613 | 0.000226311694 | `8936468`，`afterok:8936467` |
| Wave-Gauss | `8936469_3` | `8936469_4` | `8936469_5` | 0.05770762615 | 0.001582666821 | `8936470`，`afterok:8936469` |

结果写入 `results/<数据集>/isambard-sbpq-fp-base-loss-scale-v1/`。完整计划与回执位于 `logs/poseidon-isambard-sbpq-fp-base-loss-scale-v1/` 的 `plan.json` 和 `jobs.tsv`。评估沿用 SAFE-SVD、test、`ongt`、推理 batch 256、物理指标 batch 10。CE-RM 用 ft20，复用测试 FP `base_loss=0.6753801107`。Wave-Gauss 用 ft15，复用测试 FP `base_loss=0.05346611142`。

### 最终位宽、SAFE-SVD 损失与量化耗时

2026-11-29（北京时间），Wave-Gauss 的 3-bit 训练于 05:09 完成，评估 `8936470` 于 05:21 完成。CE-RM 的 3-bit 训练于 06:03 完成，评估 `8936468` 于 06:17 完成。两个评估日志均确认复用已有的 FP 基线。

| 数据集 | 目标 bits | 实际步数 | 实际 bits | 命中 `目标 ± 0.05` | 测试 `base_loss` | 相对 FP | 量化总耗时 |
| --- | ---: | ---: | ---: | --- | ---: | ---: | ---: |
| CE-RM | 3 | 4000 | 3.082399 | 否 | 0.674265981 | −0.164963% | 12:08:14 |
| CE-RM | 4 | 1980 | 4.021473 | 是，早停 | 0.673685431 | −0.250922% | 5:41:57 |
| CE-RM | 8 | 200 | 7.848415 | 否 | 0.675431788 | +0.007652% | 0:50:22 |
| Wave-Gauss | 3 | 3960 | 2.985452 | 是，早停 | 0.058149699 | +8.759918% | 11:14:13 |
| Wave-Gauss | 4 | 1782 | 3.987108 | 是，早停 | 0.055771869 | +4.312558% | 5:20:25 |
| Wave-Gauss | 8 | 200 | 7.908504 | 否 | 0.053582311 | +0.217333% | 0:49:10 |

实际位宽取各模型的 `metadata.json`，与 `results/<数据集>/result.json` 中的评估位宽一致。量化总耗时取 `costs.json` 的 `cumulative.wall_seconds`，覆盖校准到导出。CE-RM 3-bit 跑满后高于 3.05 上界，两组 8-bit 跑满后均低于 7.95 下界。

## PPQ layerwise 单 seed 达标结果与耗时

2026-11-29 13:56（北京时间）核对正式矩阵。三个数据集在 `1-default`、`7-7`、`42-42` 的 3／4／8-bit 配置各 9 组，27／27 已量化并在匹配当前评估源码的 SAFE-SVD profile 中验证到结果。数组 `8761907` 的 24 个新任务成功，NS-PwC 的 3 个 `1-default` 模型为复用。按正式矩阵的共享 gamma，NS-PwC 达标 7／9，两个未达标点为 `7-7`、`42-42` 的 8-bit。CE-RM、Wave-Gauss 正式矩阵各达标 0／9，各自 `1-default` 的三档达标模型来自下表的单独补扫。

NS-PwC 使用原 gamma 补扫选点，CE-RM 和 Wave-Gauss 使用 `8783983` 补扫选点。CE-RM 和 Wave-Gauss 补扫 6／6 完成，配套评估数组 `8783985` 3／3 完成。以下均为 `1-default`，实际平均位宽在 `[目标−0.1, 目标]`。SAFE-SVD 测试百分比分别以三个数据集的 FP 为基线，其 `base_loss` 依次为 0.002329166513、0.6753801107、0.05346611142。

| 数据集 | 目标 bits | Gamma | 实际 bits | 测试 `base_loss` | 相对 FP | 单模型量化耗时 | 逐层优化耗时 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| NS-PwC | 3 | `2.3656939e-3` | 2.935658 | 0.023891028 | +925.732934% | 1:11:04 | 31:07 |
| NS-PwC | 4 | `3.3782515e-4` | 3.949471 | 0.012870588 | +452.583436% | 1:10:10 | 31:07 |
| NS-PwC | 8 | `1.1759174e-7` | 7.954565 | 0.003770432 | +61.879042% | 1:08:36 | 30:21 |
| CE-RM | 3 | `4e-3` | 2.975769 | 0.676531255 | +0.170444% | 1:41:27 | 44:32 |
| CE-RM | 4 | `5.0065638e-4` | 3.954533 | 0.676893413 | +0.224067% | 1:29:46 | 38:33 |
| CE-RM | 8 | `8.6406687e-8` | 7.921892 | 0.676043630 | +0.098244% | 1:18:43 | 33:31 |
| Wave-Gauss | 3 | `1.4342912e-2` | 2.930526 | 0.078040883 | +45.963267% | 1:27:13 | 39:15 |
| Wave-Gauss | 4 | `9.9917361e-4` | 3.948861 | 0.065416053 | +22.350497% | 1:23:39 | 36:13 |
| Wave-Gauss | 8 | `1.5429273e-7` | 7.990969 | 0.054894272 | +2.671151% | 1:34:50 | 41:39 |

NS-PwC 模型在 `results/NS-PwC/ppq-layerwise-traj16-ft10-b32-sweep/gamma-<值>/`。CE-RM、Wave-Gauss 模型在 `results/<数据集>/isambard-1seed-tuning-v1/ppq/bit<B>/gamma-<值>/`。两列耗时分别取选中模型 `costs.json` 的 `cumulative.wall_seconds` 和 `cumulative.optimization_seconds`。量化总耗时覆盖校准到导出。评估结果来自各数据集 `result.json` 中匹配当前实现的 SAFE-SVD profile。

## SBPQ 精度项对照

CE-RM 3-bit 手动缩小 MC likelihood 权重 290 倍的训练 `8923427_0` 和评估 `8923428` 均完成。4000 步下，实际位宽从原组的 4.304343 降到 3.078369，SAFE-SVD 测试 `base_loss` 相对 FP 从 −0.091872% 变为 −0.187142%。3.078369 略高于 3-bit 的 3.05 上界。配对结果在 `results/CE-RM/isambard-sbpq-likelihood-div290-v1/comparison.json`。

NS-PwC 改用校准相对 `base_loss` 的训练数组 `8923893` 和评估 `8923894` 已完成。校准复测作业 `8936298` 用同一组 1,056 个时间对比较导出模型，校准 FP 为 0.001461311124，测试 FP 为 0.002329166513。

| 目标 bits | 原 MC 实际 bits | 相对 `base_loss` 组实际 bits | 校准相对 FP（原／新） | 测试相对 FP（原／新） |
| ---: | ---: | ---: | ---: | ---: |
| 3 | 2.985459 | 3.000031 | +63.45%／+657.47% | +39.91%／+519.82% |
| 4 | 3.975199 | 3.990599 | +47.41%／+445.89% | +26.62%／+331.64% |

精度退化在校准集已出现。固定在新组最终步长，三个校准 batch 上新精度项的加权梯度范数分别约为 MC 的 21% 和 30%，STE 对硬舍入损失的局部变化也有偏差。对比与探针见 `results/NS-PwC/isambard-sbpq-relative-base-loss-v1/comparison.json` 和同目录的 `diagnostics-cal-v1/`。

8-bit 相对 `base_loss` 组完成 4000 步，实际 7.884204 bits，SAFE-SVD 测试增幅 +0.000150%。原 MC 200 步组为 7.840010 bits、+3.086590%。两组实际位宽均低于 8-bit 的 7.95 下界。

## NS-PwC SBPQ 续跑、prior 扫描与位宽快照

原 MC likelihood、`prior_scale=1`、init8 的 3／4-bit 连续检查点结果如下。每列为实际平均位宽和测试 `base_loss` 相对 FP 增幅。

| 累计步数 | 3-bit | 4-bit | 量化 Slurm 作业 |
| ---: | ---: | ---: | --- |
| 200 | 4.517717／+28.597526% | 4.772799／+22.073596% | `8761909_0`、`8761909_9` |
| 400 | 4.019915／+32.325329% | 4.403969／+22.426566% | `8795579` |
| 800 | 3.566904／+32.373741% | 4.125113／+25.929762% | `8831963` |
| 2000 | 3.113952／+36.842001% | 3.975199／+26.622036% | `8876851` |
| 4000 | 2.985459／+39.905289% | — | `8892058_0` |

200–2000 步的配对结果分别保存于 `results/NS-PwC/isambard-sbpq-steps{400,800,2000}-resume-v1/comparison.json`。4000 步组的测试条目也纳入了上节精度项对照。

- 3／4-bit prior 扫描的粗扫 `8831964`、细化 `8831966` 和批量评估 `8873478` 已完成。逐点实际位宽及测试损失在 `results/NS-PwC/isambard-sbpq-prior-scale-v1/evaluation.json`。
- `target_bits=2`、`prior_scale=2048` 的 2000 步快照训练 `8873953_0` 与评估 `8873954` 已完成。8、7、6、5、4、3-bit 候选的来源步数、插值、实际位宽和测试损失在 `results/NS-PwC/isambard-sbpq-bit-snapshots-v1/snapshot-evaluation.json`。

## 2026-11-24 正式实验提交记录

2026-11-24 00:18（北京时间）提交 [3／4／8-bit 正式实验](PoseidonFormalMatrix.md)。三个数据集各有 27 组，共 81 组，含 4 组已完成的 NS-PwC 产物。PPQ、BRECQ、SBPQ 分别新提交 24、26、27 个量化任务，Slurm 数组为 `8761907`、`8761908`、`8761909`。NS-PwC 2-bit PPQ 补扫为 `8761910_0`，三个数据集的批量评估为 `8761911`。

00:18:58 复查，正式量化 16 项运行、61 项等待数组并发名额。2-bit 补扫首点已进入逐层优化，3 个评估任务等待正式量化数组结束。

## CE-RM、Wave-Gauss PPQ 补扫与 SBPQ 初始位宽对照

2026-11-24 11:01（北京时间）提交。全轮使用 `1-default`，训练 seed 1，校准选取固定前 16 条训练轨迹。新结果写入 `results/<数据集>/isambard-1seed-tuning-v1/`。

### PPQ gamma 补扫

沿用各数据集正式量化配方，只改变 gamma。每组以该数据集的三个 `1-default` PPQ 正式模型为已知响应点，在对数尺度内补点，每个目标最多新增 5 个候选，命中 `[目标位宽 − 0.1, 目标位宽]` 即结束。按实际平均位宽选参。

| 数据集 | 目标 bits | 已有 gamma 和实测位宽 | 首个新 gamma | Slurm 任务 |
| --- | ---: | --- | --- | --- |
| CE-RM | 3 | `2.3656939e-3` → 3.146405 | `4e-3` | `8783983_0` |
| CE-RM | 4 | `3.3782515e-4` → 4.221670 | `5.5239749e-4` | `8783983_1` |
| CE-RM | 8 | `1.1759174e-7` → 7.480676 | `8e-8` | `8783983_2` |
| Wave-Gauss | 3 | `2.3656939e-3` → 3.464044 | `7e-3` | `8783983_3` |
| Wave-Gauss | 4 | `3.3782515e-4` → 4.710097 | `1.1074086e-3` | `8783983_4` |
| Wave-Gauss | 8 | `1.1759174e-7` → 8.365150 | `5.7814909e-7` | `8783983_5` |

候选保存在新结果目录的 `ppq/bit<B>/gamma-<值>/`，每组结束时在 `ppq/bit<B>/summary.json` 记录已完成点和命中 gamma。日志为 `logs/Poseidon-PPQ-refine-8783983_<task>.out`。

### SBPQ 初始位宽对照

以原来的 `init_bits=8` 的正式模型为对照。新任务将 `target_bits=3` 的初始化设为 3，将 `target_bits=4` 的初始化设为 4。预检逐项对照已完成模型配置，只有 `init_bits` 不同。两组都沿用原有 batch 32、200 步、`likelihood_scale=0.0625` 和各数据集的 Sobolev 阶数。

| 数据集 | `target_bits=3, init_bits=3` | `target_bits=4, init_bits=4` |
| --- | --- | --- |
| NS-PwC | `8783984_0` | `8783984_1` |
| CE-RM | `8783984_2` | `8783984_3` |
| Wave-Gauss | `8783984_4` | `8783984_5` |

SBPQ 日志为 `logs/Poseidon-SBPQ-init-8783984_<task>.out`。评估数组 `8783985` 在两组量化数组退出后运行，在各数据集的统一 `result.json` 评估已导出的 SBPQ 新旧对照和 PPQ 命中模型。提交回执为 `logs/poseidon-isambard-1seed-tuning-v1-jobs.tsv`。

## 3／4／8-bit 正式实验历史快照

2026-11-24 10:12–10:13（北京时间）复查。81 组正式量化已完成 61 组，含 4 组复用。Slurm 状态与产物一致，已完成的模型均有 `run_state.json`、`compressed_model.pt` 和 `metadata.json`。

| 方法 | Slurm 数组 | 完成（含复用） | 运行 | 排队 |
| --- | --- | ---: | ---: | ---: |
| PPQ | `8761907` | 27／27（3 复用） | 0 | 0 |
| BRECQ | `8761908` | 7／27（1 复用） | 6 | 14 |
| SBPQ | `8761909` | 27／27 | 0 | 0 |

BRECQ 已完成的模型按数据集计，NS-PwC 3／9、CE-RM 2／9、Wave-Gauss 2／9。新完成任务为 `8761908_0` 至 `8761908_5`，`_6` 至 `_11` 正在运行，其余等待数组并发名额。

### PPQ 实际平均位宽

取最终 `metadata.json` 的 `quantization.avg_weight_bits`。3、4、8-bit 分别沿用 gamma `2.3656939e-3`、`3.3782515e-4`、`1.1759174e-7`。达标区间为 `[目标位宽 − 0.1, 目标位宽]`。

| 数据集 | 目标 bits | `1-default` | `7-7` | `42-42` | 达标 |
| --- | ---: | ---: | ---: | ---: | ---: |
| NS-PwC | 3 | 2.935658 | 2.924173 | 2.921791 | 3／3 |
| NS-PwC | 4 | 3.949471 | 3.921302 | 3.917544 | 3／3 |
| NS-PwC | 8 | 7.954565 | 7.880312 | 7.863187 | 1／3 |
| CE-RM | 3 | 3.146405 | 3.146707 | 3.146960 | 0／3 |
| CE-RM | 4 | 4.221670 | 4.222157 | 4.223115 | 0／3 |
| CE-RM | 8 | 7.480676 | 7.485903 | 7.489800 | 0／3 |
| Wave-Gauss | 3 | 3.464044 | 3.435865 | 3.445679 | 0／3 |
| Wave-Gauss | 4 | 4.710097 | 4.650656 | 4.670529 | 0／3 |
| Wave-Gauss | 8 | 8.365150 | 8.272796 | 8.324768 | 0／3 |

NS-PwC 共 7／9 达标，8-bit 的 `7-7` 与 `42-42` 低于 7.9 bits。CE-RM 的 3、4-bit 均高于目标，8-bit 均低于 7.9 bits。Wave-Gauss 的九组均高于各自目标。

### 批量评估

数组 `8761911` 的三个任务均在等待 BRECQ 数组 `8761908` 结束。PPQ 和 SBPQ 的作业依赖已满足。本轮尚未产生新评估条目。

| 数据集 | 已完成量化 | 统一评估中已核对的正式模型 | 评估文件状态 |
| --- | ---: | ---: | --- |
| NS-PwC | 21／27 | 4／27 | 已有原模型基线，正式矩阵匹配 3 个 PPQ 和 1 个 BRECQ 的历史结果 |
| CE-RM | 20／27 | 0／27 | 尚未生成 `results/CE-RM/result.json` |
| Wave-Gauss | 20／27 | 0／27 | 尚未生成 `results/Wave-Gauss/result.json` |

NS-PwC 的 `results/NS-PwC/result.json` 含 9 个历史压缩模型。上表按评估协议和产物身份核对，只计入正式矩阵的四个复用模型。

### NS-PwC PPQ 2-bit 补扫

`8761910_0` 成功完成四个新增点，日志返回 `matched: null`。累计 37 个已完成候选，尚无模型进入 [1.9, 2.0] bits。最低点是 `gamma=1e6`，实际 2.397462801 bits。

| Gamma | 实际平均位宽 |
| ---: | ---: |
| `1e2` | 2.397478413 |
| `1e3` | 2.397464382 |
| `1e4` | 2.397462967 |
| `1e5` | 2.397462816 |
| `1e6` | 2.397462801 |

首行是上一轮的参照点。gamma 从 100 增至 1e6，实际平均位宽仅下降约 0.000016 bits。

## NS-PwC 初轮（2026-11-23）

2026-11-23 11:28（北京时间）已向 Slurm 提交 NS-PwC PPQ 粗扫、PPQ 补点、SBPQ batch 64 和批量评估。设置与评估协议见 [PoseidonExpSetting.md](PoseidonExpSetting.md)。

11:30 复查确认首批 6 个 PPQ 候选已进入逐层缓存与优化，SBPQ batch 64 已进入敏感度计算。其余 18 个粗扫候选受数组并发限制排队，补点和评估等待依赖。

2026-11-23 14:27（北京时间）复查，PPQ 粗扫 24 项中已完成 12 项，另有 6 项运行、6 项排队，运行中的候选完成 299–367／533 层。已实测 `gamma=1e-7` 得到 8.176438 bits、`1.5e-7` 得到 7.609863 bits，夹住 8-bit 目标区间，当前四个目标均未选定。SBPQ batch 64 已完成并保存模型。补点和批量评估仍在等待依赖，尚无统一评估结果。

2026-11-23 23:57（北京时间）核验，24 个 PPQ 粗扫和四个目标的补点作业均退出成功，共得到 32 个新候选和 1 个历史锚点。3、4、8 bits 已达标，2 bits 在计划的四次补点后仍未命中。统一评估已完成，`results/NS-PwC/result.json` 保存了同一 FP 基线和 9 个压缩模型的结果。

### 已提交作业

| 作业 | Slurm ID | 最终状态 | 启动脚本 | 日志 |
| --- | --- | --- | --- | --- |
| PPQ gamma 粗扫 | 8745392 | 24/24 完成 | `launch_scripts/poseidon/PPQ_NSPwC_sweep.sh` | `logs/PPQ-NS-PwC-grid-8745392_<task>.out` |
| SBPQ batch 64 | 8745393 | 已完成，保存模型和元数据 | `launch_scripts/poseidon/SBPQ_NSPwC_batch64.sh` | `logs/SBPQ-NS-PwC-b64-8745393.out` |
| PPQ 目标位宽补点 | 8745394 | 4/4 作业结束，3 个目标达标 | `launch_scripts/poseidon/PPQ_NSPwC_refine.sh` | `logs/PPQ-NS-PwC-refine-8745394_<task>.out` |
| SAFE-SVD 批量评估 | 8745395 | 已完成，51 分 53 秒，FP 基线与 9 个压缩模型 | `launch_scripts/poseidon/EVAL_NSPwC_batch.sh` | `logs/EVAL-NS-PwC-batch-8745395.out` |

补点与评估使用 `afterany` 依赖，可以利用成功完成的候选，即使同组有任务失败。提交回执在 `logs/poseidon-isambard-nspwc-20261123-jobs.tsv`。查状态可执行 `squeue -j 8745392,8745393,8745394,8745395`，已离队作业用 `sacct -j 8745392,8745393,8745394,8745395`。

### PPQ 目标位宽

各候选保存于 `results/NS-PwC/ppq-layerwise-traj16-ft10-b32-sweep/gamma-<值>/`。原 `gamma=1e-6` 的 5.889101705 bits 数据点参与选参。状态以 `run_state.json`、最终模型和 `metadata.json` 为准。完整响应曲线可随时用 `python scripts/isambard_nspwc_ppq_sweep.py report` 查看。

| 目标 bits | 达标区间 | 选定 gamma | 实际平均位宽 | 统一测试 `base_loss` |
| ---: | --- | --- | ---: | ---: |
| 2 | [1.9, 2.0] | 未匹配 | 最低 2.397478413（gamma `100`） | — |
| 3 | [2.9, 3.0] | `2.3656939e-3` | 2.935657507 | 0.0238910280 |
| 4 | [3.9, 4.0] | `3.3782515e-4` | 3.949470538 | 0.0128705883 |
| 8 | [7.9, 8.0] | `1.1759174e-7` | 7.954565285 | 0.0037704324 |

2-bit 补点的 gamma 依次为 `0.1`、`1`、`10`、`100`，实际平均位宽为 2.413217、2.399026、2.397619、2.397478 bits。本轮观测表明增大 gamma 的收益在约 2.3975 bits 附近趋缓。选中的三个模型已纳入统一评估，PPQ 扫描目录内的 `sweep-summary.json` 记录了选参结果。

### SBPQ batch 对比

| 实验 | Batch／步数 | 优化样本数 | 量化总耗时 | 峰值显存（分配／预留） | 实际平均位宽 |
| --- | --- | ---: | --- | --- | ---: |
| `sbpq-traj16-ft10-steps200` | 32／200 | 6,400 | 49 分 08 秒 | 24.94／25.94 GiB | 7.840136 |
| `sbpq-traj16-ft10-b64-steps103` | 64／103 | 6,400 | 26 分 28 秒 | 46.49／47.87 GiB | 8.122477 |

两组共用同一个 SAFE-SVD `ongt` 测试协议，`final_time=20`，55,440 个样本。推理 batch 为 256，物理指标 batch 为 10，共同 FP `base_loss=0.002329166513`。评估文件为 `results/NS-PwC/result.json`，profile ID 为 `ebea9b16915799168380b7c0d5d519ec637c9e79d9b887c840981d4b1be31ed0`。

| 测试指标 | steps200（batch 32） | batch 64／steps103 | batch 64 相对 steps200 |
| --- | ---: | ---: | ---: |
| `base_loss`（括号为相对 FP 的增幅） | 0.0023845383（+2.3773%） | 0.0024093920（+3.4444%） | +1.04% |
| `rel_continuity` | 0.008381661 | 0.008344403 | −0.44% |
| `rel_h1_error` | 0.020055045 | 0.020034024 | −0.10% |
| `rel_sobolev_012` | 0.065153214 | 0.064777222 | −0.58% |
| `rel_sobolev_0` | 0.001850165 | 0.001867257 | +0.92% |

batch 64 的量化全程少 22 分 40 秒，峰值显存分配从 24.94 升至 46.49 GiB。`base_loss` 更高，部分物理指标略低。实际平均位宽从 7.8401 升至 8.1225 bits，超过 8-bit 上限。

### 历史模型与统一评估

历史结果保留在各自实验目录。PPQ、BRECQ 的旧评估与 SBPQ 的旧评估使用了不同的 FP 基线数值，正式对比采用本轮的统一评估文件。

| 目录（相对于 `results/NS-PwC/`） | 已保存的平均位宽 | 历史评估 |
| --- | ---: | --- |
| `ppq-traj16-ft10` | 5.889102 | `result.json` |
| `brecq-traj16-ft10` | 8.000000 | `result.json` |
| `sbpq-traj16-ft10` | 8.204547 | `test.json` |
| `sbpq-traj16-ft10-default` | 7.844169 | `test.json` |
| `sbpq-traj16-ft10-steps200` | 7.840136 | `test.json` |

统一评估的原模型指标和 9 个压缩模型结果已写入 `results/NS-PwC/result.json`。同一协议已登记的模型及原模型指标可复用，修改产物或评估条件会触发相应重评。
