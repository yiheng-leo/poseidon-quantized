# Isambard Poseidon 3／4／8-bit 实验清单

2026-11-24 00:18（北京时间）提交。81 组正式配置，其中 77 组新提交，4 组复用已完成量化。

## 完成情况

2026-11-28 18:08（北京时间）核查。三个量化数组的 77 个新任务及 SAFE-SVD 评估数组 `8761911` 的三个任务均已成功退出。按正式计划核对了 81 个产物及其评估身份。

| 数据集 | 量化已完成 | 同协议已有评估 | 匹配当前评估源码哈希的条目 |
| --- | ---: | ---: | --- |
| NS-PwC | 27／27 | 27／27 | 10／27（PPQ 9、SBPQ 1） |
| CE-RM | 27／27 | 27／27 | 9／27（PPQ 9） |
| Wave-Gauss | 27／27 | 27／27 | 9／27（PPQ 9） |

「同协议已有评估」统计各 SAFE-SVD `test/ongt` profile 中与现存模型权重和元数据身份相符的结果。源码哈希随评估实现版本变化，各 profile 保存在原数据集的 `result.json` 中。PPQ 达标选点、对应耗时和新增 SBPQ 对照见 [Isambard 实验进度](PoseidonExperiments.md)。

## 训练与校准配对

| 列 | 训练 seed | 校准轨迹 |
| --- | ---: | --- |
| `1-default` | 1 | 固定前 16 条训练轨迹，`random_calibration=n` |
| `7-7` | 7 | `random_calibration=y`，`calibration_seed=7` |
| `42-42` | 42 | `random_calibration=y`，`calibration_seed=42` |

各组使用对应的 Poseidon-L checkpoint、16 条轨迹、校准 `final_time=10`、`time_back=0`、batch 32、workers 0、激活 32-bit。预检确认每组有 1,056 个校准样本和 33 个 batch。

- PPQ layerwise 使用 init8、MC10、每层 5 epochs、学习率 `9.1e-4`、`eta=1e-6`、`percentile=1e-4`，每 1,000 步保存。gamma 来自 NS-PwC 的 `1-default` 扫描。CE-RM、Wave-Gauss 和其余 seed 沿用相同 gamma，实际平均位宽以各自导出结果为准。
- BRECQ 使用指定位宽、重构 batch 128、每块 5,000 次重构更新、重构学习率 `1e-3`，每 1,000 步保存。
- SBPQ 使用 steps200 配方，init8、MC10、学习率 `3.75e-5`、`likelihood_scale=0.0625`，每 100 步保存。Sobolev 阶数为 NS-PwC 2、CE-RM 1、Wave-Gauss 1。

## 正式量化清单

单元格为 Slurm 数组任务 ID，或标记已完成产物的复用。

| 数据集 | 方法 | 目标 bits | PPQ gamma | `1-default` | `7-7` | `42-42` |
| --- | --- | ---: | --- | --- | --- | --- |
| NS-PwC | PPQ | 3 | `2.3656939e-3` | 复用 | `8761907_2` | `8761907_5` |
| NS-PwC | PPQ | 4 | `3.3782515e-4` | 复用 | `8761907_10` | `8761907_13` |
| NS-PwC | PPQ | 8 | `1.1759174e-7` | 复用 | `8761907_18` | `8761907_21` |
| NS-PwC | BRECQ | 3 | — | `8761908_0` | `8761908_3` | `8761908_6` |
| NS-PwC | BRECQ | 4 | — | `8761908_9` | `8761908_12` | `8761908_15` |
| NS-PwC | BRECQ | 8 | — | 复用 | `8761908_20` | `8761908_23` |
| NS-PwC | SBPQ | 3 | — | `8761909_0` | `8761909_3` | `8761909_6` |
| NS-PwC | SBPQ | 4 | — | `8761909_9` | `8761909_12` | `8761909_15` |
| NS-PwC | SBPQ | 8 | — | `8761909_18` | `8761909_21` | `8761909_24` |
| CE-RM | PPQ | 3 | `2.3656939e-3` | `8761907_0` | `8761907_3` | `8761907_6` |
| CE-RM | PPQ | 4 | `3.3782515e-4` | `8761907_8` | `8761907_11` | `8761907_14` |
| CE-RM | PPQ | 8 | `1.1759174e-7` | `8761907_16` | `8761907_19` | `8761907_22` |
| CE-RM | BRECQ | 3 | — | `8761908_1` | `8761908_4` | `8761908_7` |
| CE-RM | BRECQ | 4 | — | `8761908_10` | `8761908_13` | `8761908_16` |
| CE-RM | BRECQ | 8 | — | `8761908_18` | `8761908_21` | `8761908_24` |
| CE-RM | SBPQ | 3 | — | `8761909_1` | `8761909_4` | `8761909_7` |
| CE-RM | SBPQ | 4 | — | `8761909_10` | `8761909_13` | `8761909_16` |
| CE-RM | SBPQ | 8 | — | `8761909_19` | `8761909_22` | `8761909_25` |
| Wave-Gauss | PPQ | 3 | `2.3656939e-3` | `8761907_1` | `8761907_4` | `8761907_7` |
| Wave-Gauss | PPQ | 4 | `3.3782515e-4` | `8761907_9` | `8761907_12` | `8761907_15` |
| Wave-Gauss | PPQ | 8 | `1.1759174e-7` | `8761907_17` | `8761907_20` | `8761907_23` |
| Wave-Gauss | BRECQ | 3 | — | `8761908_2` | `8761908_5` | `8761908_8` |
| Wave-Gauss | BRECQ | 4 | — | `8761908_11` | `8761908_14` | `8761908_17` |
| Wave-Gauss | BRECQ | 8 | — | `8761908_19` | `8761908_22` | `8761908_25` |
| Wave-Gauss | SBPQ | 3 | — | `8761909_2` | `8761909_5` | `8761909_8` |
| Wave-Gauss | SBPQ | 4 | — | `8761909_11` | `8761909_14` | `8761909_17` |
| Wave-Gauss | SBPQ | 8 | — | `8761909_20` | `8761909_23` | `8761909_26` |

复用的模型为 `results/NS-PwC/ppq-layerwise-traj16-ft10-b32-sweep/gamma-<gamma>/` 下的三个命中点，以及 `results/NS-PwC/brecq-traj16-ft10/`。三个 PPQ 模型的实际平均位宽依次为 2.935658、3.949471、7.954565 bits。PPQ 扫描使用 `target_bits=8` 作为标签，复用时核对了其余生效参数与正式配置完全一致。新量化结果位于 `results/<数据集>/isambard-3seed-v1/<方法>-traj16-ft10-bit<B>-<default|seed7|seed42>/`。

## 作业与评估

| 阶段 | Slurm ID | 任务数 | 日志 |
| --- | --- | ---: | --- |
| PPQ 正式量化 | `8761907` | 24 | `logs/Poseidon-quant-matrix-8761907_<task>.out` |
| BRECQ 正式量化 | `8761908` | 26 | `logs/Poseidon-quant-matrix-8761908_<task>.out` |
| SBPQ 正式量化 | `8761909` | 27 | `logs/Poseidon-quant-matrix-8761909_<task>.out` |
| NS-PwC PPQ 2-bit 补扫 | `8761910_0` | 1 | `logs/PPQ-NS-PwC-refine-8761910_0.out` |
| SAFE-SVD 批量评估 | `8761911` | 3 | `logs/Poseidon-eval-matrix-8761911_<task>.out` |

评估数组任务 0／1／2 分别对应 NS-PwC、CE-RM、Wave-Gauss，等待三个正式量化数组结束，评估当时已完成的模型。使用相同的 SAFE-SVD、test、`ongt`、推理 batch 256、物理指标 batch 10。测试 `final_time` 为 20／20／15。各数据集的原模型基线及压缩模型结果写入 `results/<数据集>/result.json`。同一评估配置中已有的原模型基线和对应模型结果自动复用。

2-bit 补扫只对 NS-PwC 的 `1-default` 运行，沿用既有 PPQ 设置和 [1.9, 2.0] bits 达标区间。由已完成的 `gamma=100` 起向外扩展，首先跑 `1e3`。若位宽持续高于目标，最多继续到 `1e4`、`1e5`、`1e6`。此前最接近的是 `gamma=100` 的 2.397478 bits。补扫产物写入既有 NS-PwC gamma 扫描目录，可用 `python scripts/isambard_nspwc_ppq_sweep.py report` 查结果。

Isambard 上 `logs/poseidon-isambard-3seed-v1-plan.json` 保存每项的完整命令参数和产物路径，`logs/poseidon-isambard-3seed-v1-jobs.tsv` 保存提交回执。各阵列的并发上限为 PPQ 6、BRECQ 6、SBPQ 4，评估 3。
