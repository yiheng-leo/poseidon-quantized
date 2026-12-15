# Isambard Agent 指南

用 [连接说明](IsambardConnection.md) 的双跳命令从本机进入项目。路径依次是 `ssh canada`、`cd MyHome`、`ssh u6abp.aip2.isambard`、`cd cjhome/poseidon-quantized`。以 `hostname` 和 `pwd -P` 核对当前主机与仓库。

## 实验资料

- [实验进度](PoseidonExperiments.md) 记录 Isambard 作业 ID、依赖、日志和产物路径。
- [实验设置](PoseidonExpSetting.md) 记录训练配方、PPQ 目标位宽和统一评估协议。
- [3／4／8-bit 实验清单](PoseidonFormalMatrix.md) 把原正式矩阵的配置映射到 Slurm 任务或复用模型，提交回执在 `logs/poseidon-isambard-3seed-v1-jobs.tsv`。
- Poseidon、VICON、MPP 的当前覆盖见[交接摘要](PoseidonExperiments.md#2026-12-15-交接摘要)。VICON / MPP 的 60 项调参、121 项机制对照和 6 项组合实验分别登记，读[方法与逐档结果](SBPQTransferTuning.md)可定位计划、作业和实际位宽。
- 原版 SBPQ `7-7`、`42-42` 的有效参数、启动脚本和提交回执在 Isambard 的 `logs/poseidon-isambard-sbpq-3seed-budget-v1/`。其中 `plan.json` 含逐项参数、输出目录、参考模型、校准指纹及评估 profile，`jobs.tsv` 含 Slurm ID 和依赖。
- 仓库根目录的 `PoseidonExperiments.md` 和 `PoseidonExpSetting.md` 记录 UCL 实验。Isambard 使用本目录的两份文档。
- GitHub 的 `ritchie` 分支同步源码、脚本和文档。模型、数据、输出、Slurm 日志及 MPP 独立工作树保存在服务器本地。
- 交接默认只读。已有结果可通过 `sacct`、计划、模型元数据和评估 JSON 复核。训练、提交或重跑作业须由用户明确要求。

## 核对作业

在 Isambard 项目根目录查当前用户的队列。对已经离队的作业使用 `sacct`，并核对最终产物。

```bash
squeue -u "$(id -un)" -o '%i %j %t %M %l %R'
cat logs/poseidon-isambard-nspwc-20261123-jobs.tsv
sacct -j 8745392,8745393,8745394,8745395 \
  --format=JobID,JobName,State,Elapsed,ExitCode
```

实际 ID 从最新进度文档或提交回执读取。对数组按元素统计完成、运行、等待、失败。 `PD (Dependency)` 等上游作业结束，`PD (JobArrayTaskLimit)` 等并发名额。只查状态时使用只读命令。继续训练或重新提交前先核对原任务、checkpoint 和输出目录。

## 启动实验

在 Isambard 项目根目录执行 `source "$HOME/miniconda3/bin/activate" quant`。先读进度文档及对应 `plan.json`，按数据集、方法、目标位宽和 seed 配对定位参考行。核对当前队列、模型与数据路径、实际 CLI 参数及输出目录。用新一轮的独立输出目录保存新配置，并保留计划和回执。

| 方法 | 训练入口 | 配置来源 |
| --- | --- | --- |
| SBPQ | `python -u -m SBPQ.sbpq` | `configs/sbpq/default.json` 加上对应参考行的 `argv` |
| PPQ layerwise | `python -u -m PPQ.ppq --variant layerwise` | `configs/ppq/layerwise.json` 及所选 gamma，逐项见正式矩阵或补扫产物 |
| BRECQ | `python -u -m BRECQ.brecq` | `configs/brecq/default.json` 加上正式矩阵的对应参数 |

可参考最新 SBPQ 轮次的 `launch.py`、`train.sh` 和 `evaluate.sh`。实际提交使用 `sbatch --parsable`，本轮参数为 `--account=brics.u6abp --partition=workq --qos=normal --nodes=1 --gpus=1`。按计划行索引设置数组范围，训练与评估脚本的轮次目录应指向本轮计划。量化数组和评估的 Slurm ID 写入 `jobs.tsv`，评估按数据集用 `--dependency=afterok:<训练数组 ID>`。提交后用 `squeue -r` 核对数组元素和依赖。

SBPQ `7-7`、`42-42` 使用对应的训练和随机校准 seed。NS-PwC 使用 `likelihood_scale=0.0625`，CE-RM 和 Wave-Gauss 使用各自 `1-default` 的固定定标系数。自动定标选项 `--likelihood_scale nspwc_fp_base_loss` 对应固定前 16 条轨迹的锚点协议。若从检查点延长预算，用新的输出目录，并核对除累计 `total_steps` 外的训练配置一致。见 [耗时与续跑](../costs_and_resume.md)。

SAFE-SVD 批量评估使用 `python -m evaluation.evaluate --models ...`，协议为 `test/ongt`、推理 batch 256、物理指标 batch 10、workers 0。NS-PwC、CE-RM、Wave-Gauss 的测试 ft 分别为 20、20、15。核对现有 `results/<数据集>/result.json` 的 profile 后复用 FP 基线。

## 核对成果

| 目标 | 实际依据 |
| --- | --- |
| PPQ 扫描 | `results/NS-PwC/ppq-layerwise-traj16-ft10-b32-sweep/gamma-*/`。运行中的层数读 `history.json` 中完成最后一轮的层，最终位宽读 `metadata.json` 的 `quantization.avg_weight_bits` |
| PPQ 选参 | `python3 scripts/isambard_nspwc_ppq_sweep.py report` 汇总已完成点和各目标匹配。 `sweep-summary.json` 是批量评估启动时保存的快照 |
| SBPQ batch 64 | `results/NS-PwC/sbpq-traj16-ft10-b64-steps103/`。用 `costs.json` 的累计计数和 Slurm 日志核对敏感度、优化步数及最终成本 |
| SBPQ 新 seed | `results/<数据集>/isambard-sbpq-3seed-budget-v1/`。读 `run_state.json`、`metadata.json` 和 `costs.json`，以 Slurm 日志核对运行中的阶段位宽 |
| 统一评估 | `results/<数据集>/result.json` 的 `protocols` 保存评估参数、FP 基线及压缩模型指标。按 profile 和模型产物身份核对，再读 `result.metrics.base_loss.change_percent` |

量化完成需检查 `run_state.json` 为 `completed`，并确认 `compressed_model.pt` 和 `metadata.json` 存在。正在优化时，日志里的平均位宽仅是阶段值。耗时用 `costs.json` 的 `cumulative.wall_seconds`，显存用 `gpu_peak_allocated_bytes` 和 `gpu_peak_reserved_bytes`，按 `2**30` 换算 GiB。对续跑或失败的任务注明累计耗时与各会话状态。

报告时写清核查时间、每组的完成数和当前阶段。已有最终结果时，附上 gamma、实际位宽、模型路径和评估协议。更新 Isambard 的 [实验进度](PoseidonExperiments.md) 时保留历史快照和原始产物。
