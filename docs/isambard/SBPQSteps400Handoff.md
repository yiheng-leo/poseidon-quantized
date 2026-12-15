# 交接 prompt · Isambard NS-PwC SBPQ 400 步对照

请接手 Poseidon 量化实验。当前优先级是跟踪 Isambard 上两组 NS-PwC SBPQ 400 步任务和统一评估，完成后汇报各目标位宽的 200 步与 400 步对比。

## 连接与作业

从本机执行以下命令。Isambard 的项目路径为 `/lus/lfs1aip2/projects/u6abp/ritchie_workspace/poseidon-quantized`，分支是 `ritchie`。

```bash
ssh -o BatchMode=yes canada 'bash -s' <<'UCL'
set -e
cd MyHome
ssh -o BatchMode=yes u6abp.aip2.isambard 'bash -s' <<'ISA'
set -e
cd cjhome/poseidon-quantized
squeue -r -j 8795058,8795059,8761908,8761911
sacct -j 8795058,8795059 -X --format=JobID,State,ExitCode,Elapsed
ISA
UCL
```

服务器 Python 环境用 `source "$HOME/miniconda3/bin/activate" quant`。2026-11-24 18:00（北京时间）提交了以下作业。

| 作业 | Slurm ID | 日志 |
| --- | --- | --- |
| NS-PwC SBPQ 3-bit、400 步 | `8795058_0` | `logs/Poseidon-SBPQ-steps400-8795058_0.out` |
| NS-PwC SBPQ 4-bit、400 步 | `8795058_1` | `logs/Poseidon-SBPQ-steps400-8795058_1.out` |
| 200／400 步配对评估 | `8795059` | `logs/Poseidon-SBPQ-steps400-eval-8795059.out` |

量化均为 `1-default`，训练 seed 1、固定前 16 条轨迹、校准 ft10、batch 32、`init_bits=8`、MC10、学习率 `3.75e-5`、`likelihood_scale=0.0625`、Sobolev order 2。预检逐项比较了两组新旧有效配置，只有 `total_steps` 从 200 改到 400。完整命令、对照路径与有效参数在 `logs/poseidon-isambard-sbpq-steps400-v1-plan.json`。提交回执在同目录的 `poseidon-isambard-sbpq-steps400-v1-jobs.tsv`。

18:01 复查，两条量化任务均已运行，产物目录里的 `experiment.json` 均与计划一致，评估等待依赖。

## 完成后的核验与报告

1. 检查两个量化任务的 `run_state.json` 为 `completed`，并核对 `compressed_model.pt`、`metadata.json` 和 `settings.total_steps=400`。新产物在 `results/NS-PwC/isambard-sbpq-steps400-v1/`，200 步对照在 `results/NS-PwC/isambard-3seed-v1/`。
2. 评估 `8795059` 使用 `afterok:8795058`，在两组量化成功后运行。统一协议为 SAFE-SVD、test、`ongt`、测试 ft20、推理 batch 256、物理指标 batch 10。四个模型都写到同一评估 profile 的 `results/NS-PwC/result.json`，同 profile 已有的 FP 基线和模型结果会复用。
3. 读取自动生成的 `results/NS-PwC/isambard-sbpq-steps400-v1/comparison.json`，核对有 3 和 4 两组、每组都有 200 与 400 步结果。按目标位宽汇报两版实际平均位宽、位宽差、相对 FP 的 `base_loss` 变化百分比及两版之间的百分点差。沿用位宽匹配区间 `[B−0.1, B]`。可用 `history.json` 的末段 `average_bits` 判断 400 步时是否仍在下降。
4. 若作业异常退出，先用 `sacct`、日志及现有 checkpoint 定位具体失败步骤。若评估尚待依赖或未完成，注明当前阶段和已经核验的产物。

两个 200 步对照的已核验数值如下。

| 目标 | 实际平均位宽 | `base_loss` 相对 FP |
| ---: | ---: | ---: |
| 3 | 4.517717 | +28.597526% |
| 4 | 4.772799 | +22.073596% |

## 之前的实验进度与决策

- 用户决定本轮固定 `init_bits=8`，先测试增加步数。此前 `8783984` 将初始化设为 3／4，实际位宽普遍更接近目标。NS-PwC 的 3／4-bit 新初始化组实际为 2.956911／3.934733 bits，`base_loss` 相对 FP 增幅为 +4423.09%／+1372.14%。CE-RM 两组对应 +3.45%／−0.18%，Wave-Gauss 为 +274.13%／+74.00%。解读初始化对照时，把 loss 和实际位宽一起报告。
- 正式矩阵 `8761907` PPQ、`8761908` BRECQ、`8761909` SBPQ 各 27 组（含已登记复用）。截至 17:59，PPQ 和 SBPQ 各 27/27，BRECQ 19/27，合计 73/81。正式批量评估 `8761911` 等待 BRECQ。按 Slurm 和正式 manifest 刷新状态。
- 单 seed PPQ 补扫 `8783983` 的六个目标都达标，配套批量评估 `8783985` 已完成。CE-RM 的 3／4／8-bit gamma 为 `4e-3`、`5.0065638e-4`、`8.6406687e-8`；Wave-Gauss 为 `1.4342912e-2`、`9.9917361e-4`、`1.5429273e-7`。候选和最终选点见各数据集 `results/<数据集>/isambard-1seed-tuning-v1/ppq/bit<B>/summary.json`。
- NS-PwC 的 Isambard PPQ 2-bit 补扫 `8761910_0` 已完成，固定 init8 的最低点为 `gamma=1e6`、2.397463 bits。UCL 上独立的 PPQ 低位宽初始化 sweep 见仓库根目录 `PoseidonExperiments.md` 第 5.5 节。
- 作业追踪可读 [Isambard 实验进度](PoseidonExperiments.md)、[正式实验清单](PoseidonFormalMatrix.md) 和 [Isambard Agent 指南](IsambardAgent.md)。最后报告核查时间、结果百分比及仍在运行的任务。
