# SBPQ / BRECQ / PPQ：实验目录、资源成本与断点

适用于 ritchie 的正式入口 `SBPQ.sbpq`、`BRECQ.brecq` 和 `PPQ.ppq`（global/layerwise）。
量化目标、校准轨迹选择和最终独立评估协议保持不变。

## Poseidon 自动目录命名

Poseidon 的 Uniform、SBPQ、BRECQ、PPQ（global/layerwise）不指定 `--save_path` 时，
按实验表格自动生成目录。例如：

```bash
python -u -m BRECQ.brecq --config configs/brecq/default.json \
  --model_path /path/to/checkpoint --data_path /path/to/down_streams \
  --traj_num 16 --final_time 10 --weight_bits 8 \
  --random_calibration n --batch_size 2 --seed 42 --DEV cuda
```

精确路径会在启动时打印：

```text
quantization_artifacts/NS-PwC/brecq-traj16-ft10-bit8-default/
```

通用格式为 `<method>-traj<N>-ft<T>-bit<B>-<calibration>`。
`random_calibration=n` 对应 `default`；`random_calibration=y` 对应 `seed<calibration_seed>`，
例如 `--calibration_seed 3` 对应 `seed3`。训练随机种子 `--seed` 不参与目录命名。
位宽使用配置值：SBPQ/PPQ 为 `target_bits`，Uniform/BRECQ 为 `weight_bits`；
评估 JSON 内的 `avg_weight_bits` 继续记录实际平均位宽。PPQ layerwise 的 method 为 `ppq-layerwise`。
三个数据集目录别名为 `NS-PwC`、`CE-RM`、`Wave-Gauss`。

显式 `--save_path` 是最终实验目录，不追加子目录。
`--output_root` 仍可指定自动命名目录的父目录；同时指定时以 `--save_path` 为准。
VICON 和其他方法保留原有路径规则。

独立评估不指定 `--output_path` 时，从模型旁的 `experiment.json` 或 `metadata.json`
读取校准配置，自动保存为 `quantization_evaluation/<数据集>/<同名实验>.json`。
例如 `quantization_evaluation/NS-PwC/brecq-traj16-ft10-bit8-default.json`。
这也支持历史长目录和直接传入 `compressed_model.pt`；显式 `--output_path` 优先。
原始 checkpoint 或没有实验配置的外部模型沿用原有输出行为。

`experiment.json` 保存完整有效 CLI 配置与完整 SHA256。指纹覆盖整个有效配置，包括没有写入目录名称的参数，
模型/数据路径规范化为绝对路径；JSON 顺序、配置文件位置和输出父目录不影响指纹。
`save_every`、`profile_interval`、resume、overwrite、keep_work_dir 是操作选项，不改变实验编号，
每次启动的操作选项会写入成本报告。目录已有不同配置会拒绝混用；已有相同实验须显式 resume 或 overwrite。

## 断点恢复

新实验可直接指定实际实验目录，模型、数据及超参数会从 experiment.json 恢复：

```bash
python -u -m BRECQ.brecq --resume /path/to/actual-brecq-experiment
python -u -m PPQ.ppq --resume /path/to/actual-ppq-experiment
python -u -m SBPQ.sbpq --resume /path/to/actual-sbpq-experiment
```

也可传实验目录中的主 checkpoint 文件。恢复继续使用原实验目录，不再次追加名字。
原目录恢复要求训练配置与 `experiment.json` 一致。可以更改保存间隔与采样间隔，例如
`--save_every 1000 --profile_interval 0.2`。

SBPQ 可以从达到原训练预算的 checkpoint 接跑，并把新实验写到指定的独立目录。
除增大累计 `total_steps` 外，训练配置须与源实验一致。以下命令从第 200 步接跑，
新增 200 次更新。新实验记录源 checkpoint，并复用其敏感度和范围缓存。

```bash
python -u -m SBPQ.sbpq --resume /path/to/steps200 --total_steps 400 --save_path /path/to/steps400
```

此后可用 `--resume /path/to/steps400` 恢复新实验。

Poseidon SBPQ 可用 `--snapshot_bits 8,7,6,5,4,3 --snapshots_per_bit 3` 保存途中候选。
每个 `[B−0.1,B]` 区间划分成指定数量的子区间，各记录一组逐通道步长。优先保存实际训练步，
单步跨过整个子区间时在相邻步的对数步长之间插值。来源步数及未达到的区间记录在
`bit-snapshots/manifest.json`。训练完成后执行
`python -m SBPQ.bit_snapshots /path/to/run`，用原始 FP 模型和保存的步长导出
`snapshot-models/` 下的独立模型。

Poseidon SBPQ 的 `--early_stop` 将 `--total_steps` 作为上限。每个监测窗口覆盖三个
完整校准循环。最近三个窗口的总训练目标中位数连续两次相对变化不超过 0.2%，
且实际平均位宽在 `[target_bits−0.05, target_bits+0.05]` 内时提前停止。
结束原因、实际步数、位宽是否达标和窗口统计记录在 `metadata.json` 的
`quantization.early_stopping` 中。达到步数上限时也导出当前模型，并记录实际达标情况。

`--precision_objective relative_base_loss` 在 Poseidon SBPQ 中用校准标签计算 ScOT
的监督损失。FP 分母是完整校准集按样本数加权的 ScOT loss。前向使用与导出一致的硬舍入，
步长反向使用直通估计。优化前，用初始步长逐批比较原 MC 保真项与新精度项的梯度范数，
取比值中位数定标。此模式下 `--likelihood_scale` 表示原 MC 保真项的参考权重，
定标系数和 FP 分母保存在 `sbpq_relative_base_loss_calibration.json`，恢复时复用。

Poseidon SBPQ 可用 `--likelihood_scale nspwc_fp_base_loss` 自动定标原 MC likelihood 的权重。
使用 `--traj_num 16 --random_calibration n --final_time 10 --time_back 0 --batch_size 32`。
缓存 FP 输出时同时计算校准标签上的 ScOT loss，按样本数平均得到当前数据集的 FP loss。
优化全程使用固定权重 `0.0625 × 0.0014613111235314245 / 当前数据集 FP loss`。
分子来自同协议的 NS-PwC FP 模型。定标记录写入 `sbpq_likelihood_scale_calibration.json`
和模型元数据，恢复时校验。请用独立的 `--save_path` 保存与手动权重的对照。

- SBPQ：保留步长、AdamW、完成步数、随机数状态；校验 FP、校准、clean outputs、ranges、Beta 参数和层顺序。
- PPQ：保留全部步长、当前 unit/epoch/batch、Adam、epoch 内未完成的 loss 累计量、history 和 RNG。
  layerwise 恢复跳过已完成层，并恢复当前层内部进度。
- BRECQ：每完成一层 MSE scales 初始化就保存进度；完成块的 quantizer 状态单独分片保存；
  主 checkpoint 保存当前块 alpha、Adam、iteration、温度/损失计数与 RNG。
  恢复跳过已完成 scales/块，继续当前块，不重做整个一小时初始化。

BRECQ 默认配置每 1000 次重构更新保存当前块，PPQ/SBPQ 默认每 100 次；`--save_every` 可覆盖。
PPQ/BRECQ 还会校验 PyTorch 版本、数值精度与方法源码指纹，避免不同实现静默拼接。
checkpoint 采用临时文件 + fsync + 原子替换；被打断的更新从最后一次完整保存的状态重放。
完成块分片通过 SHA256 验证，主 checkpoint 引用这些分片；请保留整个实验目录，不能只复制一个 BRECQ 主文件。

`work/` 下的校准/FP 输出及当前块 IO 缓存使用输入与内容校验，恢复时复用，缺失可验证地重建。
异常退出后保留，成功导出后默认清理；checkpoint 与已完成块分片仍保留。
若在准备阶段尚未产生主 checkpoint，新版实验目录的清单也支持继续准备。

旧 BRECQ/PPQ 运行没有保存这些状态，不能从旧 work-* 推出 optimizer 或已优化权重，也不会因更新代码而自动具有断点。
历史 SBPQ checkpoint 仍可按原目录恢复；缺少 experiment.json 时需要原命令参数或原 metadata.json。
新增的训练配置必须保持与旧断点一致。历史 SBPQ 的旧成本无法倒推，不会填造历史优化时间。

## 成本记录

每个实验独立生成 `costs.json`，运行时每 5 秒和每次 checkpoint 刷新，包含每次启动与累计统计。
完成后的 metadata.json 同时包含 costs_summary。命令行查看：

```bash
python -m quantization.costs /path/to/actual-experiment
python -m quantization.costs /path/to/actual-experiment --json
```

分阶段记录 calibration_loading、model_loading、identity_verification、calibration/FP cache、
range/scale 初始化、sensitivity、optimizer_setup、optimization、checkpoint_saving、materialization、artifact_saving、cache_cleanup 等。
实际阶段随方法不同而不同；纯 optimization 时间包含每步加载 batch、前后向和 optimizer 更新，
**排除准备和 checkpoint 写入**，嵌套阶段使用独占时间，不重复累计。

| 字段 | 定义 |
|---|---|
| wall_seconds | 阶段墙钟秒数；CUDA 阶段边界同步 |
| cpu_seconds | 采样累计的当前进程与可访问子进程 user+system CPU 秒数 |
| cpu_peak_rss_bytes | 当前进程和活跃子进程 RSS 之和的采样峰值 |
| cpu_peak_utilization_percent | CPU 时间/墙钟时间的采样峰值，单核 100%，多核可超过 100% |
| cpu_process_lifetime_peak_rss_bytes | OS 报告的父进程整个生命周期 RSS 峰值，排除子进程，不代表单阶段峰值 |
| gpu_peak_allocated_bytes | 该阶段 PyTorch allocator 中张量分配的显存峰值 |
| gpu_peak_reserved_bytes | 该阶段 PyTorch allocator 保留的显存峰值 |
| counters.optimization_updates / samples | 实际执行的更新数及样本处理数，包括发生过的重放工作 |
| counters.checkpoint_bytes_written | 各次 checkpoint 实际写入字节数之和 |
| counters.cache_bytes_written / artifact_bytes_written | 实际缓存/最终产物写入量 |

内存字段原始单位为 bytes，查看命令转换为 GiB。CPU 模式 GPU 字段为 null。
GPU 指标包含模型等常驻分配，不包含 CUDA context 等 allocator 外开销，不等同于 nvidia-smi 整卡使用量。
CPU RSS 是采样值，可能错过很短的峰值，共享页求和可能重复计数；采样间隔默认 0.1 秒。
权限限制时退化为可访问进程统计，并明确标记 cpu_scope_complete=false，不静默声称完整进程树。
CUDA 设备、CPU 核数、主机、版本等硬件信息和每次启动的采样/保存间隔一并保存。

累计时间为各次**实际记录**的耗时之和，峰值取最大值；不把峰值相加。
恢复时重新准备或重放的成本也是真实成本，按对应阶段累计。
SIGKILL/主机故障只能保留最后一次刷新之前的记录，最后几秒未知；没有记录的历史不伪装成 0 秒。
资源记录不会回填旧实验的纯优化时间。评估 JSON 仍只输出平均 bits、原指标和百分比变化。
