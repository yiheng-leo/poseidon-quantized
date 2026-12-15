# VICON 与 MPP 的 SBPQ 调参、机制验证和组合实验

2026-12-15（北京时间）交接。三轮分别有 **59/60、121/121、6/6** 个结果。最后一轮的六个 GPU 作业和汇总作业均以 `COMPLETED 0:0` 结束。首轮仅缺 VICON 原版 SBPQ 4-bit 的长训练，已有 Slurm 超时回执和中间 checkpoint。项目总覆盖见[实验进度](PoseidonExperiments.md#2026-12-15-交接摘要)。

## 组合实验结果

两条线均使用 seed 42 和 A32。每项指标先对同一 PDE 计算压缩模型误差除以 FP 误差，再对 PDE 等权取几何均值，最后减 1 并乘 100。表内每格均为 **Base Loss / 相对 Sobolev 误差** 的百分比变化，下降以 ↓ 标出。VICON 报三类 PDE 的正式 `research_test`，MPP 报四类 PDE 的 SafeSVD `research_per_file / val / ongt`，Base Loss 对应 MSE。完整精度、逐 PDE 数值和 VICON 冻结验证集结果保存在[可机读比较数据](results/sbpq-combined-s42.json)。

| 模型 | 名义 bit | 本轮实测 bit | GPTQ 实测 bit | 本轮 SBPQ\*（%） | GPTQ（%） | 上一轮 SBPQ\*（%） | 本轮作业 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| VICON | 3 | 3.170561 | 3.170561 | 216.14 / 96.68 | 85.60 / 92.99 | 222.45 / 89.87 | `9407413_3` |
| VICON | 4 | 4.270097 | 4.270097 | 79.63 / 25.65 | 15.08 / 32.88 | 89.90 / 36.54 | `9407413_4` |
| VICON | 8 | 8.357560 | 8.357560 | 33.57 / 1.77 | ↓2.647 / 0.019 | ↓0.254 / 10.96 | `9407417_8` |
| MPP | 3 | 3.264039 | 3.264039 | 35.30 / 8.46 | 28.31 / 7.79 | 58.64 / 15.18 | `9407419_3` |
| MPP | 4 | 4.363575 | 4.363575 | 8.06 / 2.09 | 5.37 / 1.74 | 13.89 / 3.89 | `9407419_4` |
| MPP | 8 | 8.451038 | 8.451038 | 0.119 / 0.056 | 0.049 / 0.010 | 0.178 / 0.145 | `9407419_8` |

上一轮 3、4-bit 对照均取机制验证中的 `group128-feedback-gptq-budget`，使用同一 GPTQ 位宽和同一 FP。VICON 对照为 `9321400_17`、`9321400_19`，MPP 为 `9321403_21`、`9321403_23`。上一轮没有同实际位宽的 8-bit SBPQ\*。VICON 取仅用 FP 导数教师的原生导出（`9321094_48`，8.046144 bit），MPP 取本轮所用训练检查点的原生导出（`9321099_95`，7.989386 bit）。8-bit 的跨轮变化同时包含位宽和导出方式的影响。

VICON 4-bit 的 Sobolev 增幅比 GPTQ 低 7.23 个百分点，Base Loss 增幅比 GPTQ 高 64.54 个百分点。3-bit 相比上一轮改善了 Base Loss，Sobolev 增幅扩大了 6.81 个百分点。8-bit 的 Sobolev 增幅降至 1.77%，但 Base Loss 上升 33.57%，独立验证集也出现 Base Loss 上升 44.72%。MPP 的两项误差三档都比上一轮低。3-bit 的改善最大，Base Loss 和 Sobolev 增幅分别缩小 23.34 和 6.71 个百分点，仍比 GPTQ 高 6.98 和 0.67 个百分点。六组只有一个 seed。

## 三轮 sweep 的方法与对照

| 轮次 | 设计与选点 | 核验情况 |
| --- | --- | --- |
| 超参数迁移 | 两模型 × SBPQ / SBPQ\* × 3 档，48 项扫描 likelihood 权重、训练长度、学习率或 Beta κ，另加 12 项基于训练集 FP MSE 的分 PDE 定标。64 步组作诊断。正式候选先要求实测位宽距名义值 ≤ 0.1 bit，再比较验证分数 | VICON 29/30，MPP 30/30。VICON `9304007_23` 是 init8 向 4-bit 训练 2000 步的原版 SBPQ，`sacct` 为 `TIMEOUT`，留有 checkpoint，缺最终模型和评估。分 PDE 组的 6 个 VICON 独立验证由 `9320901` 补齐 |
| SBPQ\* 机制验证 | 97 个初始对照拆开训练目标、初始化和导出方式。训练比较标签 / FP 教师、VICON 物理空间归一化、MPP 校准量和 init8，并在低位宽用 seed 7 复核部分对照。导出比较原网格回放、学习 / 均匀步长、带 / 不带 Hessian 反馈的 128 列分组舍入和噪声采样。VICON 另逐层恢复 FP 权重。24 个后续对照检查 GPTQ 网格最近邻、分层位宽分配和同 GPTQ 位宽的反馈舍入 | VICON 66/66（28 网格、3 恢复、18 训练、17 后续），MPP 55/55（30 网格、18 训练、7 后续）。121 项均有评估，44 项保存了模型。VICON 两个反馈导出的有效回执是 `9321272_5`、`9321272_26` |
| 组合实验 | VICON 以真值计算 Base Loss，以 FP 教师预测计算物理空间导数误差，除以真值相应的导数半范数。MPP 使用监督 MSE、标签导数和 8-bit 初始化。两边均用 Base Loss + 10 × Sobolev，统一按 GPTQ 实测位宽导出 | 6/6。VICON 3、4-bit 和 MPP 三档复用已核验的训练步长，重新导出、评估。VICON 8-bit 补训 800 步。汇总 `9407420` 逐项核对 FP、导出位宽和模型文件 |

首轮按上述 ±0.1 bit 规则选点。VICON 原版 SBPQ 三档都缺达标候选。VICON SBPQ\* 的 3、4-bit 选中分 PDE 定标（3.0941、4.0302 bit），8-bit 选中既有模型（8.0424 bit）。MPP SBPQ\* 的 3-bit 选中分 PDE 定标（3.0341 bit），4、8-bit 选中全局 λ=0.01（4.0433、7.9894 bit）。这些位宽对应首轮名义预算，最后一轮使用各模型 GPTQ 的实测预算。单独调近 likelihood/prior 标量比并未恢复低位宽精度，梯度探针和等位宽消融提供了进一步的判断依据。

机制验证中的三个定量对照决定了组合配方。以下各格是同一验证集上相对 FP 的 Base / Sobolev 增幅。

- VICON 固定为实测 4.0000 bit，标签监督的 592.48% / 346.45% 在使用 FP 导数教师和物理空间相对项后降至 455.29% / 203.45%。
- MPP 固定 3.0000 bit，目标位宽初始化为 249.89% / 54.49%，8-bit 初始化为 155.41% / 31.38%。后者原生导出实际为 4.7689 bit，必须调整到同一位宽才能评价初始化本身。
- 保持上一轮训练步长、分组和 GPTQ 实测 3-bit 预算，启用 Hessian 反馈后，VICON 从 1853.84% / 580.38% 降至 259.83% / 93.33%，MPP 从 183.15% / 43.02% 降至 58.64% / 15.18%。这些数值是冻结验证集对照，VICON 的正式测试值见上表。

组合轮次的 VICON 3、4、8-bit 全局 likelihood 权重依次为 0.03、0.03、0.3，MPP 三档均为 0.01。均为 MC10、800 步、训练与校准 seed 42。VICON 每类 PDE 校准 256 个样本，NS2D 用二阶，EULER2D 和 COMPRESSIBLE2D 用一阶。MPP 每类校准 8 个样本，incompNS、diffre2d 用二阶，compNS、swe 用一阶。导出在 FP 校准输入上估计 Hessian，阻尼 0.01，每 128 个输入列为一组，逐列反馈舍入误差。位宽按被量化权重数加权，在 `metadata.json` 中记录，导出验收容差为 0.0001 bit。保存的 `.pt` 为网格上的重建权重，文件字节数不用于计算表内位宽。

## 源码与结果位置

| 用途 | Git 源码 | Isambard 仓库相对路径 |
| --- | --- | --- |
| 首轮配置、训练、独立验证和选点 | [调参驱动](../../scripts/isambard_sbpq_transfer_tune.py)、[选点评估](../../scripts/isambard_sbpq_tune_validation.py)、[Slurm 包装](../../scripts/sbpq_transfer_sweep/) | `logs/sbpq-transfer-tune-20261213-v1/{jobs.tsv,final-results.json}`，各模型目录见回执 |
| 机制验证与组合 | [对照清单](../../scripts/sbpq_star_study/study.py)、[反馈舍入](../../scripts/sbpq_star_study/forward.py)、[追加对照](../../scripts/sbpq_star_study/followup.py)、[组合计划和验收](../../scripts/sbpq_star_study/combined.py) | `logs/sbpq-star-mechanisms-20261213-v1/{plan.json,followup-plan.json,summary.json}` 及 `logs/sbpq-star-combined-gptq-budget-s42-20261215-v1/{plan.json,jobs.tsv,summary.json}` |
| 单组评估、模型及实际位宽 | [MPP SafeSVD 评估器](../../scripts/mpp_safesvd_eval/run_eval.py) | `results/{VICON,MPP}/sbpq-star-combined-gptq-budget-s42-20261215-v1/w{3,4,8}/s42/` 中的 `compressed_model.pt`、`metadata.json`、`result.json`。VICON 正式测试读 `research-test.json`，MPP 原始逐文件评估读 `grid-profile-raw.json` |

组合轮次的 `summary.json` 中，VICON 顶层 `fp_change_percent` 对应冻结验证集（每类 128 个样本，共 384 个），正式测试在 `research_test`。MPP 使用同一 FP 和 704 个验证批次，逐项核对采样身份、Sobolev 阶数和评估代码。Poseidon 论文表另按每个 seed 先取相对变化的绝对值，再汇总三 seed 的均值和样本标准差。

首轮在服务器部署的 `driver.py` 和 `validate_report.py` 对应仓库中的调参驱动和选点评估脚本。历史数组 `9304480` 漏传了 VICON 验证动作。当前归档的 `submit-pde.py` 显式向 `valid-pde.sh` 传入 `validate-pde`，已完成的六份验证来自修复数组 `9320901`。

服务器冻结运行环境按两个模型分别保存在 `logs/sbpq-star-mechanisms-20261213-v1/{vicon,mpp}/code/`。机制验证的脚本保存在同目录的 `study/`，组合轮次使用本轮的 `code/`。MPP 评估器部署名为 `logs/mpp-safesvd-eval-seed42-348-v1/run_eval.py`，其文件名及字节哈希参与 FP 身份校验。SafeSVD 版本为 `6f9df9dbe5dec94db3b0b5622d1297e6986a271b`，MPP 上游版本为 `e751fc25ae5274c3ddc869bf73afd6fcd4163cb5`。Isambard 的 `SafeSVD/` 是独立检出，根目录 `safe_svd/` 下 31 个源码或配置文件均与该 SafeSVD 提交相同。[SafeSVD 固定版本](https://github.com/realcrane/SafeSVD/tree/6f9df9dbe5dec94db3b0b5622d1297e6986a271b)

## 首轮超参数实验记录

本轮在 Isambard 对两种模型、SBPQ 和 SBPQ\*、3／4／8-bit 共 12 个组合提交了 60 个训练配置。首批 48 项覆盖全局系数、训练长度、学习率和 κ。另有 12 项验证分 PDE 定标。每项都从指定 FP 权重出发，保持激活 32-bit。回执列出每项的 Slurm ID、超参数、模型目录和评估路径。[逐项回执](https://vscode.dev/tunnel/bwang-gh/lus/lfs1aip2/projects/u6abp/ritchie_workspace/poseidon-quantized/logs/sbpq-transfer-tune-20261213-v1/jobs.tsv)

## Poseidon 的 54 份正式训练历史

每格依次给出加权 likelihood、prior 绝对值和两项的绝对比值。每步取训练实际使用的 `likelihood_scale × likelihood_loss` 与 `beta_prior_loss`，后者已经乘过 prior 权重。三项各自在每个 seed 的全部有效训练步上取中位数，再对三个 seed 的中位数取中位数。表中第三项是逐步比值的统计。逐运行数据还给出头 32 步、尾 80 步、实际位宽和远端源文件。[历史损失数据](results/poseidon-transfer-losses.json)

| 方法 | 数据集 | 3-bit | 4-bit | 8-bit |
|---|---|---|---|---|
| SBPQ | NS-PwC | 1.57e5 / 9.00e5 / 0.196 | 8.46e4 / 9.07e5 / 0.105 | 7.32e3 / 1.83e7 / 0.000448 |
| SBPQ | CE-RM | 2.21e5 / 7.96e5 / 0.333 | 1.08e5 / 8.77e5 / 0.142 | 3.46e3 / 1.61e7 / 0.000232 |
| SBPQ | Wave-Gauss | 5.58e4 / 9.78e5 / 0.0713 | 2.44e4 / 9.63e5 / 0.0306 | 728 / 1.57e7 / 0.0000676 |
| SBPQ\* | NS-PwC | 2.31e5 / 7.29e5 / 0.352 | 1.44e5 / 8.05e5 / 0.199 | 1.53e4 / 1.95e7 / 0.000996 |
| SBPQ\* | CE-RM | 3.99e5 / 3.77e5 / 1.27 | 2.25e5 / 6.76e5 / 0.384 | 1.58e4 / 7.29e6 / 0.00224 |
| SBPQ\* | Wave-Gauss | 7.31e4 / 9.76e5 / 0.0936 | 3.65e4 / 9.59e5 / 0.0458 | 2.28e3 / 1.90e7 / 0.000174 |

早期的 Poseidon NS-PwC 8-bit 搜索在学习率 `3.75e-5`、Beta κ=150、800 步时得到验证 L1 50.126，FP 为 49.329，实际位宽 7.848 bit。交接记录显示，短训练和长训练的较优 κ 从 130 移至 150，600–1000 步内的误差变化并非单调。后来的低位宽实验提供了另一条证据。NS-PwC 从 8-bit 初始化向 3-bit 优化，800、2000、4000 步的实际位宽分别为 3.567、3.114、2.985。CE-RM 的单因素对照把 likelihood 权重缩小 290 倍后，实际位宽从 4.304 降到 3.078，测试 Base Loss 相对 FP 从 −0.092% 变为 −0.187%。正式矩阵按数据集使用 0.0625、0.000226312、0.00158267 三个权重。[分数据集配方与续跑记录](PoseidonExperiments.md)

## VICON 和 MPP 的既有 800 步基线

下表是全程逐步损失比值的中位数，均为 seed 42、likelihood 和 prior 系数均为 1。VICON 来自六份 `history.json`，MPP 来自作业 `9077652` 的三个正式日志，每份都核对了 800 条记录和总损失。MPP 的 SBPQ\* 是本轮新增的受监督训练目标。

| 模型和目标 | 3-bit | 4-bit | 8-bit |
|---|---:|---:|---:|
| VICON SBPQ | 7.78e6 | 1.27e6 | 3.940 |
| VICON SBPQ\* | 19.69 | 7.040 | 2.954 |
| MPP SBPQ | 1.522 | 0.3332 | 0.001275 |

Beta prior 含有与步长无关的归一化常数。标量比值用于确定搜索跨度。新作业还在指定训练步分别计算两项对可学习量化步长的梯度范数和夹角余弦，记录在训练日志的 `SBPQ_GRADIENT_PROBE` 及最终 `history.json` 中。探针沿用该训练步已有的前向图和 MC 抽样。

## 提交的配置

每格为两个 800 步实验的 likelihood 权重。64 步快速组使用第一项。共同参数为 MC10、η=`1e-6`、prior 权重 1、κ=150、学习率 `3.75e-5`，默认在目标位宽初始化。历史原版和 VICON 星版的单位权重基线直接复用。MPP 星版用第二项建立新的单位权重基线。[VICON 清单](https://vscode.dev/tunnel/bwang-gh/lus/lfs1aip2/projects/u6abp/ritchie_workspace/poseidon-quantized/logs/sbpq-transfer-tune-20261213-v1/vicon/plan.json) · [MPP 清单](https://vscode.dev/tunnel/bwang-gh/lus/lfs1aip2/projects/u6abp/ritchie_workspace/poseidon-quantized/logs/sbpq-transfer-tune-20261213-v1/mpp/plan.json)

| 模型和目标 | 3-bit | 4-bit | 8-bit |
|---|---|---|---|
| VICON SBPQ | 1e-7，1e-5 | 1e-6，1e-4 | 0.001，0.05 |
| VICON SBPQ\* | 0.03，0.3 | 0.03，0.3 | 0.1，0.3 |
| MPP SBPQ | 0.25，4 | 0.25，4 | 0.0625，4 |
| MPP SBPQ\* | 0.01，1 | 0.01，1 | 0.01，1 |

每个模型另有六组原版 SBPQ。3、8-bit 各有一组将学习率减半。3-bit 单独将 κ 改为 130，4-bit 单独改为 170。最后两组在 8-bit 初始化，分别向 3-bit 训练 4000 步、向 4-bit 训练 2000 步，这两组共同改变了初始化与训练长度。快速组保持正式模型、校准样本、MC 次数与评估协议，只缩短到 64 步。

在 MPP 3-bit 原版的首轮四个校准 batch，加权 likelihood 梯度范数除以 prior 梯度范数，依次为 swe 0.477、incompNS 90.7、compNS 10.9、diffre2d 0.0317。这是一轮的观测。新增的 12 个配置在取得本轮正式评估分数前确定，每个都与相同模型、目标、位宽的 800 步第一系数配置配对。设各 PDE 的 FP 训练校准 MSE 为 e，取各类 e 的几何均值 g。将全局 likelihood 系数乘以各自的 g/e，并把乘数限制在 [1/32, 32]。分母下限为 1e-12。VICON 只累计有效网格，MPP 累计真实目标张量。乘数作用在 MC 对数似然聚合之后。每组的 `fp_pde_scaling.json` 保存训练批次类别、误差、样本元素数和最终系数。[VICON 分 PDE 清单](https://vscode.dev/tunnel/bwang-gh/lus/lfs1aip2/projects/u6abp/ritchie_workspace/poseidon-quantized/logs/sbpq-transfer-tune-20261213-v1/pde/vicon/plan.json) · [MPP 分 PDE 清单](https://vscode.dev/tunnel/bwang-gh/lus/lfs1aip2/projects/u6abp/ritchie_workspace/poseidon-quantized/logs/sbpq-transfer-tune-20261213-v1/pde/mpp/plan.json)

VICON 的 SBPQ\* 沿用有效网格上的监督 Base Loss 加 10 倍正阶 Sobolev 项。COMPRESSIBLE2D、EULER2D 为一阶，NS2D 为二阶。MPP 的 SBPQ\* 以每样本 MSE 为 Base Loss，同样加入 10 倍正阶空间导数 L1 和，沿用 MPP 网格间距 1/128 及 SafeSVD 空间差分次序。compNS、swe 为一阶，incompNS、diffre2d 为二阶。原版则重建同一 FP 模型的输出。

分 PDE 组的 `history.json` 中，`likelihood_loss` 已经乘过该批所属 PDE 的乘数。重算总目标时只再乘全局 likelihood 系数。在同一单精度输入上，MPP 四类 PDE 的正阶导数项均与 SafeSVD 评估公式核对过。小模型测试也核对了开启梯度采样前后，优化步长和后续 RNG 完全一致。

| 阶段 | 每模型组数 | VICON 作业 | MPP 作业 |
|---|---:|---:|---:|
| 64 步快速组 | 6 | 9303984 | 9303985 |
| 800 步 likelihood 权重对照 | 12 | 9304003 | 9304004 |
| 800 步学习率或 κ 对照 | 4 | 9304005 | 9304006 |
| 低位宽长训练 | 2 | 9304007 | 9304008 |
| 800 步分 PDE 定标 | 6 | 9304477 | 9304478 |

每个训练任务在同一 GPU 上立即运行正式评估。800 步和长训练依赖本模型两个 3-bit 快速任务成功。VICON 复用 research 测试协议，并逐指标核对同一 FP。MPP 复用 SafeSVD 的 `research_per_file / val / ongt`、每文件最多 64 批，对齐 FP 的协议、评估代码身份和每份样本哈希。两条线的任一校验失败都会阻止该配置进入汇总。

## 选点与结果路径

VICON 单独在 `valid` 文件上选点。使用固定 seed 从每类 PDE 抽八个文件，每文件取 16 个样本，实测每类 128 个样本。FP、六个旧模型和新模型复用同一份冻结样本。排除与训练及测试集相同的文件路径，保留文件和冻结张量哈希。验证参考作业为 `9304166`，与前四批训练对应的验证数组为 `9304167–9304170`，分 PDE 对照的验证数组为 `9304480`。MPP 直接使用其正式验证集，报告中的该项指标与其选点数据相同。

每个模型、方法和目标位宽分别选点。优先满足 `|实际位宽 − 目标| ≤ 0.1`，再最小化各 PDE 的 Base Loss（MPP 用 MSE）和相对 Sobolev 误差各自对 FP 比值的几何均值。既有基线参加比较，64 步组只用于快速诊断。没有达标候选或结果缺失时，汇总会标出。逐 PDE 的原始值和有符号百分比保留在各组评估中。

以 Isambard 的 `cjhome/poseidon-quantized` 为起点。

- `logs/sbpq-transfer-tune-20261213-v1/jobs.tsv` 列出 60 项准确路径。
- `results/{VICON,MPP}/sbpq-transfer-tune-20261213-v1/` 保存各模型、训练历史和正式 `evaluation.json`。每组完成后生成 `tuning_result.json`，VICON 独立选点指标在 `validation.json`。
- `logs/sbpq-transfer-tune-20261213-v1/quick-results.json` 与 `final-results.json` 由汇总作业 `9304171` 和 `9304172` 生成。文件记录覆盖项与缺项，最终汇总还保留每个组合的选点。

## 首批 64 步实测

VICON 的 6 项正式测试和 6 项独立验证均已完成。表内三列为各 PDE 的 Base Loss 相对同一测试 FP 的有符号变化。验证得分是上节定义的几何均值，1 对应 FP。历史组为 800 步，位宽也有差异，比较用于判断早期压缩质量。

| VICON 方法 | 目标 bit | 实际 bit | COMPRESSIBLE2D | EULER2D | NS2D | 验证得分（本次／历史） |
|---|---:|---:|---:|---:|---:|---:|
| SBPQ | 3 | 3.008 | +12454.53% | +640.44% | +2572.40% | 19.974 / 10.125 |
| SBPQ\* | 3 | 2.990 | +12215.86% | +634.46% | +2424.97% | 19.709 / 10.221 |
| SBPQ | 4 | 4.032 | +2223.96% | +110.10% | +434.18% | 6.544 / 2.565 |
| SBPQ\* | 4 | 3.981 | +2490.14% | +125.14% | +484.85% | 7.040 / 3.192 |
| SBPQ | 8 | 8.490 | −3.29% | −0.24% | −2.72% | 1.018 / 1.004 |
| SBPQ\* | 8 | 8.010 | +8.89% | +0.38% | −0.29% | 1.174 / 1.068 |

同样取训练的前 64 步，VICON 3-bit 原版的损失比值中位数从单位权重的 1.065e7 降到了 0.890，星版从 32.51 降到了 0.929。快速模型在位宽上已接近目标，表中的误差说明此时的预测精度仍有明显退化。分 PDE 对照在正式训练开始时测得 FP 校准 MSE 依次为 0.000552377、0.0251320、0.00277640，对应的全局系数乘数为 6.115、0.1344、1.217。

MPP 的 6 项均已在同一 FP 的 704 个验证 batch 上完成评估，压缩模型和 FP 的样本哈希逐组一致。下表为 MSE 的有符号相对变化。历史原版 SBPQ 的 3、4、8-bit 验证得分分别为 2.3110、1.3269、1.0020，实际位宽分别为 3.005、4.010、8.257 bit。

| MPP 方法 | 目标 bit | 实际 bit | incompNS | compNS | swe | diffre2d | 验证得分 |
|---|---:|---:|---:|---:|---:|---:|---:|
| SBPQ | 3 | 3.000 | +362.10% | +108.37% | +255.14% | +321.64% | 2.3386 |
| SBPQ\* | 3 | 3.001 | +345.50% | +114.19% | +258.19% | +328.48% | 2.3381 |
| SBPQ | 4 | 4.001 | +101.49% | +26.44% | +43.61% | +61.79% | 1.3468 |
| SBPQ\* | 4 | 4.005 | +100.37% | +24.21% | +45.14% | +64.11% | 1.3451 |
| SBPQ | 8 | 8.143 | +0.068% | +0.182% | +0.198% | −0.165% | 1.0007 |
| SBPQ\* | 8 | 8.063 | +0.473% | +0.045% | +0.285% | +0.165% | 1.0017 |

MPP 的 8-bit 星版进入 ±0.1 bit 窗口，四类 PDE 的相对 Sobolev 指标较 FP 的变化绝对值均小于 0.22%。两个模型的 3、4-bit 快速组在各自的验证集上，综合得分均高于历史原版对应点。MPP 分 PDE 的训练校准乘数为 swe 5.313、incompNS 3.366、compNS 0.03125、diffre2d 32，后两类达到预设的乘数边界。正式实验保留了同为 800 步的单因素对照。[全部快速评估](https://vscode.dev/tunnel/bwang-gh/lus/lfs1aip2/projects/u6abp/ritchie_workspace/poseidon-quantized/logs/sbpq-transfer-tune-20261213-v1/quick-results.json) · [快速组损失和逐项梯度](https://vscode.dev/tunnel/bwang-gh/lus/lfs1aip2/projects/u6abp/ritchie_workspace/poseidon-quantized/logs/sbpq-transfer-tune-20261213-v1/quick-training.json)
