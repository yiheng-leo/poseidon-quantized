# Poseidon GPTQ 与 AWQ

两种 baseline 使用 Poseidon 的轨迹校准、Linear 选层和 SAFE-SVD 评估。默认选取训练集前 16 条轨迹，校准 ft10、batch 32、seed 1、group size 128，激活保持 32-bit。3、4、8-bit 通过 `--weight_bits` 指定。随机校准时用 `--seed 7 --random_calibration y --calibration_seed 7` 或相应的 42 配对。

```bash
python -u -m quantization.quantize --config configs/gptq/default.json \
  --dataset fluids.incompressible.PiecewiseConstants \
  --model_path models/poseidon/fluids.incompressible.PiecewiseConstants \
  --data_path poseidon/camlab-ethz/down_streams --DEV cuda \
  --weight_bits 4 --save_path results/NS-PwC/gptq-traj16-ft10-bit4-default
```

AWQ 使用 `configs/awq/default.json` 和独立的输出目录，例如 `results/NS-PwC/awq-traj16-ft10-bit4-default`。短尾组直接用剩余列求量化参数。量化导出的是普通 ScOT 模型中的反量化浮点权重，用于比较精度。整数打包体积、内核吞吐和量化辅助数据的开销需单独测量。

```bash
python -m evaluation.evaluate \
  --models results/NS-PwC/gptq-traj16-ft10-bit4-default results/NS-PwC/awq-traj16-ft10-bit4-default \
  --checkpoint models/poseidon/fluids.incompressible.PiecewiseConstants \
  --dataset fluids.incompressible.PiecewiseConstants --data_path poseidon/camlab-ethz/down_streams \
  --protocol safe-svd --split test --eval_obj ongt --final_time 20 --DEV cuda \
  --batch_size 256 --physics_batch_size 10 --num_workers 0 --output_path results/NS-PwC/result.json
```

CE-RM 和 Wave-Gauss 的测试 ft 分别为 20 和 15。量化和评估的模型、数据路径须对应同一数据集。

- **GPTQ** 在已经量化的上游块所产生的输入上累积非中心化协方差。块内按投影执行次序做带阻尼的 Cholesky 误差补偿，Q/K/V 复用同一输入的二阶统计。量化网格采用静态列分组。可用 `--gptq_act_order` 启用排序，分组仍按原始列位置。
- **AWQ（Poseidon Linear 适配版）** 在各块的校准输入上采集每个 Linear 的输入通道平均绝对值。对确定性抽取的激活行做 20 点缩放搜索及分组裁剪。沿用官方实现对 Q/K 跳过裁剪的处理。每层保存等价的 `Q(WD)D⁻¹`，因此保留 ScOT 窗口注意力、条件归一化和残差结构。该版本的缩放搜索以单个 Linear 输出为目标。
- **位宽** 在 `metadata.json` 记录名义 `weight_bits` 和 `avg_weight_bits`。有效位宽按权重数加权，对每个输出通道和输入组计算 `log2(FP 通道分位距 / 组步长)`。AWQ 在乘输入缩放后的权重坐标中计算分位距。分组 scale、zero-point 和 AWQ 输入缩放保存在 `quantization_state.pt`。现有 SAFE-SVD 直接读取已导出的有效位宽，评估协议和 FP profile 可复用。

实现参考了 SafeSVD 的 Poseidon 模块输入捕获和顺序重放（[SafeSVD 源码](https://github.com/realcrane/SafeSVD/tree/9afbcac935be00fac6ec811b570dd728cddb7da2/safe_svd/helper/collector)），GPTQ 的分组误差补偿（[GPTQ 源码](https://github.com/IST-DASLab/gptq/blob/main/gptq.py)）和 AWQ 的缩放与裁剪（[AWQ 源码](https://github.com/mit-han-lab/llm-awq/tree/main/awq/quantize)）。[原始许可证](third_party_licenses)
