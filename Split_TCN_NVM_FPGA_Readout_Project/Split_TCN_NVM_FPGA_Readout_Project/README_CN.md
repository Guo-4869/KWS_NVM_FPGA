# Split-TCN + NVM/FPGA FC Readout

## 系统目标

```text
云端/主机/PS：
WAV → log-Mel → 冻结Tiny-TCN前级 → 24维embedding

边端PL：
24维INT8 embedding → NVM/FPGA FC readout → 10类Q12.20 logits
```

本项目从“完整网络硬件化”转向“NVM+FPGA高效readout”，与会议材料中的方案一致。

## 三个对照版本

1. Full-TCN：完整TCN在PL，作为已有基线。
2. Split-TCN：冻结TCN前级，边端只部署FC readout。
3. Reservoir：固定/随机前级，只训练FC readout。

## 实施顺序

### 阶段1：软件验证
1. 从原Tiny-TCN模型导出24维mean+max pooled embedding。
2. 冻结前级，仅训练24→10的线性层。
3. 比较完整TCN、重新训练readout和INT8 readout精度。

### 阶段2：FC-only HLS
1. 将embedding量化为INT8。
2. FC权重按输出通道量化为INT8。
3. HLS实现240次MAC、scale、bias和Q12.20输出。
4. 运行C simulation、C synthesis、C/RTL co-simulation。

### 阶段3：NVM/FPGA
1. 静态版：权重固化在ROM/BRAM，测纯FC延迟和能耗。
2. 运行时版：权重、scale和bias由DDR/NVM地址读取。
3. 第一阶段用DDR模拟NVM映射区，之后接真实NVM控制器。

## 数据量

- embedding：24 Byte/窗口
- logits：40 Byte/窗口
- FC权重：240 Byte
- scale+bias：80 Byte
- FC计算量：240 MAC/次

相比40×101 INT8 log-Mel的4040 Byte，传输24维embedding约减少168倍；
若再计回传40 Byte logits，双向有效负载约64 Byte/窗口。

## 量化公式

```text
qx = round(x/sx)
qw[o,i] = round(w[o,i]/sw[o])
dot[o] = Σ qx[i]·qw[o,i]

mul_q30[o]  = round(sx·sw[o]·2^30)
bias_q20[o] = round(bias[o]·2^20)

logit_q20[o] =
  bias_q20[o] + round(dot[o]·mul_q30[o]/2^10)
```

## 快速开始

```bash
python cloud/train_readout.py \
  --train_npz outputs/train_embeddings.npz \
  --val_npz outputs/val_embeddings.npz \
  --test_npz outputs/test_embeddings.npz \
  --out_dir outputs/readout

python cloud/export_readout_hls.py \
  --train_npz outputs/train_embeddings.npz \
  --test_npz outputs/test_embeddings.npz \
  --readout_ckpt outputs/readout/best_readout.pt \
  --out_dir outputs/hls_export
```

将导出的：

```text
readout_weights.h
readout_test_vectors.h
```

复制到：

```text
hls/include/
```

然后分别运行：

```bash
vivado_hls -f hls/run_hls_static.tcl
vivado_hls -f hls/run_hls_runtime.tcl
```

## embedding文件格式

NPZ必须包含：

```text
embeddings: float32 [N,24]
labels:     int64   [N]
paths:      可选
```

请在原训练代码中，将FC之前的：

```text
mean pooling [12] + max pooling [12]
```

拼接结果保存为24维embedding。

## Vivado Block Design

静态版：

```text
PS M_AXI_GP0 → s_axi_control
FC m_axi_embedding → PS S_AXI_HP0
FC m_axi_logits    → PS S_AXI_HP0
interrupt → IRQ_F2P
FCLK_CLK0 → 80 MHz
```

运行时版还需将：

```text
m_axi_weights
m_axi_mul_q30
m_axi_bias_q20
```

连接到HP0或真实NVM memory window。

## 功耗报告

至少区分：

```text
全芯片总功耗
FC IP层级动态功耗
Idle功耗
Active功耗
增量能量=(Pactive-Pidle)×T
通信能量
```

不要把PS memory interface和PLL直接解释为FC算法功耗。
