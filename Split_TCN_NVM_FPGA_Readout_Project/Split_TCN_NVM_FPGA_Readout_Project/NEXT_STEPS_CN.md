# 下一步逐步执行

## Step 1：从当前Tiny-TCN导出embedding

在原模型中添加：

```python
def forward_features(self, x, lengths=None):
    x = x.squeeze(1)
    x = self.act(self.stem_bn(self.stem(x)))
    for block in self.blocks:
        x = block(x)

    mean = x.mean(dim=-1)
    maxv = x.amax(dim=-1)
    return torch.cat([mean, maxv], dim=1)
```

如果原模型使用mask pooling，请复制原forward中的mask逻辑，不要直接用全长度平均。

分别导出：

```text
train_embeddings.npz
val_embeddings.npz
test_embeddings.npz
```

## Step 2：训练readout

运行 `cloud/train_readout.py`，记录test accuracy。

判断标准：

```text
重新训练FC精度应接近完整Tiny-TCN。
```

如果明显下降，先检查：

- embedding是否来自FC之前；
- pooling与原模型是否一致；
- 模型是否处于eval模式；
- checkpoint是否正确加载。

## Step 3：导出INT8 readout

运行 `cloud/export_readout_hls.py`。

先查看：

```text
float_accuracy
int8_accuracy
float_int8_top1_match
```

目标是INT8精度与float readout接近。

## Step 4：HLS静态版本

替换hls/include中的两个占位头文件，然后在hls目录运行：

```bat
vivado_hls -f run_hls_static.tcl
```

记录：

- C/RTL一致性；
- latency cycles；
- LUT/FF/BRAM/DSP；
- estimated clock。

## Step 5：HLS运行时版本

```bat
vivado_hls -f run_hls_runtime.tcl
```

该版本允许PS更新readout权重，适合作为NVM映射原型。

## Step 6：新建Vivado工程

1. Create Project，器件 `xc7z020clg400-1`。
2. 添加运行时FC IP repository。
3. 创建Zynq Processing System。
4. 启用M_AXI_GP0、S_AXI_HP0、IRQ_F2P和FCLK_CLK0=80 MHz。
5. s_axi_control接GP0。
6. embedding/weights/mul/bias/logits五个master经AXI Interconnect接HP0。
7. interrupt接IRQ_F2P。
8. Address Editor自动分配。
9. Validate Design。
10. Synthesis、Implementation、Timing、Bitstream。

## Step 7：DDR模拟NVM

先把权重数组放DDR，但把它视为NVM memory image：

```text
[240B weight][40B mul][40B bias]
```

板级验证动态修改FC权重后输出会改变。

## Step 8：真实NVM

当有MRAM/RRAM控制器时：

1. 将控制器映射成AXI memory-mapped slave；
2. 为NVM分配地址窗口；
3. 把FC IP的weights/mul/bias master连接到该窗口；
4. embedding/logits仍可放DDR/BRAM；
5. 分别测NVM read latency、read energy和FC compute energy。

## Step 9：对照实验

至少完成：

| 项目 | Full-TCN | Split-FC static | Split-FC runtime/NVM |
|---|---:|---:|---:|
| Accuracy | | | |
| PL latency | | | |
| End-to-end latency | | | |
| Communication bytes | 4040或音频 | 24 | 24 |
| LUT/FF/BRAM/DSP | | | |
| Total power | | | |
| Incremental energy | | | |
| Weight update time | 固化 | 重新综合 | 运行时更新 |
