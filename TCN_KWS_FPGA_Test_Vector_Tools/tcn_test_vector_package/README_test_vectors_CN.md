# Tiny-TCN FPGA 已知测试样本生成与对比

## 1. 统一输入量化比例

测试向量与 `weights.h` 必须使用同一个 `input_scale`，建议先固定为：

```text
input_scale = 1/32 = 0.03125
q = clip(round(normalized_logmel / input_scale), -127, 127)
```

原权重导出器遗漏了 Stem 的输入 scale。请使用：

```bash
python export_hls_weights_fixed_input_scale.py \
  --npz /root/autodl-tmp/runs_tiny_tcn_w12_qat/fpga_int8_export/tiny_tcn_int8_weights.npz \
  --out /path/to/project/hls/src/weights.h \
  --input_scale 0.03125
```

修改 `weights.h` 后必须重新运行 C Simulation、C Synthesis、Co-simulation，并重新导出 IP/生成 bitstream。

## 2. 生成每类一个高置信度正确样本

```bash
python generate_tcn_test_vectors.py \
  --training_script /root/autodl-tmp/tiny_tcn_kws_qat_fpga.py \
  --ckpt /root/autodl-tmp/runs_tiny_tcn_w12_qat/best_qat.pt \
  --data_dir /root/autodl-tmp/GSCD \
  --out_dir /root/autodl-tmp/fpga_test_vectors_easy \
  --samples_per_class 1 \
  --selection easiest \
  --input_scale 0.03125
```

输出包括：

- `test_vectors.h`：HLS testbench 和 SDK 可直接使用；
- `test_vectors.csv/json`：真实类别、QAT 预测、置信度、量化饱和率；
- `samples/*.bin`：每个文件严格为 4040 Byte；
- `samples/*.txt`：40×101 的可读矩阵；
- `test_vectors.npz`：Python 分析用。

## 3. HLS C Simulation 生成真正的硬件参考结果

将：

```text
test_vectors.h
```

复制到 HLS testbench 可包含的位置，将：

```text
tb_tcn_multi.cpp
```

设置为 testbench。`run_hls.tcl` 中：

```tcl
add_files -tb tb/tb_tcn_multi.cpp
add_files -tb tb/test_vectors.h
csim_design
csynth_design
cosim_design -rtl verilog -tool xsim
```

C Simulation 会生成：

```text
hls_c_reference.csv
```

该文件中的 logits 是 FPGA 板级结果最重要的 golden reference。Python QAT logits 只用于算法级对比，因为 fixed-point 舍入与 BN 融合会导致数值差异。

## 4. SDK 多样本测试

SDK 程序中包含 `test_vectors.h`，循环：

```c
for (int s = 0; s < TV_NUM_SAMPLES; ++s) {
    memcpy(input_buf, TV_INPUTS[s], TV_INPUT_SIZE);
    Xil_DCacheFlushRange((UINTPTR)input_buf, TV_INPUT_SIZE);
    XTcn_kws_accel_Set_input_length(&accel, TV_INPUT_LENGTHS[s]);
    XTcn_kws_accel_Start(&accel);
    while (!XTcn_kws_accel_IsDone(&accel));
    Xil_DCacheInvalidateRange((UINTPTR)logits, 10 * sizeof(int));
    // 打印 sample_index 和 10 个 logits
}
```

建议将串口结果整理为：

```csv
sample_index,logit_0,logit_1,logit_2,logit_3,logit_4,logit_5,logit_6,logit_7,logit_8,logit_9
0,...
1,...
```

然后比较：

```bash
python verify_fpga_results.py \
  --reference hls_c_reference.csv \
  --board board_results.csv
```

## 5. 推荐三组样本

1. `easy`：每类 1 个高置信度且 QAT 正确的样本，用于初次联调；
2. `hard`：每类 1–2 个低置信度正确样本，用于检查定点误差；
3. `random`：每类 5–10 个随机测试样本，用于统计一致率。

命令只需更改：

```bash
--selection hardest
```

或：

```bash
--selection random --samples_per_class 5
```

## 6. 判定标准

依次比较：

```text
真实标签
→ QAT Python Top-1
→ HLS C Simulation Top-1/logits
→ RTL Co-simulation Top-1/logits
→ FPGA 板级 Top-1/logits
```

初次联调建议要求：

- HLS C 与 RTL Co-sim：10/10 Top-1 一致；
- FPGA 与 HLS C：10/10 Top-1 一致；
- 理想情况下 FPGA 与 HLS C logits 完全一致；
- 若 logits 不完全一致但 Top-1 一致，应检查 SDK 数据类型、Cache、输入排列和 HLS/bitstream 版本。
