# KWS_FPGA — Keyword Spotting on FPGA

Efficient keyword spotting (KWS) system targeting FPGA deployment, built on lightweight Temporal Convolutional Networks (TCN) and Binary Depthwise-Separable CNNs. The project covers the full pipeline: **model training → quantization‑aware training → HLS implementation → NVM/FPGA readout → on‑chip verification**.

## Overview

| Component | Description |
|-----------|-------------|
| **Tiny-TCN** | Dilated temporal convolutional network for Google Speech Commands (12 keywords). Supports QAT and INT8 FPGA export. |
| **Binary DS-CNN** | Edge‑optimized depthwise‑separable CNN with binary weights/activations, progressive binarization, prototype‑contrastive embedding learning, and XNOR‑Net style scaling. |
| **Split-TCN + NVM/FPGA Readout** | Cloud‑side frozen TCN backbone + edge‑side INT8 FC readout on NVM/FPGA. The split reduces per‑window data transfer from ~4 KB (log‑Mel) to ~64 Bytes (embedding + logits). |
| **Test Vector Tools** | Scripts to generate, package, and verify FPGA test vectors; multi‑sample C++ testbench for HLS simulation; SDK‑level board verification. |

## Repository Structure

```
KWS_FPGA/
├── models/
│   ├── tiny_tcn_kws_qat_fpga.py          # Tiny-TCN with QAT for INT8 FPGA export
│   ├── tiny_dscnn_kws_pytorch.py         # Baseline DS-CNN (pytorch)
│   ├── tiny_binary_dscnn_kws.py          # Binary DS-CNN
│   ├── tiny_binary_dscnn_kws_v2.py       # V2: progressive binarization
│   ├── tiny_binary_dscnn_kws_v3.py       # V3: distillation + XNOR scaling
│   └── tiny_binary_dscnn_kws_v4.py       # V4: embedding head + contrastive loss
│
├── runs_tiny_tcn_w12/                    # Tiny-TCN training results
├── runs_tiny_tcn_w12_qat/                # QAT results + INT8 FPGA export
│   └── fpga_int8_export/                 #   quantized weights & manifest
│
├── Split_TCN_NVM_FPGA_Readout_Project/   # Split architecture: HLS FC readout
│   ├── hls/                              #   HLS C++ sources, headers, testbench
│   ├── cloud/                            #   Python training & export scripts
│   └── sdk/                              #   Main SDK template for runtime mode
│
├── TCN_KWS_FPGA_Test_Vector_Tools/       # FPGA test vector generation & verification
│   └── tcn_test_vector_package/
│       ├── generate_tcn_test_vectors.py  #   Generate per-class test vectors
│       ├── export_hls_weights_fixed_input_scale.py  #   Weight export with fixed input scale
│       ├── tb_tcn_multi.cpp              #   HLS multi-sample testbench
│       ├── verify_fpga_results.py        #   Compare board vs. HLS reference
│       └── README_test_vectors_CN.md     #   Chinese documentation
│
├── v4/                                   # V4 binary DS-CNN embedding experiments
│   ├── tiny_binary_dscnn_kws_v4.py
│   └── runs_binary_kws_v4/              #   Embedding visualizations & results
│
├── ppt/                                  # Presentation materials
└── README.md                             # This file
```

## Getting Started

### Requirements

- Python >= 3.8, PyTorch >= 1.12, torchaudio
- Optional: Vivado HLS (for HLS synthesis), Vitis SDK (for board verification)

### Train Tiny-TCN (QAT + FPGA export)

```bash
python models/tiny_tcn_kws_qat_fpga.py \
  --data_dir /path/to/GSCD \
  --out_dir runs_tiny_tcn_w12_qat
```

The script automatically downloads the Google Speech Commands Dataset if not present. Quantized INT8 weights are exported into `fpga_int8_export/`.

### Train Binary DS-CNN V4 (embedding + few-shot)

```bash
python models/tiny_binary_dscnn_kws_v4.py \
  --data_dir /path/to/GSCD \
  --out_dir v4/runs_binary_kws_v4
```

### Split-TCN: Export Embeddings & Synthesize FC Readout

```bash
# 1. Train a readout on frozen backbone embeddings
cd Split_TCN_NVM_FPGA_Readout_Project
python cloud/train_readout.py \
  --train_npz outputs/train_embeddings.npz \
  --val_npz outputs/val_embeddings.npz \
  --test_npz outputs/test_embeddings.npz

# 2. Export HLS headers
python cloud/export_readout_hls.py \
  --train_npz outputs/train_embeddings.npz \
  --readout_ckpt outputs/readout/best_readout.pt

# 3. Run HLS synthesis
vivado_hls -f hls/run_hls_static.tcl
vivado_hls -f hls/run_hls_runtime.tcl
```

### Generate & Verify FPGA Test Vectors

```bash
# Generate easy / hard / random test sets
python generate_tcn_test_vectors.py \
  --training_script models/tiny_tcn_kws_qat_fpga.py \
  --ckpt runs_tiny_tcn_w12_qat/best_qat.pt \
  --data_dir /path/to/GSCD \
  --selection easiest --samples_per_class 1

# Compare board output against HLS golden reference
python verify_fpga_results.py \
  --reference hls_c_reference.csv \
  --board board_results.csv
```

## Split Architecture

The `Split-TCN + NVM/FPGA Readout` design moves the bulk of computation (dilated TCN backbone) to the cloud and places only the small fully-connected classifier on the FPGA edge:

```
Cloud / PS:  WAV -> log-mel -> frozen Tiny-TCN -> 24-dim embedding
Edge   PL:   24xINT8 embedding -> NVM/FPGA FC readout -> 10/12 logits (Q12.20)
```

This reduces the per-window payload from ~4 KB (log-mel features) to ~64 Bytes (embedding + logits), enabling low-bandwidth NVM-based inference.

### Quantization Formula

```
qx = round(x / sx)
qw[o,i] = round(w[o,i] / sw[o])
dot[o] = sum qx[i] * qw[o,i]

mul_q30[o]  = round(sx * sw[o] * 2^30)
bias_q20[o] = round(bias[o] * 2^20)
logit_q20[o] = bias_q20[o] + round(dot[o] * mul_q30[o] / 2^10)
```

## License

This project is for academic and research purposes.
