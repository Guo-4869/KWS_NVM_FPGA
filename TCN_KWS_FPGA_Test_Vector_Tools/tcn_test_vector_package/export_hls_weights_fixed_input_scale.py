#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Export QAT NPZ weights to Vivado HLS weights.h with correct input scaling.

Critical correction
-------------------
The PS sends q_x = round(logmel / input_scale). Therefore the real stem input is
approximately q_x * input_scale. The stem multiplier must be:

    STEM_MUL = input_scale * weight_scale * BN_gamma/sqrt(var+eps)

The earlier exporter omitted input_scale from STEM_MUL while the HLS kernel did
not otherwise use INPUT_SCALE, causing a scale mismatch.
"""

import argparse
from pathlib import Path
import numpy as np


def arr(npz, key):
    if key not in npz.files:
        raise KeyError(f"Missing {key}; available keys include: {npz.files[:12]}")
    return npz[key]


def bn_fold(npz, conv_key, bn_key):
    ws = arr(npz, conv_key + "__weight_scale").astype(np.float64)
    gamma = arr(npz, bn_key + "__gamma").astype(np.float64)
    beta = arr(npz, bn_key + "__beta").astype(np.float64)
    mean = arr(npz, bn_key + "__running_mean").astype(np.float64)
    var = arr(npz, bn_key + "__running_var").astype(np.float64)
    eps = float(arr(npz, bn_key + "__eps")[0])
    bn_mul = gamma / np.sqrt(var + eps)
    return ws * bn_mul, beta - mean * bn_mul


def fmt_scalar(v):
    return f"coef_t({float(v):.10g})"


def nested(a, scalar=lambda x: str(int(x))):
    if a.ndim == 1:
        return "{" + ",".join(scalar(x) for x in a) + "}"
    return "{" + ",\n".join(nested(x, scalar) for x in a) + "}"


def emit(name, a, dims, scalar=lambda x: str(int(x))):
    ctype = "coef_t" if scalar == fmt_scalar else "int8_t_hls"
    return f"static const {ctype} {name}{dims} = {nested(a, scalar)};\n"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--npz", required=True)
    parser.add_argument("--out", default="../hls/src/weights.h")
    parser.add_argument("--input_scale", type=float, default=1.0 / 32.0)
    args = parser.parse_args()

    if args.input_scale <= 0:
        raise ValueError("input_scale must be positive")

    z = np.load(args.npz)
    text = ['#pragma once\n#include "tcn_kws.h"\n']

    stem_w = arr(z, "stem_conv__weight_int8")
    stem_mul, stem_add = bn_fold(z, "stem_conv", "stem_bn")
    stem_mul = stem_mul * args.input_scale  # Critical correction.
    text += [
        emit("STEM_W", stem_w, "[WIDTH][N_MELS][5]"),
        emit("STEM_MUL", stem_mul, "[WIDTH]", fmt_scalar),
        emit("STEM_ADD", stem_add, "[WIDTH]", fmt_scalar),
    ]

    dws, dwm, dwa = [], [], []
    p1, p1m, p1a = [], [], []
    p2, p2m, p2a = [], [], []
    for i in range(4):
        base = f"temporal_blocks__{i}"
        dws.append(arr(z, base + "__dw__weight_int8")[:, 0, :])
        mul, add = bn_fold(z, base + "__dw", base + "__bn1")
        dwm.append(mul); dwa.append(add)

        p1.append(arr(z, base + "__pw1__weight_int8")[:, :, 0])
        mul, add = bn_fold(z, base + "__pw1", base + "__bn2")
        p1m.append(mul); p1a.append(add)

        p2.append(arr(z, base + "__pw2__weight_int8")[:, :, 0])
        mul, add = bn_fold(z, base + "__pw2", base + "__bn3")
        p2m.append(mul); p2a.append(add)

    text += [
        emit("DW_W", np.stack(dws), "[N_BLOCKS][WIDTH][K]"),
        emit("DW_MUL", np.stack(dwm), "[N_BLOCKS][WIDTH]", fmt_scalar),
        emit("DW_ADD", np.stack(dwa), "[N_BLOCKS][WIDTH]", fmt_scalar),
        emit("PW1_W", np.stack(p1), "[N_BLOCKS][HIDDEN][WIDTH]"),
        emit("PW1_MUL", np.stack(p1m), "[N_BLOCKS][HIDDEN]", fmt_scalar),
        emit("PW1_ADD", np.stack(p1a), "[N_BLOCKS][HIDDEN]", fmt_scalar),
        emit("PW2_W", np.stack(p2), "[N_BLOCKS][WIDTH][HIDDEN]"),
        emit("PW2_MUL", np.stack(p2m), "[N_BLOCKS][WIDTH]", fmt_scalar),
        emit("PW2_ADD", np.stack(p2a), "[N_BLOCKS][WIDTH]", fmt_scalar),
    ]

    fc_w = arr(z, "fc__weight_int8")
    fc_scale = arr(z, "fc__weight_scale")
    fc_bias = arr(z, "fc__bias_fp32")
    text += [
        emit("FC_W", fc_w, "[N_CLASSES][WIDTH * 2]"),
        emit("FC_SCALE", fc_scale, "[N_CLASSES]", fmt_scalar),
        emit("FC_BIAS", fc_bias, "[N_CLASSES]", fmt_scalar),
        f"static const coef_t INPUT_SCALE = coef_t({args.input_scale:.12g});\n",
    ]

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("".join(text), encoding="utf-8")
    print(f"Wrote {out}")
    print(f"Input scale folded into STEM_MUL: {args.input_scale:.12g}")


if __name__ == "__main__":
    main()
