from __future__ import annotations
import argparse, json
from pathlib import Path
import numpy as np
import torch


def signed_round_shift(v, shift):
    half = 1 << (shift - 1)
    return np.where(v >= 0, (v + half) >> shift, -(((-v) + half) >> shift))


def array1(name, a, ctype):
    vals = ", ".join(str(int(v)) for v in a.reshape(-1))
    return f"static const {ctype} {name}[{a.size}] = {{{vals}}};\n"


def array2(name, a, ctype):
    rows = ["    {" + ", ".join(str(int(v)) for v in row) + "}" for row in a]
    return (
        f"static const {ctype} {name}[{a.shape[0]}][{a.shape[1]}] = {{\n"
        + ",\n".join(rows) + "\n};\n"
    )


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--train_npz", required=True)
    p.add_argument("--test_npz", required=True)
    p.add_argument("--readout_ckpt", required=True)
    p.add_argument("--out_dir", required=True)
    p.add_argument("--num_test_vectors", type=int, default=50)
    p.add_argument("--percentile", type=float, default=99.9)
    args = p.parse_args()

    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)

    train = np.load(args.train_npz)
    test = np.load(args.test_npz)
    x_train = train["embeddings"].astype(np.float32)
    x_test = test["embeddings"].astype(np.float32)
    y_test = test["labels"].astype(np.int64)

    ckpt = torch.load(args.readout_ckpt, map_location="cpu", weights_only=False)
    state = ckpt["state_dict"]
    w = state["weight"].numpy().astype(np.float32)
    b = state["bias"].numpy().astype(np.float32)

    sx = max(float(np.percentile(np.abs(x_train), args.percentile)) / 127.0, 1e-12)
    qx = np.clip(np.rint(x_test / sx), -127, 127).astype(np.int8)

    sw = np.maximum(np.max(np.abs(w), axis=1) / 127.0, 1e-12)
    qw = np.clip(np.rint(w / sw[:, None]), -127, 127).astype(np.int8)

    mul_q30 = np.rint(sx * sw * (1 << 30)).astype(np.int32)
    bias_q20 = np.rint(b * (1 << 20)).astype(np.int32)

    dot = qx.astype(np.int32) @ qw.astype(np.int32).T
    prod = dot.astype(np.int64) * mul_q30[None, :].astype(np.int64)
    logits_q20 = (
        bias_q20[None, :].astype(np.int64)
        + signed_round_shift(prod, 10)
    )
    logits_q20 = np.clip(logits_q20, -2**31, 2**31 - 1).astype(np.int32)
    pred = logits_q20.argmax(1)

    float_logits = x_test @ w.T + b
    metrics = {
        "embedding_scale": sx,
        "float_accuracy": float(np.mean(float_logits.argmax(1) == y_test)),
        "int8_accuracy": float(np.mean(pred == y_test)),
        "float_int8_top1_match": float(np.mean(pred == float_logits.argmax(1))),
    }

    wh = """#pragma once
#include "readout_types.h"
"""
    wh += array2("READOUT_W", qw, "readout_i8_t")
    wh += array1("READOUT_MUL_Q30", mul_q30, "readout_i32_t")
    wh += array1("READOUT_BIAS_Q20", bias_q20, "readout_i32_t")
    (out / "readout_weights.h").write_text(wh)

    n = min(args.num_test_vectors, len(qx))
    ids = []
    per_class = max(1, n // 10)
    for c in range(10):
        ids += np.flatnonzero(y_test == c)[:per_class].tolist()
    ids = np.asarray(ids[:n], dtype=np.int64)

    th = f"""#pragma once
#include "readout_weights.h"
#define READOUT_TV_NUM {len(ids)}
"""
    th += array2("READOUT_TV_EMBEDDINGS", qx[ids], "readout_i8_t")
    th += array2("READOUT_TV_LOGITS_Q20", logits_q20[ids], "readout_i32_t")
    th += array1("READOUT_TV_LABELS", y_test[ids], "int")
    th += array1("READOUT_TV_PRED", pred[ids], "int")
    (out / "readout_test_vectors.h").write_text(th)

    np.savez_compressed(
        out / "readout_runtime_arrays.npz",
        weights=qw,
        mul_q30=mul_q30,
        bias_q20=bias_q20,
        test_embeddings=qx[ids],
        test_logits_q20=logits_q20[ids],
        test_labels=y_test[ids],
        embedding_scale=np.float32(sx),
        weight_scales=sw.astype(np.float32),
    )
    (out / "metrics.json").write_text(json.dumps(metrics, indent=2))
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
