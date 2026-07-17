#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Compare board-returned logits with HLS C reference.

Expected board CSV format:
  sample_index,logit_0,...,logit_9

The script reports exact-logit match, Top-1 match, and maximum absolute error.
"""
import argparse
import csv
from pathlib import Path


def argmax(xs):
    return max(range(len(xs)), key=lambda i: xs[i])


def read_reference(path):
    out = {}
    with Path(path).open(newline="", encoding="utf-8-sig") as f:
        for row in csv.DictReader(f):
            idx = int(row["sample_index"])
            logits = [int(row[f"logit_{i}"]) for i in range(10)]
            out[idx] = {
                "name": row.get("sample_name", str(idx)),
                "true": int(row.get("true_label", -1)),
                "qat": int(row.get("qat_pred", -1)),
                "hls": int(row.get("hls_pred", argmax(logits))),
                "logits": logits,
            }
    return out


def read_board(path):
    out = {}
    with Path(path).open(newline="", encoding="utf-8-sig") as f:
        for row in csv.DictReader(f):
            idx = int(row["sample_index"])
            out[idx] = [int(row[f"logit_{i}"]) for i in range(10)]
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--reference", required=True, help="hls_c_reference.csv")
    ap.add_argument("--board", required=True, help="board_results.csv")
    args = ap.parse_args()

    ref = read_reference(args.reference)
    board = read_board(args.board)
    missing = sorted(set(ref) - set(board))
    if missing:
        raise RuntimeError(f"Board CSV is missing sample indices: {missing}")

    exact = top1 = 0
    print("idx name                     hls board max_abs exact top1")
    for idx in sorted(ref):
        r = ref[idx]
        b = board[idx]
        bp = argmax(b)
        errors = [abs(x - y) for x, y in zip(r["logits"], b)]
        is_exact = all(e == 0 for e in errors)
        is_top1 = bp == r["hls"]
        exact += int(is_exact)
        top1 += int(is_top1)
        print(f"{idx:3d} {r['name'][:24]:24s} {r['hls']:3d} {bp:5d} {max(errors):7d} {str(is_exact):5s} {str(is_top1):4s}")

    n = len(ref)
    print(f"\nExact logits: {exact}/{n}")
    print(f"Top-1 match : {top1}/{n}")


if __name__ == "__main__":
    main()
