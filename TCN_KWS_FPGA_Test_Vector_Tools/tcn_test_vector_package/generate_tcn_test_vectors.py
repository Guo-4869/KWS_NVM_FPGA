#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Generate deterministic FPGA test vectors for Tiny-TCN KWS.

Outputs
-------
- test_vectors.h            : SDK/HLS C testbench-ready INT8 arrays
- test_vectors.csv          : labels, predictions, confidence, saturation
- test_vectors.json         : full metadata and floating-point logits
- samples/*.bin             : raw 4040-byte INT8 inputs
- samples/*.txt             : human-readable 40x101 INT8 inputs

The script deliberately uses one fixed input scale for every sample:
    q = clip(round(logmel / input_scale), -127, 127)
This scale must be the same value used when generating HLS weights.h.
"""

from __future__ import annotations

import argparse
import csv
import importlib.util
import json
import random
import re
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np
import torch


def import_training_module(path: Path):
    spec = importlib.util.spec_from_file_location("tiny_tcn_training", str(path))
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot import training script: {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def torch_load_compat(path: Path, map_location: str = "cpu"):
    try:
        return torch.load(path, map_location=map_location, weights_only=False)
    except TypeError:
        return torch.load(path, map_location=map_location)


def sanitize_name(text: str) -> str:
    text = re.sub(r"[^A-Za-z0-9_.-]+", "_", text)
    return text.strip("_") or "sample"


def fit_frames(feat: torch.Tensor, frames: int) -> Tuple[torch.Tensor, int, str]:
    """Pad/crop [n_mels, T] to fixed frames.

    Padding is appended at the end because the HLS kernel uses input_length to
    ignore padded frames. Longer features are center-cropped.
    """
    if feat.dim() != 2:
        raise ValueError(f"Expected [n_mels, T], got {tuple(feat.shape)}")
    t = int(feat.shape[1])
    if t == frames:
        return feat.contiguous(), frames, "none"
    if t < frames:
        out = torch.zeros((feat.shape[0], frames), dtype=feat.dtype)
        out[:, :t] = feat
        return out, t, f"pad_right_{frames - t}"
    start = (t - frames) // 2
    return feat[:, start : start + frames].contiguous(), frames, f"center_crop_{t - frames}"


def quantize_input(feat: torch.Tensor, scale: float) -> Tuple[np.ndarray, float]:
    if scale <= 0:
        raise ValueError("input_scale must be positive")
    q_unclipped = torch.round(feat / scale)
    saturated = ((q_unclipped > 127) | (q_unclipped < -127)).float().mean().item()
    q = q_unclipped.clamp(-127, 127).to(torch.int8).cpu().numpy()
    return q, float(saturated)


def c_1d(values: Sequence[Any], converter=str, per_line: int = 16, indent: str = "    ") -> str:
    vals = [converter(v) for v in values]
    lines = []
    for i in range(0, len(vals), per_line):
        lines.append(indent + ", ".join(vals[i : i + per_line]))
    return "{\n" + ",\n".join(lines) + "\n}"


def c_2d(arr: np.ndarray, converter=str, per_line: int = 16, indent: str = "    ") -> str:
    rows = []
    for row in arr:
        block = c_1d(row.tolist(), converter=converter, per_line=per_line, indent=indent + "    ")
        block = "\n".join(indent + line if i == 0 else indent + line for i, line in enumerate(block.splitlines()))
        rows.append(block)
    return "{\n" + ",\n".join(rows) + "\n}"


@dataclass
class Candidate:
    wav_path: str
    true_label: int
    true_name: str
    feat_fixed: torch.Tensor
    input_length: int
    frame_action: str
    qat_logits: np.ndarray
    qat_probs: np.ndarray
    qat_pred: int
    confidence: float
    correct: bool


def load_model_and_ckpt(module, ckpt_path: Path, device: torch.device):
    ckpt = torch_load_compat(ckpt_path, map_location=str(device))
    model_type = str(ckpt.get("model_type", ""))
    class_names = list(ckpt["class_names"])

    if "qat" in model_type.lower() or "weight_bits" in ckpt:
        model = module.TinyTCNQAT(
            num_classes=len(class_names),
            n_mels=int(ckpt.get("n_mels", 40)),
            width=int(ckpt.get("width", 12)),
            num_blocks=int(ckpt.get("tcn_blocks", 4)),
            kernel_size=int(ckpt.get("tcn_kernel_size", 5)),
            expansion=int(ckpt.get("tcn_expansion", 2)),
            dropout=float(ckpt.get("dropout", 0.0)),
            weight_bits=int(ckpt.get("weight_bits", 8)),
            act_bits=int(ckpt.get("act_bits", 8)),
        ).to(device)
    else:
        model = module.TinyTCN(
            num_classes=len(class_names),
            n_mels=int(ckpt.get("n_mels", 40)),
            width=int(ckpt.get("width", 12)),
            num_blocks=int(ckpt.get("tcn_blocks", 4)),
            kernel_size=int(ckpt.get("tcn_kernel_size", 5)),
            expansion=int(ckpt.get("tcn_expansion", 2)),
            dropout=float(ckpt.get("dropout", 0.0)),
        ).to(device)

    model.load_state_dict(ckpt["model"])
    model.eval()
    return model, ckpt


@torch.no_grad()
def evaluate_candidate(model, feat_fixed: torch.Tensor, input_length: int, device: torch.device):
    x = feat_fixed.unsqueeze(0).unsqueeze(0).to(device)
    lengths = torch.tensor([input_length], dtype=torch.long, device=device)
    logits = model(x, lengths).squeeze(0)
    probs = torch.softmax(logits, dim=0)
    pred = int(torch.argmax(logits).item())
    return (
        logits.detach().cpu().numpy().astype(np.float64),
        probs.detach().cpu().numpy().astype(np.float64),
        pred,
        float(probs[pred].item()),
    )


def choose_candidates(
    per_class: Dict[int, List[Candidate]],
    samples_per_class: int,
    selection: str,
    only_correct: bool,
    rng: random.Random,
) -> List[Candidate]:
    selected: List[Candidate] = []
    for label in sorted(per_class):
        pool = per_class[label]
        correct_pool = [x for x in pool if x.correct]
        if only_correct and len(correct_pool) >= samples_per_class:
            pool = correct_pool
        elif only_correct and correct_pool:
            print(
                f"[WARN] Class {label}: only {len(correct_pool)} correct candidates; "
                "filling remaining slots from all candidates."
            )
            wrong = [x for x in pool if not x.correct]
            pool = correct_pool + wrong
        elif only_correct and not correct_pool:
            print(f"[WARN] Class {label}: no correctly predicted candidates; using best available samples.")

        if selection == "easiest":
            pool = sorted(pool, key=lambda x: (x.correct, x.confidence), reverse=True)
        elif selection == "hardest":
            # Correct but low-confidence samples first; useful after the basic board test works.
            pool = sorted(pool, key=lambda x: (not x.correct, x.confidence))
        elif selection == "random":
            pool = list(pool)
            rng.shuffle(pool)
        else:
            raise ValueError(f"Unsupported selection: {selection}")

        if len(pool) < samples_per_class:
            raise RuntimeError(
                f"Class {label} contains only {len(pool)} candidates, "
                f"but samples_per_class={samples_per_class}."
            )
        selected.extend(pool[:samples_per_class])
    return selected


def write_header(
    path: Path,
    selected: List[Candidate],
    q_inputs: np.ndarray,
    input_lengths: np.ndarray,
    true_labels: np.ndarray,
    qat_preds: np.ndarray,
    qat_logits_q20: np.ndarray,
    class_names: List[str],
    input_scale: float,
    n_mels: int,
    frames: int,
):
    n = len(selected)
    names = [sanitize_name(Path(x.wav_path).stem) for x in selected]
    wavs = [Path(x.wav_path).as_posix() for x in selected]

    lines = [
        "#pragma once",
        "#include <stdint.h>",
        "",
        f"#define TV_NUM_SAMPLES {n}",
        f"#define TV_N_MELS {n_mels}",
        f"#define TV_IN_T {frames}",
        f"#define TV_INPUT_SIZE {n_mels * frames}",
        f"#define TV_N_CLASSES {len(class_names)}",
        f"#define TV_INPUT_SCALE ({input_scale:.12g}f)",
        "",
        "static const char *TV_CLASS_NAMES[TV_N_CLASSES] = {",
        "    " + ", ".join(json.dumps(x) for x in class_names),
        "};",
        "",
        "static const char *TV_SAMPLE_NAMES[TV_NUM_SAMPLES] = {",
        "    " + ", ".join(json.dumps(x) for x in names),
        "};",
        "",
        "static const char *TV_WAV_PATHS[TV_NUM_SAMPLES] = {",
        "    " + ",\n    ".join(json.dumps(x) for x in wavs),
        "};",
        "",
        "static const int32_t TV_INPUT_LENGTHS[TV_NUM_SAMPLES] = "
        + c_1d(input_lengths, converter=lambda x: str(int(x)), per_line=16)
        + ";",
        "",
        "static const int32_t TV_TRUE_LABELS[TV_NUM_SAMPLES] = "
        + c_1d(true_labels, converter=lambda x: str(int(x)), per_line=16)
        + ";",
        "",
        "static const int32_t TV_QAT_PRED_LABELS[TV_NUM_SAMPLES] = "
        + c_1d(qat_preds, converter=lambda x: str(int(x)), per_line=16)
        + ";",
        "",
        "/* QAT software logits converted to Q12.20 for convenient comparison. */",
        "static const int32_t TV_QAT_LOGITS_Q20[TV_NUM_SAMPLES][TV_N_CLASSES] = "
        + c_2d(qat_logits_q20, converter=lambda x: str(int(x)), per_line=10)
        + ";",
        "",
        "/* Flattening order is input[m * TV_IN_T + t], matching the HLS kernel. */",
        "static const int8_t TV_INPUTS[TV_NUM_SAMPLES][TV_INPUT_SIZE] = "
        + c_2d(q_inputs, converter=lambda x: str(int(x)), per_line=20)
        + ";",
        "",
    ]
    path.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate Tiny-TCN FPGA test vectors")
    parser.add_argument("--training_script", required=True, help="Path to tiny_tcn_kws_qat_fpga.py")
    parser.add_argument("--ckpt", required=True, help="best_qat.pt or best.pt")
    parser.add_argument("--data_dir", required=True, help="Google Speech Commands root")
    parser.add_argument("--out_dir", default="fpga_test_vectors")
    parser.add_argument("--samples_per_class", type=int, default=1)
    parser.add_argument("--selection", choices=["easiest", "hardest", "random"], default="easiest")
    parser.add_argument("--only_correct", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--input_scale", type=float, default=1.0 / 32.0)
    parser.add_argument("--frames", type=int, default=101)
    parser.add_argument("--max_candidates_per_class", type=int, default=0, help="0 means all test samples")
    parser.add_argument("--device", default="", help="cuda, cpu, or empty for auto")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    if args.samples_per_class < 1:
        raise ValueError("samples_per_class must be >= 1")

    rng = random.Random(args.seed)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    training_script = Path(args.training_script).resolve()
    ckpt_path = Path(args.ckpt).resolve()
    out_dir = Path(args.out_dir).resolve()
    samples_dir = out_dir / "samples"
    out_dir.mkdir(parents=True, exist_ok=True)
    samples_dir.mkdir(parents=True, exist_ok=True)

    module = import_training_module(training_script)
    device = torch.device(args.device if args.device else ("cuda" if torch.cuda.is_available() else "cpu"))
    model, ckpt = load_model_and_ckpt(module, ckpt_path, device)
    class_names = list(ckpt["class_names"])
    n_mels = int(ckpt.get("n_mels", 40))
    sample_rate = int(ckpt.get("sample_rate", 16000))

    _, _, test_samples, split_class_names = module.scan_gscd_official_split(
        args.data_dir,
        keywords=class_names,
    )
    if list(split_class_names) != class_names:
        raise RuntimeError(f"Class-order mismatch: checkpoint={class_names}, dataset={split_class_names}")

    by_class_paths: Dict[int, List[Tuple[str, int]]] = {i: [] for i in range(len(class_names))}
    for item in test_samples:
        by_class_paths[item[1]].append(item)
    for label in by_class_paths:
        by_class_paths[label] = sorted(by_class_paths[label], key=lambda x: x[0])
        if args.max_candidates_per_class > 0:
            by_class_paths[label] = by_class_paths[label][: args.max_candidates_per_class]

    extractor_ds = module.SpeechCommandDataset(
        [], sample_rate=sample_rate, n_mels=n_mels, train=False, max_seconds=None
    )

    per_class: Dict[int, List[Candidate]] = {i: [] for i in range(len(class_names))}
    print(f"[INFO] Evaluating test candidates on {device}...")
    for label in range(len(class_names)):
        paths = by_class_paths[label]
        for idx, (wav_path, true_label) in enumerate(paths, start=1):
            extractor_ds.samples = [(wav_path, true_label)]
            feat, _, _ = extractor_ds[0]
            feat_fixed, valid_length, action = fit_frames(feat, args.frames)
            logits, probs, pred, conf = evaluate_candidate(model, feat_fixed, valid_length, device)
            per_class[label].append(
                Candidate(
                    wav_path=wav_path,
                    true_label=true_label,
                    true_name=class_names[true_label],
                    feat_fixed=feat_fixed.cpu(),
                    input_length=valid_length,
                    frame_action=action,
                    qat_logits=logits,
                    qat_probs=probs,
                    qat_pred=pred,
                    confidence=conf,
                    correct=(pred == true_label),
                )
            )
        correct_count = sum(x.correct for x in per_class[label])
        print(
            f"[INFO] {class_names[label]:>8s}: candidates={len(paths)}, "
            f"correct={correct_count}"
        )

    selected = choose_candidates(
        per_class,
        samples_per_class=args.samples_per_class,
        selection=args.selection,
        only_correct=args.only_correct,
        rng=rng,
    )

    q_inputs_list: List[np.ndarray] = []
    input_lengths: List[int] = []
    true_labels: List[int] = []
    qat_preds: List[int] = []
    qat_logits: List[np.ndarray] = []
    rows: List[Dict[str, Any]] = []

    for sample_idx, item in enumerate(selected):
        q_2d, sat_fraction = quantize_input(item.feat_fixed, args.input_scale)
        q_flat = np.ascontiguousarray(q_2d.reshape(-1), dtype=np.int8)
        q_inputs_list.append(q_flat)
        input_lengths.append(item.input_length)
        true_labels.append(item.true_label)
        qat_preds.append(item.qat_pred)
        qat_logits.append(item.qat_logits)

        safe = f"{sample_idx:02d}_{item.true_name}_{sanitize_name(Path(item.wav_path).stem)}"
        q_flat.tofile(samples_dir / f"{safe}.bin")
        np.savetxt(samples_dir / f"{safe}.txt", q_2d, fmt="%d")
        np.save(samples_dir / f"{safe}_logmel_float.npy", item.feat_fixed.numpy().astype(np.float32))

        rows.append(
            {
                "sample_index": sample_idx,
                "sample_name": safe,
                "wav_path": Path(item.wav_path).as_posix(),
                "true_label": item.true_label,
                "true_name": item.true_name,
                "qat_pred": item.qat_pred,
                "qat_pred_name": class_names[item.qat_pred],
                "qat_correct": int(item.correct),
                "qat_confidence": item.confidence,
                "input_length": item.input_length,
                "frame_action": item.frame_action,
                "input_scale": args.input_scale,
                "input_int8_min": int(q_flat.min()),
                "input_int8_max": int(q_flat.max()),
                "input_saturation_fraction": sat_fraction,
                "bin_file": f"samples/{safe}.bin",
                "txt_file": f"samples/{safe}.txt",
            }
        )

    q_inputs = np.stack(q_inputs_list).astype(np.int8)
    input_lengths_np = np.asarray(input_lengths, dtype=np.int32)
    true_labels_np = np.asarray(true_labels, dtype=np.int32)
    qat_preds_np = np.asarray(qat_preds, dtype=np.int32)
    qat_logits_np = np.stack(qat_logits).astype(np.float64)
    qat_logits_q20 = np.clip(
        np.rint(qat_logits_np * (1 << 20)),
        np.iinfo(np.int32).min,
        np.iinfo(np.int32).max,
    ).astype(np.int32)

    write_header(
        out_dir / "test_vectors.h",
        selected,
        q_inputs,
        input_lengths_np,
        true_labels_np,
        qat_preds_np,
        qat_logits_q20,
        class_names,
        args.input_scale,
        n_mels,
        args.frames,
    )

    csv_fields = list(rows[0].keys())
    with (out_dir / "test_vectors.csv").open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=csv_fields)
        writer.writeheader()
        writer.writerows(rows)

    metadata = {
        "training_script": str(training_script),
        "checkpoint": str(ckpt_path),
        "checkpoint_model_type": ckpt.get("model_type", "unknown"),
        "class_names": class_names,
        "sample_rate": sample_rate,
        "n_mels": n_mels,
        "frames": args.frames,
        "input_scale": args.input_scale,
        "quantization": "q=clip(round(normalized_logmel/input_scale),-127,127)",
        "flatten_order": "input[m * frames + t]",
        "selection": args.selection,
        "only_correct": args.only_correct,
        "samples_per_class": args.samples_per_class,
        "samples": [],
    }
    for row, item in zip(rows, selected):
        sample_meta = dict(row)
        sample_meta["qat_logits"] = item.qat_logits.tolist()
        sample_meta["qat_probabilities"] = item.qat_probs.tolist()
        metadata["samples"].append(sample_meta)
    (out_dir / "test_vectors.json").write_text(
        json.dumps(metadata, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    np.savez_compressed(
        out_dir / "test_vectors.npz",
        inputs_int8=q_inputs,
        input_lengths=input_lengths_np,
        true_labels=true_labels_np,
        qat_pred_labels=qat_preds_np,
        qat_logits=qat_logits_np.astype(np.float32),
        qat_logits_q20=qat_logits_q20,
        input_scale=np.asarray([args.input_scale], dtype=np.float32),
    )

    print("\n[INFO] Generated:")
    for filename in ["test_vectors.h", "test_vectors.csv", "test_vectors.json", "test_vectors.npz"]:
        print("  ", out_dir / filename)
    print(f"[INFO] Raw sample files: {samples_dir}")
    print(f"[INFO] Samples: {len(selected)} ({args.samples_per_class} per class)")
    print(f"[INFO] Fixed input shape: [{n_mels}, {args.frames}], flatten=m*frames+t")
    print(f"[INFO] Input scale: {args.input_scale:.12g}")
    print("[IMPORTANT] Regenerate weights.h with the same input_scale and fold it into STEM_MUL.")


if __name__ == "__main__":
    main()
