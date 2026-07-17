#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
TinyDS-CNN for Google Speech Commands keyword spotting.

Features
--------
1. PyTorch + torchaudio implementation.
2. Lightweight depthwise-separable CNN for edge devices.
3. Supports variable-length .wav files by padding log-mel features per batch.
4. Automatically scans a dataset arranged as:

   GSCD/
     left/*.wav
     right/*.wav
     ...

   It also supports the older structure:

   GSCD/
     clean/
       left/*.wav
       right/*.wav
       ...

Example
-------
python tiny_dscnn_kws_pytorch.py --mode train --data_dir "D:\\gzp\\post_grats\\voice_recog\\dataset\\GSCD" --epochs 60
python tiny_dscnn_kws_pytorch.py --mode infer --wav_path test.wav --ckpt runs_tiny_kws/best.pt
python tiny_dscnn_kws_pytorch.py --mode export --ckpt runs_tiny_kws/best.pt
"""

import argparse
import json
import random
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchaudio
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm


# -------------------------
# Reproducibility
# -------------------------
def set_seed(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


# -------------------------
# Dataset scanning
# -------------------------
def resolve_dataset_base(data_dir: str) -> Path:
    """Return root folder that directly contains keyword folders.

    Supports both:
      data_dir/keyword/*.wav
      data_dir/clean/keyword/*.wav
    """
    root = Path(data_dir)
    clean_root = root / "clean"
    if clean_root.exists() and clean_root.is_dir():
        clean_subdirs = [p for p in clean_root.iterdir() if p.is_dir()]
        if clean_subdirs:
            return clean_root
    return root


def scan_gscd(data_dir: str, keywords: Sequence[str] | None = None) -> Tuple[List[Tuple[str, int]], List[str]]:
    """Scan keyword folders and return (wav_path, label_id) samples and class names."""
    base = resolve_dataset_base(data_dir)
    if not base.exists():
        raise FileNotFoundError(f"Dataset directory not found: {base}")

    if keywords is None or len(keywords) == 0:
        class_names = []
        for p in sorted(base.iterdir(), key=lambda x: x.name.lower()):
            if p.is_dir() and len(list(p.rglob("*.wav"))) > 0:
                class_names.append(p.name)
    else:
        class_names = list(keywords)

    if len(class_names) == 0:
        raise RuntimeError(f"No keyword folders with .wav files found in: {base}")

    samples: List[Tuple[str, int]] = []
    for label, name in enumerate(class_names):
        keyword_dir = base / name
        if not keyword_dir.exists():
            raise FileNotFoundError(f"Keyword folder not found: {keyword_dir}")
        wavs = sorted(keyword_dir.rglob("*.wav"))
        if len(wavs) == 0:
            raise RuntimeError(f"No .wav files found in: {keyword_dir}")
        samples.extend([(str(w), label) for w in wavs])
        print(f"[INFO] {name:>12s}: {len(wavs)} wav files")

    print(f"[INFO] Base directory : {base}")
    print(f"[INFO] Num classes    : {len(class_names)}")
    print(f"[INFO] Num wav files  : {len(samples)}")
    print(f"[INFO] Class names    : {class_names}")
    return samples, class_names


# -------------------------
# Audio frontend
# -------------------------
class LogMelExtractor(nn.Module):
    """Log-mel feature extractor.

    This module is used inside the Dataset, not inside the CNN.
    For edge deployment, the CNN input is [1, n_mels, time_frames].
    """

    def __init__(
        self,
        sample_rate: int = 16000,
        n_mels: int = 40,
        n_fft: int = 400,
        win_length: int = 400,
        hop_length: int = 160,
        f_min: float = 20.0,
        f_max: float = 7600.0,
    ) -> None:
        super().__init__()
        self.mel = torchaudio.transforms.MelSpectrogram(
            sample_rate=sample_rate,
            n_fft=n_fft,
            win_length=win_length,
            hop_length=hop_length,
            f_min=f_min,
            f_max=f_max,
            n_mels=n_mels,
            power=2.0,
            center=True,
            pad_mode="reflect",
        )
        self.to_db = torchaudio.transforms.AmplitudeToDB(stype="power", top_db=80)

    @torch.no_grad()
    def forward(self, wav: torch.Tensor) -> torch.Tensor:
        """wav: [num_samples], return normalized log-mel: [n_mels, time]."""
        if wav.dim() == 1:
            wav = wav.unsqueeze(0)  # [1, time]
        mel = self.mel(wav)  # [1, n_mels, time]
        logmel = self.to_db(mel).squeeze(0)  # [n_mels, time]

        # Per-utterance CMVN. Padding value 0 then corresponds roughly to mean feature value.
        mean = logmel.mean()
        std = logmel.std().clamp_min(1e-5)
        logmel = (logmel - mean) / std
        return logmel


class SpeechCommandDataset(Dataset):
    def __init__(
        self,
        samples: Sequence[Tuple[str, int]],
        sample_rate: int = 16000,
        n_mels: int = 40,
        train: bool = False,
        max_seconds: float | None = None,
    ) -> None:
        self.samples = list(samples)
        self.sample_rate = sample_rate
        self.train = train
        self.max_samples = None if max_seconds is None else int(max_seconds * sample_rate)
        self.extractor = LogMelExtractor(sample_rate=sample_rate, n_mels=n_mels)
        self._resamplers: Dict[int, torchaudio.transforms.Resample] = {}

    def __len__(self) -> int:
        return len(self.samples)

    def _resample_if_needed(self, wav: torch.Tensor, sr: int) -> torch.Tensor:
        if sr == self.sample_rate:
            return wav
        if sr not in self._resamplers:
            self._resamplers[sr] = torchaudio.transforms.Resample(sr, self.sample_rate)
        return self._resamplers[sr](wav)

    def _augment_waveform(self, wav: torch.Tensor) -> torch.Tensor:
        # Very cheap augmentations; they improve robustness but do not affect edge inference cost.
        if random.random() < 0.5:
            gain = random.uniform(0.7, 1.3)
            wav = wav * gain

        if random.random() < 0.5 and wav.numel() > 1:
            max_shift = int(0.10 * self.sample_rate)  # +/-100 ms at 16 kHz
            shift = random.randint(-max_shift, max_shift)
            wav = torch.roll(wav, shifts=shift, dims=0)

        if random.random() < 0.25:
            noise = torch.randn_like(wav) * random.uniform(0.001, 0.006)
            wav = wav + noise

        return wav.clamp(-1.0, 1.0)

    def _random_crop_if_needed(self, wav: torch.Tensor) -> torch.Tensor:
        # Not required for variable-length support. This is only a safety option
        # if some files are very long and would slow training.
        if self.max_samples is None or wav.numel() <= self.max_samples:
            return wav
        if self.train:
            start = random.randint(0, wav.numel() - self.max_samples)
        else:
            start = max(0, (wav.numel() - self.max_samples) // 2)
        return wav[start : start + self.max_samples]

    def _spec_augment(self, feat: torch.Tensor) -> torch.Tensor:
        # feat: [n_mels, time]. Masking with 0 is natural after CMVN.
        n_mels, time_steps = feat.shape
        if time_steps > 12 and random.random() < 0.35:
            width = random.randint(1, max(1, min(10, time_steps // 8)))
            start = random.randint(0, time_steps - width)
            feat[:, start : start + width] = 0.0
        if n_mels > 8 and random.random() < 0.25:
            width = random.randint(1, max(1, min(6, n_mels // 6)))
            start = random.randint(0, n_mels - width)
            feat[start : start + width, :] = 0.0
        return feat

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, int, str]:
        wav_path, label = self.samples[idx]
        wav, sr = torchaudio.load(wav_path)  # [channels, time]
        wav = self._resample_if_needed(wav, sr)
        wav = wav.mean(dim=0)  # mono: [time]
        wav = self._random_crop_if_needed(wav)

        if self.train:
            wav = self._augment_waveform(wav)

        feat = self.extractor(wav)  # [n_mels, time]
        if self.train:
            feat = self._spec_augment(feat)
        return feat, label, wav_path


def collate_logmels(batch: Sequence[Tuple[torch.Tensor, int, str]]):
    """Pad variable-length log-mel features to the longest time length in a batch."""
    feats, labels, paths = zip(*batch)
    n_mels = feats[0].shape[0]
    max_t = max(f.shape[1] for f in feats)
    x = torch.zeros(len(feats), 1, n_mels, max_t, dtype=torch.float32)
    lengths = torch.zeros(len(feats), dtype=torch.long)

    for i, feat in enumerate(feats):
        t = feat.shape[1]
        x[i, 0, :, :t] = feat
        lengths[i] = t

    y = torch.tensor(labels, dtype=torch.long)
    return x, y, lengths, list(paths)


# -------------------------
# Tiny DS-CNN model
# -------------------------
class DSConvBlock(nn.Module):
    """Depthwise separable convolution block.

    Standard Conv2d cost:  K*K*Cin*Cout*H*W
    DSConv cost:           K*K*Cin*H*W + Cin*Cout*H*W
    """

    def __init__(self, in_ch: int, out_ch: int, stride: Tuple[int, int] = (1, 1)) -> None:
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_ch, in_ch, kernel_size=3, stride=stride, padding=1, groups=in_ch, bias=False),
            nn.BatchNorm2d(in_ch),
            nn.ReLU(inplace=True),
            nn.Conv2d(in_ch, out_ch, kernel_size=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class TinyDSCNN(nn.Module):
    """Small keyword spotting network.

    Input : [B, 1, n_mels, T]
    Output: logits [B, num_classes]
    T can be variable because AdaptiveAvgPool2d removes the time dimension.
    """

    def __init__(self, num_classes: int, width: int = 16, dropout: float = 0.1) -> None:
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1, width, kernel_size=5, stride=(2, 2), padding=2, bias=False),
            nn.BatchNorm2d(width),
            nn.ReLU(inplace=True),
            DSConvBlock(width, width + 8, stride=(1, 1)),
            DSConvBlock(width + 8, width * 2, stride=(2, 2)),
            DSConvBlock(width * 2, width * 3, stride=(1, 2)),
            DSConvBlock(width * 3, width * 4, stride=(1, 1)),
        )
        self.pool = nn.AdaptiveAvgPool2d((1, 1))
        self.classifier = nn.Sequential(
            nn.Dropout(p=dropout),
            nn.Linear(width * 4, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.features(x)
        x = self.pool(x).flatten(1)
        logits = self.classifier(x)
        return logits


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


# -------------------------
# Train / evaluate
# -------------------------
def make_loaders(args):
    keywords = [k.strip() for k in args.keywords.split(",")] if args.keywords else None
    samples, class_names = scan_gscd(args.data_dir, keywords=keywords)

    labels = [label for _, label in samples]
    train_val, test = train_test_split(
        samples,
        test_size=args.test_ratio,
        random_state=args.seed,
        stratify=labels,
    )
    train_val_labels = [label for _, label in train_val]
    val_ratio_adjusted = args.val_ratio / max(1e-6, 1.0 - args.test_ratio)
    train, val = train_test_split(
        train_val,
        test_size=val_ratio_adjusted,
        random_state=args.seed,
        stratify=train_val_labels,
    )

    train_ds = SpeechCommandDataset(
        train,
        sample_rate=args.sample_rate,
        n_mels=args.n_mels,
        train=True,
        max_seconds=args.max_seconds,
    )
    val_ds = SpeechCommandDataset(
        val,
        sample_rate=args.sample_rate,
        n_mels=args.n_mels,
        train=False,
        max_seconds=args.max_seconds,
    )
    test_ds = SpeechCommandDataset(
        test,
        sample_rate=args.sample_rate,
        n_mels=args.n_mels,
        train=False,
        max_seconds=args.max_seconds,
    )

    common = dict(
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        pin_memory=torch.cuda.is_available(),
        collate_fn=collate_logmels,
    )
    train_loader = DataLoader(train_ds, shuffle=True, drop_last=False, **common)
    val_loader = DataLoader(val_ds, shuffle=False, drop_last=False, **common)
    test_loader = DataLoader(test_ds, shuffle=False, drop_last=False, **common)
    return train_loader, val_loader, test_loader, class_names


@torch.no_grad()
def evaluate(model: nn.Module, loader: DataLoader, device: torch.device):
    model.eval()
    total_loss = 0.0
    total = 0
    correct = 0
    all_preds: List[int] = []
    all_labels: List[int] = []

    for x, y, _, _ in loader:
        x = x.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)
        logits = model(x)
        loss = F.cross_entropy(logits, y)
        pred = logits.argmax(dim=1)

        bs = y.size(0)
        total_loss += loss.item() * bs
        total += bs
        correct += (pred == y).sum().item()
        all_preds.extend(pred.cpu().tolist())
        all_labels.extend(y.cpu().tolist())

    return total_loss / max(1, total), correct / max(1, total), all_preds, all_labels


def train(args) -> None:
    set_seed(args.seed)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    train_loader, val_loader, test_loader, class_names = make_loaders(args)
    device = torch.device(args.device if args.device else ("cuda" if torch.cuda.is_available() else "cpu"))

    model = TinyDSCNN(num_classes=len(class_names), width=args.width, dropout=args.dropout).to(device)
    print(model)
    print(f"[INFO] Trainable parameters: {count_parameters(model):,}")
    print(f"[INFO] Device: {device}")

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)

    best_val_acc = 0.0
    history = []

    for epoch in range(1, args.epochs + 1):
        model.train()
        running_loss = 0.0
        running_total = 0
        running_correct = 0

        pbar = tqdm(train_loader, desc=f"Epoch {epoch:03d}/{args.epochs}", ncols=100)
        for x, y, _, _ in pbar:
            x = x.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)
            logits = model(x)
            loss = F.cross_entropy(logits, y)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
            optimizer.step()

            pred = logits.argmax(dim=1)
            bs = y.size(0)
            running_loss += loss.item() * bs
            running_total += bs
            running_correct += (pred == y).sum().item()
            pbar.set_postfix(
                loss=f"{running_loss / max(1, running_total):.4f}",
                acc=f"{running_correct / max(1, running_total):.4f}",
            )

        scheduler.step()

        train_loss = running_loss / max(1, running_total)
        train_acc = running_correct / max(1, running_total)
        val_loss, val_acc, _, _ = evaluate(model, val_loader, device)
        row = {
            "epoch": epoch,
            "train_loss": train_loss,
            "train_acc": train_acc,
            "val_loss": val_loss,
            "val_acc": val_acc,
            "lr": optimizer.param_groups[0]["lr"],
        }
        history.append(row)
        print(
            f"Epoch {epoch:03d}: "
            f"train_loss={train_loss:.4f} train_acc={train_acc:.4f} "
            f"val_loss={val_loss:.4f} val_acc={val_acc:.4f}"
        )

        ckpt = {
            "model": model.state_dict(),
            "class_names": class_names,
            "sample_rate": args.sample_rate,
            "n_mels": args.n_mels,
            "width": args.width,
            "dropout": args.dropout,
            "epoch": epoch,
            "val_acc": val_acc,
        }
        torch.save(ckpt, out_dir / "last.pt")
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            torch.save(ckpt, out_dir / "best.pt")
            print(f"[INFO] Saved best checkpoint: val_acc={best_val_acc:.4f}")

        with open(out_dir / "history.json", "w", encoding="utf-8") as f:
            json.dump(history, f, indent=2, ensure_ascii=False)

    # Final test with the best checkpoint.
    print("[INFO] Loading best checkpoint for test evaluation...")
    best = torch.load(out_dir / "best.pt", map_location=device)
    model.load_state_dict(best["model"])
    test_loss, test_acc, preds, targets = evaluate(model, test_loader, device)
    print(f"[TEST] loss={test_loss:.4f}, acc={test_acc:.4f}")

    report = classification_report(targets, preds, target_names=class_names, digits=4)
    cm = confusion_matrix(targets, preds).tolist()
    print(report)

    with open(out_dir / "test_report.txt", "w", encoding="utf-8") as f:
        f.write(f"test_loss={test_loss:.6f}\n")
        f.write(f"test_acc={test_acc:.6f}\n\n")
        f.write(report)
        f.write("\nConfusion matrix:\n")
        f.write(json.dumps(cm, indent=2, ensure_ascii=False))

    with open(out_dir / "labels.json", "w", encoding="utf-8") as f:
        json.dump({str(i): name for i, name in enumerate(class_names)}, f, indent=2, ensure_ascii=False)


# -------------------------
# Inference / export
# -------------------------
def load_model_from_ckpt(ckpt_path: str, device: torch.device) -> Tuple[TinyDSCNN, Dict]:
    ckpt = torch.load(ckpt_path, map_location=device)
    class_names = ckpt["class_names"]
    model = TinyDSCNN(
        num_classes=len(class_names),
        width=int(ckpt.get("width", 16)),
        dropout=float(ckpt.get("dropout", 0.0)),
    ).to(device)
    model.load_state_dict(ckpt["model"])
    model.eval()
    return model, ckpt


@torch.no_grad()
def infer(args) -> None:
    device = torch.device(args.device if args.device else ("cuda" if torch.cuda.is_available() else "cpu"))
    model, ckpt = load_model_from_ckpt(args.ckpt, device)
    class_names = ckpt["class_names"]
    sample_rate = int(ckpt.get("sample_rate", args.sample_rate))
    n_mels = int(ckpt.get("n_mels", args.n_mels))

    dataset = SpeechCommandDataset(
        [(args.wav_path, 0)],
        sample_rate=sample_rate,
        n_mels=n_mels,
        train=False,
        max_seconds=args.max_seconds,
    )
    feat, _, _ = dataset[0]
    x = feat.unsqueeze(0).unsqueeze(0).to(device)  # [1, 1, n_mels, time]
    logits = model(x)
    prob = logits.softmax(dim=1).squeeze(0).cpu()
    topk = min(args.topk, len(class_names))
    values, indices = prob.topk(topk)

    print(f"[INFO] wav: {args.wav_path}")
    for p, idx in zip(values.tolist(), indices.tolist()):
        print(f"{class_names[idx]:>12s}: {p:.4f}")


def export(args) -> None:
    device = torch.device("cpu")
    model, ckpt = load_model_from_ckpt(args.ckpt, device)
    n_mels = int(ckpt.get("n_mels", args.n_mels))
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    dummy = torch.randn(1, 1, n_mels, 101)

    # TorchScript: simple to use on many edge-side PyTorch runtimes.
    traced = torch.jit.trace(model, dummy)
    ts_path = out_dir / "tiny_dscnn_kws.torchscript.pt"
    traced.save(str(ts_path))
    print(f"[INFO] Saved TorchScript model: {ts_path}")

    # ONNX: convenient for ONNX Runtime / TensorRT / some NPU toolchains.
    onnx_path = out_dir / "tiny_dscnn_kws.onnx"
    try:
        torch.onnx.export(
            model,
            dummy,
            str(onnx_path),
            input_names=["input"],
            output_names=["logits"],
            dynamic_axes={"input": {0: "batch", 3: "time"}, "logits": {0: "batch"}},
            opset_version=13,
        )
        print(f"[INFO] Saved ONNX model: {onnx_path}")
    except Exception as exc:
        print(f"[WARN] ONNX export failed: {exc}")

    with open(out_dir / "export_meta.json", "w", encoding="utf-8") as f:
        json.dump(
            {
                "class_names": ckpt["class_names"],
                "sample_rate": int(ckpt.get("sample_rate", args.sample_rate)),
                "n_mels": n_mels,
                "input_shape": "[batch, 1, n_mels, time]",
                "feature": "per-utterance normalized log-mel spectrogram",
            },
            f,
            indent=2,
            ensure_ascii=False,
        )


# -------------------------
# CLI
# -------------------------
def build_argparser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Tiny PyTorch DS-CNN for keyword spotting")
    parser.add_argument("--mode", choices=["train", "infer", "export"], default="train")
    parser.add_argument("--data_dir", default=r"D:\gzp\post_grats\voice_recog\dataset\GSCD")
    parser.add_argument("--out_dir", default="runs_tiny_kws")
    parser.add_argument("--ckpt", default="runs_tiny_kws/best.pt")
    parser.add_argument("--wav_path", default="")
    parser.add_argument("--keywords", default="", help="Optional comma-separated class order, e.g. left,right,up,down,yes,no,stop,go,on,off")

    parser.add_argument("--sample_rate", type=int, default=16000)
    parser.add_argument("--n_mels", type=int, default=40)
    parser.add_argument("--max_seconds", type=float, default=None, help="Optional max audio length. None means true variable length.")

    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight_decay", type=float, default=1e-4)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--width", type=int, default=16, help="Model width. 16 is tiny; 24 is still small but more accurate.")
    parser.add_argument("--val_ratio", type=float, default=0.10)
    parser.add_argument("--test_ratio", type=float, default=0.10)
    parser.add_argument("--num_workers", type=int, default=0, help="Use 0 on Windows if DataLoader has issues.")
    parser.add_argument("--device", default="", help="cuda, cpu, or empty for auto")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--topk", type=int, default=5)
    return parser


def main() -> None:
    args = build_argparser().parse_args()
    if args.mode == "train":
        train(args)
    elif args.mode == "infer":
        if not args.wav_path:
            raise ValueError("--wav_path is required for infer mode")
        infer(args)
    elif args.mode == "export":
        export(args)
    else:
        raise ValueError(f"Unknown mode: {args.mode}")


if __name__ == "__main__":
    main()
