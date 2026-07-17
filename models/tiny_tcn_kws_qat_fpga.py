#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
TinyTCN for Google Speech Commands keyword spotting.

This script is designed for remote training on AutoDL/Linux and local training on Windows.

Main features
-------------
1. PyTorch + torchaudio implementation.
2. Optional automatic Google Speech Commands Dataset download and extraction.
3. Lightweight dilated temporal convolutional network for edge devices.
4. Supports variable-length .wav files by padding log-mel features per batch.
5. Supports official Google Speech Commands validation/testing splits when available.

Supported dataset layouts
-------------------------
A. Official downloaded Google Speech Commands layout:

   GSCD/
     validation_list.txt
     testing_list.txt
     left/*.wav
     right/*.wav
     yes/*.wav
     ...

B. Your custom 10-keyword layout:

   GSCD/
     left/*.wav
     right/*.wav
     up/*.wav
     ...

C. Legacy clean/ layout:

   GSCD/
     clean/
       left/*.wav
       right/*.wav
       ...

Examples
--------
# AutoDL: download Speech Commands v0.02 and train only 10 keywords
python tiny_tcn_kws_pytorch_autodl.py \
  --mode train \
  --download \
  --gsc_version v0.02 \
  --data_dir /root/autodl-tmp/GSCD \
  --use_official_split \
  --epochs 60 \
  --batch_size 64 \
  --num_workers 4

# Local Windows: train from your existing folder
python tiny_tcn_kws_pytorch_autodl.py ^
  --mode train ^
  --data_dir "D:\\gzp\\post_grats\\voice_recog\\dataset\\GSCD" ^
  --epochs 60

# Inference
python tiny_tcn_kws_pytorch_autodl.py --mode infer --ckpt runs_tiny_tcn_kws/best.pt --wav_path test.wav

# Export TorchScript and ONNX for edge deployment
python tiny_tcn_kws_pytorch_autodl.py --mode export --ckpt runs_tiny_tcn_kws/best.pt
"""

import argparse
import json
import random
import tarfile
import urllib.request
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchaudio
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm


GSC_URLS = {
    "v0.01": "https://storage.googleapis.com/download.tensorflow.org/data/speech_commands_v0.01.tar.gz",
    "v0.02": "https://storage.googleapis.com/download.tensorflow.org/data/speech_commands_v0.02.tar.gz",
}

DEFAULT_KEYWORDS = "left,right,up,down,yes,no,stop,go,on,off"
IGNORE_DIRS = {"_background_noise_", "__MACOSX", ".git", ".ipynb_checkpoints"}


# -------------------------
# Reproducibility
# -------------------------
def set_seed(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


# -------------------------
# Download and extraction
# -------------------------
def parse_keywords(keywords: str) -> List[str]:
    if keywords is None:
        return []
    return [k.strip() for k in keywords.split(",") if k.strip()]


def resolve_dataset_base(data_dir: Union[str, Path]) -> Path:
    """Return the folder that directly contains keyword folders.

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


def dataset_has_keywords(data_dir: Union[str, Path], keywords: Sequence[str]) -> bool:
    base = resolve_dataset_base(data_dir)
    if not base.exists():
        return False
    if keywords:
        for keyword in keywords:
            d = base / keyword
            if not d.is_dir() or not any(d.rglob("*.wav")):
                return False
        return True
    for p in base.iterdir():
        if p.is_dir() and p.name not in IGNORE_DIRS and any(p.rglob("*.wav")):
            return True
    return False


def download_file(url: str, dst: Path, force: bool = False) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists() and not force:
        print(f"[INFO] Archive already exists, skip download: {dst}")
        return

    print(f"[INFO] Downloading:\n  {url}\n  -> {dst}")
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req) as response:
        total = int(response.headers.get("Content-Length", 0))
        with open(dst, "wb") as f, tqdm(
            total=total if total > 0 else None,
            unit="B",
            unit_scale=True,
            unit_divisor=1024,
            desc="download",
            ncols=100,
        ) as pbar:
            while True:
                chunk = response.read(1024 * 1024)
                if not chunk:
                    break
                f.write(chunk)
                pbar.update(len(chunk))
    print(f"[INFO] Download finished: {dst}")


def safe_extract_tar(tar_path: Path, dst_dir: Path) -> None:
    """Extract tar safely and prevent path traversal."""
    dst_dir = dst_dir.resolve()
    print(f"[INFO] Extracting:\n  {tar_path}\n  -> {dst_dir}")
    dst_dir.mkdir(parents=True, exist_ok=True)

    with tarfile.open(tar_path, "r:gz") as tar:
        members = tar.getmembers()
        for m in members:
            target = (dst_dir / m.name).resolve()
            if not str(target).startswith(str(dst_dir)):
                raise RuntimeError(f"Unsafe path detected in archive: {m.name}")
        for m in tqdm(members, desc="extract", ncols=100):
            tar.extract(m, path=dst_dir)
    print("[INFO] Extraction finished.")


def download_and_extract_gscd(
    data_dir: Union[str, Path],
    version: str = "v0.02",
    keywords: Optional[Sequence[str]] = None,
    force_download: bool = False,
    force_extract: bool = False,
) -> None:
    """Download and extract Google Speech Commands Dataset into data_dir.

    The official archive does not contain a top-level folder, so this function extracts
    directly into data_dir.
    """
    if version not in GSC_URLS:
        raise ValueError(f"Unsupported gsc_version={version}. Choose from {list(GSC_URLS)}")

    data_dir = Path(data_dir)
    keywords = list(keywords or [])

    if dataset_has_keywords(data_dir, keywords) and not force_extract:
        print(f"[INFO] Dataset already appears to be ready at: {data_dir}")
        print("[INFO] Use --force_extract if you want to re-extract the archive.")
        return

    data_dir.mkdir(parents=True, exist_ok=True)
    archive_name = f"speech_commands_{version}.tar.gz"
    archive_path = data_dir / archive_name
    download_file(GSC_URLS[version], archive_path, force=force_download)
    safe_extract_tar(archive_path, data_dir)


def read_split_file(split_root: Path, filename: str) -> set[str]:
    path = split_root / filename
    if not path.exists():
        return set()
    lines = path.read_text(encoding="utf-8").splitlines()
    # Official split paths use forward slashes, for example: right/xxx.wav
    return {line.strip().replace("\\", "/") for line in lines if line.strip()}


# -------------------------
# Dataset scanning
# -------------------------
def infer_all_keyword_names(base: Path) -> List[str]:
    class_names = []
    for p in sorted(base.iterdir(), key=lambda x: x.name.lower()):
        if p.is_dir() and p.name not in IGNORE_DIRS and len(list(p.rglob("*.wav"))) > 0:
            class_names.append(p.name)
    return class_names


def scan_gscd(data_dir: Union[str, Path], keywords: Optional[Sequence[str]] = None) -> Tuple[List[Tuple[str, int]], List[str]]:
    """Scan keyword folders and return (wav_path, label_id) samples and class names."""
    base = resolve_dataset_base(data_dir)
    if not base.exists():
        raise FileNotFoundError(f"Dataset directory not found: {base}")

    if keywords is None or len(keywords) == 0:
        class_names = infer_all_keyword_names(base)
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


def scan_gscd_official_split(
    data_dir: Union[str, Path],
    keywords: Optional[Sequence[str]] = None,
) -> Tuple[List[Tuple[str, int]], List[Tuple[str, int]], List[Tuple[str, int]], List[str]]:
    """Use official validation_list.txt and testing_list.txt if available.

    Returns train_samples, val_samples, test_samples, class_names.
    """
    base = resolve_dataset_base(data_dir)
    split_root = base

    val_rel = read_split_file(split_root, "validation_list.txt")
    test_rel = read_split_file(split_root, "testing_list.txt")

    if not val_rel or not test_rel:
        raise FileNotFoundError(
            f"Official split files not found under {split_root}. "
            "Expected validation_list.txt and testing_list.txt."
        )

    if keywords is None or len(keywords) == 0:
        class_names = infer_all_keyword_names(base)
    else:
        class_names = list(keywords)

    train_samples: List[Tuple[str, int]] = []
    val_samples: List[Tuple[str, int]] = []
    test_samples: List[Tuple[str, int]] = []

    for label, name in enumerate(class_names):
        keyword_dir = base / name
        if not keyword_dir.exists():
            raise FileNotFoundError(f"Keyword folder not found: {keyword_dir}")
        wavs = sorted(keyword_dir.rglob("*.wav"))
        if len(wavs) == 0:
            raise RuntimeError(f"No .wav files found in: {keyword_dir}")

        c_train = c_val = c_test = 0
        for wav in wavs:
            rel = wav.relative_to(base).as_posix()
            item = (str(wav), label)
            if rel in test_rel:
                test_samples.append(item)
                c_test += 1
            elif rel in val_rel:
                val_samples.append(item)
                c_val += 1
            else:
                train_samples.append(item)
                c_train += 1
        print(f"[INFO] {name:>12s}: train={c_train:5d}, val={c_val:4d}, test={c_test:4d}")

    print(f"[INFO] Official split base: {base}")
    print(f"[INFO] Train/Val/Test: {len(train_samples)} / {len(val_samples)} / {len(test_samples)}")
    print(f"[INFO] Class names: {class_names}")
    return train_samples, val_samples, test_samples, class_names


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
        max_seconds: Optional[float] = None,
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
        # Cheap augmentations; they improve robustness but do not affect edge inference cost.
        if random.random() < 0.5:
            wav = wav * random.uniform(0.7, 1.3)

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
# Tiny temporal convolutional network (TCN)
# -------------------------
class TemporalDSBlock(nn.Module):
    """Lightweight residual temporal block.

    The block only convolves along time. A depthwise dilated convolution captures
    temporal context, while two 1x1 convolutions mix channels. The residual path
    stabilizes optimization and preserves low-level acoustic information.
    """

    def __init__(
        self,
        channels: int,
        kernel_size: int = 5,
        dilation: int = 1,
        expansion: int = 2,
        dropout: float = 0.05,
    ) -> None:
        super().__init__()
        if kernel_size % 2 == 0:
            raise ValueError("kernel_size must be odd for length-preserving padding")

        hidden = channels * expansion
        padding = dilation * (kernel_size - 1) // 2
        self.block = nn.Sequential(
            nn.Conv1d(
                channels,
                channels,
                kernel_size=kernel_size,
                padding=padding,
                dilation=dilation,
                groups=channels,
                bias=False,
            ),
            nn.BatchNorm1d(channels),
            nn.ReLU(inplace=True),
            nn.Conv1d(channels, hidden, kernel_size=1, bias=False),
            nn.BatchNorm1d(hidden),
            nn.ReLU(inplace=True),
            nn.Dropout(p=dropout),
            nn.Conv1d(hidden, channels, kernel_size=1, bias=False),
            nn.BatchNorm1d(channels),
        )
        self.activation = nn.ReLU(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.activation(x + self.block(x))


class TinyTCN(nn.Module):
    """Tiny TCN for keyword spotting.

    Input:
        x       : [B, 1, n_mels, T]
        lengths : original valid frame counts [B], optional
    Output:
        logits  : [B, num_classes]

    Design:
      1. Treat log-mel bins as Conv1d input channels.
      2. A stride-2 stem reduces temporal computation.
      3. Dilated depthwise residual blocks provide a large receptive field.
      4. Masked mean/max pooling prevents padded frames from affecting logits.
    """

    def __init__(
        self,
        num_classes: int,
        n_mels: int = 40,
        width: int = 24,
        num_blocks: int = 4,
        kernel_size: int = 5,
        expansion: int = 2,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        if num_blocks < 1:
            raise ValueError("num_blocks must be >= 1")

        self.n_mels = n_mels
        self.width = width
        self.num_blocks = num_blocks
        self.kernel_size = kernel_size
        self.expansion = expansion
        self.stem_stride = 2

        self.stem = nn.Sequential(
            nn.Conv1d(n_mels, width, kernel_size=5, stride=self.stem_stride, padding=2, bias=False),
            nn.BatchNorm1d(width),
            nn.ReLU(inplace=True),
        )

        dilations = [2 ** i for i in range(num_blocks)]
        self.temporal_blocks = nn.Sequential(
            *[
                TemporalDSBlock(
                    channels=width,
                    kernel_size=kernel_size,
                    dilation=d,
                    expansion=expansion,
                    dropout=dropout * 0.5,
                )
                for d in dilations
            ]
        )

        # Concatenating masked mean and max pooling is more robust than mean alone
        # while adding only a very small classifier cost.
        self.classifier = nn.Sequential(
            nn.Dropout(p=dropout),
            nn.Linear(width * 2, num_classes),
        )

    @staticmethod
    def _downsample_lengths(lengths: torch.Tensor, stride: int) -> torch.Tensor:
        # Conv1d(k=5, padding=2, dilation=1): L_out = ceil(L_in / stride).
        return torch.div(lengths + stride - 1, stride, rounding_mode="floor")

    @staticmethod
    def _masked_statistics(x: torch.Tensor, lengths: Optional[torch.Tensor]) -> torch.Tensor:
        if lengths is None:
            return torch.cat([x.mean(dim=-1), x.amax(dim=-1)], dim=1)

        t = x.size(-1)
        lengths = lengths.to(device=x.device).clamp(min=1, max=t)
        time_index = torch.arange(t, device=x.device).unsqueeze(0)
        mask = time_index < lengths.unsqueeze(1)  # [B, T]
        mask_f = mask.unsqueeze(1).to(dtype=x.dtype)

        mean = (x * mask_f).sum(dim=-1) / lengths.unsqueeze(1).to(dtype=x.dtype)
        neg_inf = torch.finfo(x.dtype).min
        maximum = x.masked_fill(~mask.unsqueeze(1), neg_inf).amax(dim=-1)
        return torch.cat([mean, maximum], dim=1)

    def forward(self, x: torch.Tensor, lengths: Optional[torch.Tensor] = None) -> torch.Tensor:
        if x.dim() != 4 or x.size(1) != 1:
            raise ValueError(f"Expected input [B, 1, n_mels, T], got {tuple(x.shape)}")
        if x.size(2) != self.n_mels:
            raise ValueError(f"Expected n_mels={self.n_mels}, got {x.size(2)}")

        x = x.squeeze(1)  # [B, n_mels, T]
        x = self.stem(x)
        if lengths is not None:
            lengths = self._downsample_lengths(lengths, self.stem_stride)
        x = self.temporal_blocks(x)
        x = self._masked_statistics(x, lengths)
        return self.classifier(x)


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def estimate_tcn_receptive_field_frames(num_blocks: int, kernel_size: int, stem_stride: int = 2) -> int:
    """Approximate input-frame receptive field of the temporal stack."""
    stem_rf = 5
    block_rf_at_stem_rate = 1 + (kernel_size - 1) * sum(2 ** i for i in range(num_blocks))
    return stem_rf + (block_rf_at_stem_rate - 1) * stem_stride



# -------------------------
# Hardware-oriented INT8 QAT
# -------------------------
class FakeQuantSTE(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor, scale: torch.Tensor, qmin: int, qmax: int) -> torch.Tensor:
        scale = scale.clamp_min(1e-8)
        q = torch.clamp(torch.round(x / scale), qmin, qmax)
        return q * scale

    @staticmethod
    def backward(ctx, grad_output):
        return grad_output, None, None, None


def fake_quant_tensor(x: torch.Tensor, bits: int = 8, symmetric: bool = True) -> torch.Tensor:
    if not symmetric:
        raise ValueError("This FPGA-oriented implementation currently uses symmetric quantization only")
    qmax = (1 << (bits - 1)) - 1
    qmin = -qmax
    scale = x.detach().abs().amax().clamp_min(1e-8) / float(qmax)
    return FakeQuantSTE.apply(x, scale, qmin, qmax)


def fake_quant_weight_per_channel(w: torch.Tensor, bits: int = 8) -> torch.Tensor:
    qmax = (1 << (bits - 1)) - 1
    qmin = -qmax
    reduce_dims = tuple(range(1, w.dim()))
    scale = w.detach().abs().amax(dim=reduce_dims, keepdim=True).clamp_min(1e-8) / float(qmax)
    return FakeQuantSTE.apply(w, scale, qmin, qmax)


class QATConv1d(nn.Conv1d):
    def __init__(self, *args, weight_bits: int = 8, act_bits: int = 8, **kwargs):
        super().__init__(*args, **kwargs)
        self.weight_bits = weight_bits
        self.act_bits = act_bits
        self.fake_quant_enabled = True

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.fake_quant_enabled:
            x = fake_quant_tensor(x, self.act_bits)
            w = fake_quant_weight_per_channel(self.weight, self.weight_bits)
        else:
            w = self.weight
        y = F.conv1d(x, w, self.bias, self.stride, self.padding, self.dilation, self.groups)
        return fake_quant_tensor(y, self.act_bits) if self.fake_quant_enabled else y


class QATLinear(nn.Linear):
    def __init__(self, *args, weight_bits: int = 8, act_bits: int = 8, **kwargs):
        super().__init__(*args, **kwargs)
        self.weight_bits = weight_bits
        self.act_bits = act_bits
        self.fake_quant_enabled = True

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.fake_quant_enabled:
            x = fake_quant_tensor(x, self.act_bits)
            w = fake_quant_weight_per_channel(self.weight, self.weight_bits)
        else:
            w = self.weight
        return F.linear(x, w, self.bias)


class QATTemporalDSBlock(nn.Module):
    def __init__(self, channels: int, kernel_size: int, dilation: int, expansion: int, dropout: float, weight_bits: int, act_bits: int):
        super().__init__()
        hidden = channels * expansion
        padding = dilation * (kernel_size - 1) // 2
        self.dw = QATConv1d(channels, channels, kernel_size, padding=padding, dilation=dilation, groups=channels, bias=False, weight_bits=weight_bits, act_bits=act_bits)
        self.bn1 = nn.BatchNorm1d(channels)
        self.pw1 = QATConv1d(channels, hidden, 1, bias=False, weight_bits=weight_bits, act_bits=act_bits)
        self.bn2 = nn.BatchNorm1d(hidden)
        self.drop = nn.Dropout(dropout)
        self.pw2 = QATConv1d(hidden, channels, 1, bias=False, weight_bits=weight_bits, act_bits=act_bits)
        self.bn3 = nn.BatchNorm1d(channels)

    def forward(self, x):
        residual = x
        x = F.relu(self.bn1(self.dw(x)), inplace=False)
        x = F.relu(self.bn2(self.pw1(x)), inplace=False)
        x = self.drop(x)
        x = self.bn3(self.pw2(x))
        x = fake_quant_tensor(x + residual, self.pw2.act_bits)
        return F.relu(x, inplace=False)


class TinyTCNQAT(TinyTCN):
    def __init__(self, num_classes: int, n_mels: int = 40, width: int = 12, num_blocks: int = 4, kernel_size: int = 5, expansion: int = 2, dropout: float = 0.1, weight_bits: int = 8, act_bits: int = 8):
        nn.Module.__init__(self)
        self.n_mels = n_mels
        self.width = width
        self.num_blocks = num_blocks
        self.kernel_size = kernel_size
        self.expansion = expansion
        self.stem_stride = 2
        self.weight_bits = weight_bits
        self.act_bits = act_bits
        self.stem_conv = QATConv1d(n_mels, width, 5, stride=2, padding=2, bias=False, weight_bits=weight_bits, act_bits=act_bits)
        self.stem_bn = nn.BatchNorm1d(width)
        self.temporal_blocks = nn.ModuleList([QATTemporalDSBlock(width, kernel_size, 2 ** i, expansion, dropout * 0.5, weight_bits, act_bits) for i in range(num_blocks)])
        self.dropout = nn.Dropout(dropout)
        self.fc = QATLinear(width * 2, num_classes, weight_bits=weight_bits, act_bits=act_bits)

    def forward(self, x, lengths=None):
        x = x.squeeze(1)
        x = F.relu(self.stem_bn(self.stem_conv(x)), inplace=False)
        if lengths is not None:
            lengths = self._downsample_lengths(lengths, self.stem_stride)
        for block in self.temporal_blocks:
            x = block(x)
        x = self._masked_statistics(x, lengths)
        x = fake_quant_tensor(x, self.act_bits)
        return self.fc(self.dropout(x))


def copy_fp32_to_qat(fp32: TinyTCN, qat: TinyTCNQAT) -> None:
    qat.stem_conv.weight.data.copy_(fp32.stem[0].weight.data)
    qat.stem_bn.load_state_dict(fp32.stem[1].state_dict())
    for old, new in zip(fp32.temporal_blocks, qat.temporal_blocks):
        new.dw.weight.data.copy_(old.block[0].weight.data)
        new.bn1.load_state_dict(old.block[1].state_dict())
        new.pw1.weight.data.copy_(old.block[3].weight.data)
        new.bn2.load_state_dict(old.block[4].state_dict())
        new.pw2.weight.data.copy_(old.block[7].weight.data)
        new.bn3.load_state_dict(old.block[8].state_dict())
    qat.fc.weight.data.copy_(fp32.classifier[1].weight.data)
    qat.fc.bias.data.copy_(fp32.classifier[1].bias.data)


def quantize_weight_np(w: torch.Tensor, bits: int = 8):
    qmax = (1 << (bits - 1)) - 1
    dims = tuple(range(1, w.dim()))
    scale = w.detach().cpu().abs().amax(dim=dims).clamp_min(1e-8) / qmax
    shape = [w.shape[0]] + [1] * (w.dim() - 1)
    q = torch.round(w.detach().cpu() / scale.view(shape)).clamp(-qmax, qmax).to(torch.int8)
    return q.numpy(), scale.numpy().astype(np.float32)


def export_fpga_int8(model: TinyTCNQAT, out_dir: Path, ckpt: Dict) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    arrays = {}
    manifest = {"format": "symmetric_int8_per_output_channel", "weight_bits": model.weight_bits, "activation_bits": model.act_bits, "layers": [], "class_names": ckpt["class_names"], "n_mels": model.n_mels}
    total_int8 = 0
    for name, module in model.named_modules():
        if isinstance(module, (QATConv1d, QATLinear)):
            q, scale = quantize_weight_np(module.weight, model.weight_bits)
            key = name.replace('.', '__')
            arrays[key + '__weight_int8'] = q
            arrays[key + '__weight_scale'] = scale
            if module.bias is not None:
                arrays[key + '__bias_fp32'] = module.bias.detach().cpu().numpy().astype(np.float32)
            total_int8 += q.size
            manifest["layers"].append({"name": name, "type": module.__class__.__name__, "weight_shape": list(q.shape), "scale_shape": list(scale.shape), "groups": getattr(module, 'groups', 1), "stride": list(module.stride) if hasattr(module, 'stride') else None, "padding": list(module.padding) if hasattr(module, 'padding') else None, "dilation": list(module.dilation) if hasattr(module, 'dilation') else None})
    for name, module in model.named_modules():
        if isinstance(module, nn.BatchNorm1d):
            key = name.replace('.', '__')
            arrays[key + '__gamma'] = module.weight.detach().cpu().numpy().astype(np.float32)
            arrays[key + '__beta'] = module.bias.detach().cpu().numpy().astype(np.float32)
            arrays[key + '__running_mean'] = module.running_mean.detach().cpu().numpy().astype(np.float32)
            arrays[key + '__running_var'] = module.running_var.detach().cpu().numpy().astype(np.float32)
            arrays[key + '__eps'] = np.array([module.eps], dtype=np.float32)
    np.savez_compressed(out_dir / 'tiny_tcn_int8_weights.npz', **arrays)
    manifest["int8_weight_bytes"] = int(total_int8)
    manifest["int8_weight_kib"] = total_int8 / 1024.0
    (out_dir / 'tiny_tcn_int8_manifest.json').write_text(json.dumps(manifest, indent=2, ensure_ascii=False))
    print(f"[INFO] Exported FPGA/NVM INT8 weights: {total_int8:,} bytes ({total_int8/1024:.2f} KiB)")


def train_qat(args) -> None:
    set_seed(args.seed)
    out_dir = Path(args.out_dir); out_dir.mkdir(parents=True, exist_ok=True)
    train_loader, val_loader, test_loader, class_names = make_loaders(args)
    device = torch.device(args.device if args.device else ('cuda' if torch.cuda.is_available() else 'cpu'))
    qat = TinyTCNQAT(len(class_names), args.n_mels, args.width, args.tcn_blocks, args.tcn_kernel_size, args.tcn_expansion, args.dropout, args.weight_bits, args.act_bits).to(device)
    if args.fp32_init_ckpt:
        fp32, old = load_model_from_ckpt(args.fp32_init_ckpt, device)
        copy_fp32_to_qat(fp32, qat)
        print(f"[INFO] Initialized QAT from FP32 checkpoint: {args.fp32_init_ckpt}")
    optimizer = torch.optim.AdamW(qat.parameters(), lr=args.qat_lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)
    best_acc = -1.0
    for epoch in range(1, args.epochs + 1):
        qat.train(); total=correct=0; loss_sum=0.0
        for x,y,lengths,_ in tqdm(train_loader, desc=f'QAT {epoch:03d}/{args.epochs}', ncols=100):
            x,y,lengths=x.to(device),y.to(device),lengths.to(device)
            optimizer.zero_grad(set_to_none=True)
            logits=qat(x,lengths); loss=F.cross_entropy(logits,y); loss.backward()
            nn.utils.clip_grad_norm_(qat.parameters(),5.0); optimizer.step()
            bs=y.numel(); total+=bs; correct+=(logits.argmax(1)==y).sum().item(); loss_sum+=loss.item()*bs
        scheduler.step()
        vl,va,_,_=evaluate(qat,val_loader,device)
        print(f"QAT Epoch {epoch:03d}: train_loss={loss_sum/max(total,1):.4f} train_acc={correct/max(total,1):.4f} val_loss={vl:.4f} val_acc={va:.4f}")
        ckpt={"model":qat.state_dict(),"class_names":class_names,"sample_rate":args.sample_rate,"n_mels":args.n_mels,"model_type":"tiny_tcn_qat","width":args.width,"tcn_blocks":args.tcn_blocks,"tcn_kernel_size":args.tcn_kernel_size,"tcn_expansion":args.tcn_expansion,"dropout":args.dropout,"weight_bits":args.weight_bits,"act_bits":args.act_bits,"epoch":epoch,"val_acc":va}
        torch.save(ckpt,out_dir/'last_qat.pt')
        if va>best_acc:
            best_acc=va; torch.save(ckpt,out_dir/'best_qat.pt')
    best=torch.load(out_dir/'best_qat.pt',map_location=device)
    qat.load_state_dict(best['model']); tl,ta,preds,targets=evaluate(qat,test_loader,device)
    print(f"[QAT TEST] loss={tl:.6f}, acc={ta:.6f}")
    report=classification_report(targets,preds,target_names=class_names,digits=4); print(report)
    (out_dir/'qat_test_report.txt').write_text(f"test_loss={tl:.6f}\ntest_acc={ta:.6f}\n\n{report}")
    export_fpga_int8(qat.cpu().eval(), out_dir/'fpga_int8_export', best)


def load_qat_model_from_ckpt(path: str, device: torch.device):
    ckpt=torch.load(path,map_location=device)
    model=TinyTCNQAT(len(ckpt['class_names']),int(ckpt.get('n_mels',40)),int(ckpt.get('width',12)),int(ckpt.get('tcn_blocks',4)),int(ckpt.get('tcn_kernel_size',5)),int(ckpt.get('tcn_expansion',2)),float(ckpt.get('dropout',0.0)),int(ckpt.get('weight_bits',8)),int(ckpt.get('act_bits',8))).to(device)
    model.load_state_dict(ckpt['model']); model.eval(); return model,ckpt

def export_int8(args):
    model,ckpt=load_qat_model_from_ckpt(args.ckpt,torch.device('cpu'))
    export_fpga_int8(model,Path(args.out_dir),ckpt)

# -------------------------
# Train / evaluate
# -------------------------
def make_loaders(args):
    keywords = parse_keywords(args.keywords)

    if args.use_official_split:
        try:
            train_samples, val_samples, test_samples, class_names = scan_gscd_official_split(args.data_dir, keywords=keywords)
        except FileNotFoundError as exc:
            print(f"[WARN] {exc}")
            print("[WARN] Falling back to random train/val/test split.")
            samples, class_names = scan_gscd(args.data_dir, keywords=keywords)
            labels = [label for _, label in samples]
            train_val, test_samples = train_test_split(
                samples,
                test_size=args.test_ratio,
                random_state=args.seed,
                stratify=labels,
            )
            train_val_labels = [label for _, label in train_val]
            val_ratio_adjusted = args.val_ratio / max(1e-6, 1.0 - args.test_ratio)
            train_samples, val_samples = train_test_split(
                train_val,
                test_size=val_ratio_adjusted,
                random_state=args.seed,
                stratify=train_val_labels,
            )
    else:
        samples, class_names = scan_gscd(args.data_dir, keywords=keywords)
        labels = [label for _, label in samples]
        train_val, test_samples = train_test_split(
            samples,
            test_size=args.test_ratio,
            random_state=args.seed,
            stratify=labels,
        )
        train_val_labels = [label for _, label in train_val]
        val_ratio_adjusted = args.val_ratio / max(1e-6, 1.0 - args.test_ratio)
        train_samples, val_samples = train_test_split(
            train_val,
            test_size=val_ratio_adjusted,
            random_state=args.seed,
            stratify=train_val_labels,
        )

    train_ds = SpeechCommandDataset(
        train_samples,
        sample_rate=args.sample_rate,
        n_mels=args.n_mels,
        train=True,
        max_seconds=args.max_seconds,
    )
    val_ds = SpeechCommandDataset(
        val_samples,
        sample_rate=args.sample_rate,
        n_mels=args.n_mels,
        train=False,
        max_seconds=args.max_seconds,
    )
    test_ds = SpeechCommandDataset(
        test_samples,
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

    for x, y, lengths, _ in loader:
        x = x.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)
        lengths = lengths.to(device, non_blocking=True)
        logits = model(x, lengths)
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

    model = TinyTCN(
        num_classes=len(class_names),
        n_mels=args.n_mels,
        width=args.width,
        num_blocks=args.tcn_blocks,
        kernel_size=args.tcn_kernel_size,
        expansion=args.tcn_expansion,
        dropout=args.dropout,
    ).to(device)
    print(model)
    print(f"[INFO] Trainable parameters: {count_parameters(model):,}")
    print(f"[INFO] Device: {device}")
    rf = estimate_tcn_receptive_field_frames(args.tcn_blocks, args.tcn_kernel_size)
    print(f"[INFO] Approx. receptive field: {rf} log-mel frames (~{rf * 10} ms with 10-ms hop)")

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
        for x, y, lengths, _ in pbar:
            x = x.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)
            lengths = lengths.to(device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)
            logits = model(x, lengths)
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
            "model_type": "tiny_tcn",
            "width": args.width,
            "tcn_blocks": args.tcn_blocks,
            "tcn_kernel_size": args.tcn_kernel_size,
            "tcn_expansion": args.tcn_expansion,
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
def load_model_from_ckpt(ckpt_path: str, device: torch.device) -> Tuple[TinyTCN, Dict]:
    ckpt = torch.load(ckpt_path, map_location=device)
    class_names = ckpt["class_names"]
    model = TinyTCN(
        num_classes=len(class_names),
        n_mels=int(ckpt.get("n_mels", 40)),
        width=int(ckpt.get("width", 24)),
        num_blocks=int(ckpt.get("tcn_blocks", 4)),
        kernel_size=int(ckpt.get("tcn_kernel_size", 5)),
        expansion=int(ckpt.get("tcn_expansion", 2)),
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
    lengths = torch.tensor([feat.shape[1]], dtype=torch.long, device=device)
    logits = model(x, lengths)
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
    dummy_lengths = torch.tensor([101], dtype=torch.long)

    # Export a wrapper with explicit lengths so padded batches remain correct.
    class ExportWrapper(nn.Module):
        def __init__(self, network: nn.Module) -> None:
            super().__init__()
            self.network = network

        def forward(self, input: torch.Tensor, lengths: torch.Tensor) -> torch.Tensor:
            return self.network(input, lengths)

    export_model = ExportWrapper(model).eval()

    # TorchScript: simple to use on many edge-side PyTorch runtimes.
    traced = torch.jit.trace(export_model, (dummy, dummy_lengths))
    ts_path = out_dir / "tiny_tcn_kws.torchscript.pt"
    traced.save(str(ts_path))
    print(f"[INFO] Saved TorchScript model: {ts_path}")

    # ONNX: convenient for ONNX Runtime / TensorRT / some NPU toolchains.
    onnx_path = out_dir / "tiny_tcn_kws.onnx"
    try:
        torch.onnx.export(
            export_model,
            (dummy, dummy_lengths),
            str(onnx_path),
            input_names=["input", "lengths"],
            output_names=["logits"],
            dynamic_axes={"input": {0: "batch", 3: "time"}, "lengths": {0: "batch"}, "logits": {0: "batch"}},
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
                "model_type": "tiny_tcn",
                "input_shape": "[batch, 1, n_mels, time]",
                "lengths_shape": "[batch]",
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
    parser = argparse.ArgumentParser(description="Tiny PyTorch TCN for keyword spotting")
    parser.add_argument("--mode", choices=["train", "qat", "infer", "export", "export_int8"], default="train")
    parser.add_argument("--data_dir", default=r"D:\gzp\post_grats\voice_recog\dataset\GSCD")
    parser.add_argument("--out_dir", default="runs_tiny_tcn_kws")
    parser.add_argument("--ckpt", default="runs_tiny_tcn_kws/best.pt")
    parser.add_argument("--wav_path", default="")

    parser.add_argument(
        "--keywords",
        default=DEFAULT_KEYWORDS,
        help="Comma-separated class order. Default is the 10 standard commands: left,right,up,down,yes,no,stop,go,on,off. Use --keywords '' to scan all folders.",
    )

    parser.add_argument("--download", action="store_true", help="Download and extract Google Speech Commands before running.")
    parser.add_argument("--download_only", action="store_true", help="Only download/extract dataset, then exit.")
    parser.add_argument("--gsc_version", choices=["v0.01", "v0.02"], default="v0.02")
    parser.add_argument("--force_download", action="store_true", help="Download archive again even if it already exists.")
    parser.add_argument("--force_extract", action="store_true", help="Extract archive again even if keyword folders already exist.")
    parser.add_argument("--use_official_split", action="store_true", help="Use validation_list.txt/testing_list.txt when available.")

    parser.add_argument("--sample_rate", type=int, default=16000)
    parser.add_argument("--n_mels", type=int, default=40)
    parser.add_argument("--max_seconds", type=float, default=None, help="Optional max audio length. None means true variable length.")

    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight_decay", type=float, default=1e-4)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--width", type=int, default=24, help="TCN channel width. Try 16 for minimum size, 24 as default, or 32 for higher accuracy.")
    parser.add_argument("--tcn_blocks", type=int, default=4, help="Number of residual temporal blocks; dilations are 1,2,4,...")
    parser.add_argument("--tcn_kernel_size", type=int, default=5, help="Odd temporal kernel size.")
    parser.add_argument("--tcn_expansion", type=int, default=2, help="Pointwise channel expansion inside each temporal block.")
    parser.add_argument("--val_ratio", type=float, default=0.10)
    parser.add_argument("--test_ratio", type=float, default=0.10)
    parser.add_argument("--num_workers", type=int, default=0, help="Use 0 on Windows if DataLoader has issues; use 2-8 on Linux/AutoDL.")
    parser.add_argument("--device", default="", help="cuda, cpu, or empty for auto")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--topk", type=int, default=5)
    parser.add_argument("--fp32_init_ckpt", default="", help="FP32 checkpoint used to initialize QAT.")
    parser.add_argument("--qat_lr", type=float, default=1e-4, help="Learning rate for QAT fine-tuning.")
    parser.add_argument("--weight_bits", type=int, default=8)
    parser.add_argument("--act_bits", type=int, default=8)
    return parser


def main() -> None:
    args = build_argparser().parse_args()

    if args.download:
        download_and_extract_gscd(
            data_dir=args.data_dir,
            version=args.gsc_version,
            keywords=parse_keywords(args.keywords),
            force_download=args.force_download,
            force_extract=args.force_extract,
        )

    if args.download_only:
        print("[INFO] download_only=True, exit now.")
        return

    if args.mode == "train":
        train(args)
    elif args.mode == "qat":
        train_qat(args)
    elif args.mode == "infer":
        if not args.wav_path:
            raise ValueError("--wav_path is required for infer mode")
        infer(args)
    elif args.mode == "export":
        export(args)
    elif args.mode == "export_int8":
        export_int8(args)
    else:
        raise ValueError(f"Unknown mode: {args.mode}")


if __name__ == "__main__":
    main()
