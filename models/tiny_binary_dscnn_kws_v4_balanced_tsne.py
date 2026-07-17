#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Tiny Hybrid-Binary DS-CNN for Google Speech Commands keyword spotting.

V4 additions
------------
  - Embedding / representation head for few-shot keyword spotting
  - Prototype compactness loss for class-clustered representations
  - Supervised contrastive loss for better inter-class separation
  - Automatic loss / accuracy curve plotting
  - t-SNE visualization of learned keyword embeddings

V3 additions kept
-----------------
  - Explicit XNOR-Net style per-output-channel binary weight scaling
  - FP32 teacher -> binary student knowledge distillation
  - Progressive binarization that enables binary blocks stage by stage

Design goal
-----------
A small edge-oriented keyword spotting network using:
  1. log-Mel frontend
  2. first convolution kept in higher precision
  3. later depthwise-separable convolution layers with binary weights/activations
  4. optional binary fully-connected classifier

The script supports:
  - Google Speech Commands automatic download/extraction
  - official validation_list.txt / testing_list.txt splits
  - custom folder layout with one keyword per folder
  - variable-length wav files by padding log-Mel features within each batch
  - FP32 TinyDSCNN checkpoint initialization for binary fine-tuning
  - FP32 teacher -> binary student knowledge distillation
  - progressive binarization from FP32-like forward to binary forward
  - TorchScript / ONNX export
  - packed binary weight export for storage estimation
  - feature/prototype export for few-shot or incremental keyword extension

Supported dataset layouts
-------------------------
A. Official Google Speech Commands layout:

   GSCD/
     validation_list.txt
     testing_list.txt
     left/*.wav
     right/*.wav
     yes/*.wav
     ...

B. Custom 10-keyword layout:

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
# AutoDL: train binary DS-CNN from scratch
python tiny_binary_dscnn_kws.py \
  --mode train \
  --download \
  --gsc_version v0.01 \
  --data_dir /root/autodl-tmp/GSCD \
  --use_official_split \
  --keywords left,right,up,down,yes,no,stop,go,on,off \
  --out_dir /root/autodl-tmp/runs_binary_kws \
  --epochs 80 \
  --batch_size 64 \
  --num_workers 0

# Recommended: initialize from your trained FP32 TinyDSCNN checkpoint, then fine-tune binary model
python tiny_binary_dscnn_kws.py \
  --mode train \
  --data_dir /root/autodl-tmp/GSCD \
  --use_official_split \
  --fp32_init_ckpt /root/autodl-tmp/runs_tiny_kws/best.pt \
  --out_dir /root/autodl-tmp/runs_binary_kws \
  --epochs 40 \
  --lr 1e-4 \
  --batch_size 64 \
  --num_workers 0

# Inference
python tiny_binary_dscnn_kws.py --mode infer --ckpt /root/autodl-tmp/runs_binary_kws/best.pt --wav_path test.wav

# Export
python tiny_binary_dscnn_kws.py --mode export --ckpt /root/autodl-tmp/runs_binary_kws/best.pt --out_dir /root/autodl-tmp/runs_binary_kws
"""

import argparse
import json
import random
import tarfile
import urllib.request
import warnings
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchaudio
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.manifold import TSNE
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

try:
    import soundfile as sf
except Exception:  # pragma: no cover
    sf = None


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
    torch.backends.cudnn.benchmark = True


def torch_load(path: Union[str, Path], map_location=None):
    """Compatible torch.load wrapper for PyTorch versions with/without weights_only."""
    try:
        return torch.load(path, map_location=map_location, weights_only=False)
    except TypeError:
        return torch.load(path, map_location=map_location)


# -------------------------
# Download and extraction
# -------------------------
def parse_keywords(keywords: str) -> List[str]:
    if keywords is None:
        return []
    return [k.strip() for k in keywords.split(",") if k.strip()]


def resolve_dataset_base(data_dir: Union[str, Path]) -> Path:
    """Return the folder that directly contains keyword folders."""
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
    """Use official validation_list.txt and testing_list.txt if available."""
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
def load_waveform(wav_path: str) -> Tuple[torch.Tensor, int]:
    """Load wav as [channels, time]. Prefer soundfile to avoid torchaudio backend issues on AutoDL."""
    if sf is not None:
        wav_np, sr = sf.read(wav_path, dtype="float32", always_2d=True)
        wav_np = np.ascontiguousarray(wav_np.T)  # [channels, time]
        wav = torch.from_numpy(wav_np)
        return wav, int(sr)

    # Fallback. If this fails, install soundfile: pip install soundfile
    wav, sr = torchaudio.load(wav_path)
    return wav, int(sr)


class LogMelExtractor(nn.Module):
    """Log-mel feature extractor used in Dataset."""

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
            wav = wav.unsqueeze(0)
        mel = self.mel(wav)
        logmel = self.to_db(mel).squeeze(0)
        mean = logmel.mean()
        std = logmel.std().clamp_min(1e-5)
        return (logmel - mean) / std


class SpeechCommandDataset(Dataset):
    def __init__(
        self,
        samples: Sequence[Tuple[str, int]],
        sample_rate: int = 16000,
        n_mels: int = 40,
        train: bool = False,
        max_seconds: Optional[float] = None,
        augment: bool = True,
        spec_augment: bool = True,
    ) -> None:
        self.samples = list(samples)
        self.sample_rate = sample_rate
        self.train = train
        self.max_samples = None if max_seconds is None else int(max_seconds * sample_rate)
        self.augment = bool(augment)
        self.spec_augment_enabled = bool(spec_augment)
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
        if random.random() < 0.5:
            wav = wav * random.uniform(0.7, 1.3)
        if random.random() < 0.5 and wav.numel() > 1:
            max_shift = int(0.10 * self.sample_rate)
            shift = random.randint(-max_shift, max_shift)
            wav = torch.roll(wav, shifts=shift, dims=0)
        if random.random() < 0.25:
            noise = torch.randn_like(wav) * random.uniform(0.001, 0.006)
            wav = wav + noise
        return wav.clamp(-1.0, 1.0)

    def _random_crop_if_needed(self, wav: torch.Tensor) -> torch.Tensor:
        if self.max_samples is None or wav.numel() <= self.max_samples:
            return wav
        if self.train:
            start = random.randint(0, wav.numel() - self.max_samples)
        else:
            start = max(0, (wav.numel() - self.max_samples) // 2)
        return wav[start : start + self.max_samples]

    def _spec_augment(self, feat: torch.Tensor) -> torch.Tensor:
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
        wav, sr = load_waveform(wav_path)
        wav = self._resample_if_needed(wav, sr)
        wav = wav.mean(dim=0)
        wav = self._random_crop_if_needed(wav)
        if self.train and self.augment:
            wav = self._augment_waveform(wav)
        feat = self.extractor(wav)
        if self.train and self.spec_augment_enabled:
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
# Binary layers with STE
# -------------------------
class BinarySignSTE(torch.autograd.Function):
    """Sign function with straight-through estimator.

    Forward:  x >= 0 -> +1, x < 0 -> -1
    Backward: pass gradient only when |x| <= 1, a common hard-tanh STE choice.
    """

    @staticmethod
    def forward(ctx, x: torch.Tensor) -> torch.Tensor:
        ctx.save_for_backward(x)
        return torch.where(x >= 0, torch.ones_like(x), -torch.ones_like(x))

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor) -> torch.Tensor:
        (x,) = ctx.saved_tensors
        mask = (x.abs() <= 1).to(grad_output.dtype)
        return grad_output * mask


def binary_sign(x: torch.Tensor) -> torch.Tensor:
    return BinarySignSTE.apply(x)


def _weight_scale(weight: torch.Tensor, scale_mode: str = "per_channel") -> torch.Tensor:
    """XNOR-Net style alpha for binary weights.

    per_channel: one alpha per output channel / neuron, alpha=mean(abs(W_i)).
    per_tensor : one alpha for the whole tensor.
    none       : handled by caller.
    """
    if scale_mode == "per_tensor":
        return weight.detach().abs().mean().reshape(*([1] * weight.dim())).clamp_min(1e-8)
    if scale_mode != "per_channel":
        raise ValueError(f"Unsupported scale_mode={scale_mode}. Use per_channel or per_tensor.")
    if weight.dim() == 4:
        dims = (1, 2, 3)
    elif weight.dim() == 2:
        dims = (1,)
    else:
        dims = tuple(range(1, weight.dim()))
    return weight.detach().abs().mean(dim=dims, keepdim=True).clamp_min(1e-8)


def binarize_weight(
    weight: torch.Tensor,
    use_scale: bool = True,
    scale_mode: str = "per_channel",
    enabled: bool = True,
) -> torch.Tensor:
    """Return either latent FP32 weights or alpha * sign(W)."""
    if not enabled:
        return weight
    bw = binary_sign(weight)
    if use_scale:
        bw = bw * _weight_scale(weight, scale_mode=scale_mode)
    return bw


class BinaryActivation(nn.Module):
    """Binary activation with a runtime switch for progressive binarization."""

    def __init__(self, enabled: bool = True) -> None:
        super().__init__()
        self.enabled = bool(enabled)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if not self.enabled:
            return x
        return binary_sign(x)


class BinaryConv2d(nn.Conv2d):
    """Conv2d using real-valued latent weights and optional binary forward weights."""

    def __init__(self, *args, use_scale: bool = True, scale_mode: str = "per_channel", **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self.use_scale = bool(use_scale)
        self.scale_mode = scale_mode
        self.binarize = True

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        bw = binarize_weight(
            self.weight,
            use_scale=self.use_scale,
            scale_mode=self.scale_mode,
            enabled=self.binarize,
        )
        return F.conv2d(x, bw, self.bias, self.stride, self.padding, self.dilation, self.groups)


class BinaryLinear(nn.Linear):
    """Linear layer using optional binary weights in forward."""

    def __init__(self, *args, use_scale: bool = True, scale_mode: str = "per_channel", **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self.use_scale = bool(use_scale)
        self.scale_mode = scale_mode
        self.binarize = True

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        bw = binarize_weight(
            self.weight,
            use_scale=self.use_scale,
            scale_mode=self.scale_mode,
            enabled=self.binarize,
        )
        return F.linear(x, bw, self.bias)


class BinaryDSConvBlock(nn.Module):
    """Hybrid binary depthwise-separable convolution block.

    Why hybrid? For DS-CNN, the depthwise convolution has only one 3x3 filter per
    channel. Binarizing both depthwise weights and activations is often too
    destructive for keyword spotting. This block therefore supports several
    policies:

      fp32            : all full precision, mainly for ablation
      pw_weight       : depthwise FP32, pointwise binary weights, activations FP32
      pw_weight_act   : depthwise FP32, pointwise binary weights, pointwise input binary
      all_weight      : binary depthwise + binary pointwise weights, activations FP32
      full_bnn        : binary depthwise + binary pointwise weights + binary activations

    Recommended starting point: pw_weight. It keeps most accuracy while reducing
    the dominant pointwise-conv weight storage.
    """

    def __init__(
        self,
        in_ch: int,
        out_ch: int,
        stride: Tuple[int, int] = (1, 1),
        use_scale: bool = True,
        scale_mode: str = "per_channel",
        policy: str = "pw_weight",
        act: str = "relu",
    ) -> None:
        super().__init__()
        allowed = {"fp32", "pw_weight", "pw_weight_act", "all_weight", "full_bnn"}
        if policy not in allowed:
            raise ValueError(f"Unsupported binary policy: {policy}. Choose from {sorted(allowed)}")
        self.policy = policy
        self.use_scale = bool(use_scale)
        self.scale_mode = scale_mode
        self.binary_dw_weight = policy in {"all_weight", "full_bnn"}
        self.binary_pw_weight = policy in {"pw_weight", "pw_weight_act", "all_weight", "full_bnn"}
        self.binary_act_before_dw = policy == "full_bnn"
        self.binary_act_before_pw = policy in {"pw_weight_act", "full_bnn"}

        dw_cls = BinaryConv2d if self.binary_dw_weight else nn.Conv2d
        pw_cls = BinaryConv2d if self.binary_pw_weight else nn.Conv2d
        act_layer = nn.ReLU(inplace=True) if act == "relu" else nn.Hardtanh(inplace=True)

        self.act_in = BinaryActivation() if self.binary_act_before_dw else nn.Identity()
        self.act_mid_binary = BinaryActivation() if self.binary_act_before_pw else nn.Identity()

        if self.binary_dw_weight:
            dw = dw_cls(in_ch, in_ch, kernel_size=3, stride=stride, padding=1, groups=in_ch, bias=False, use_scale=use_scale, scale_mode=scale_mode)
        else:
            dw = dw_cls(in_ch, in_ch, kernel_size=3, stride=stride, padding=1, groups=in_ch, bias=False)
        if self.binary_pw_weight:
            pw = pw_cls(in_ch, out_ch, kernel_size=1, bias=False, use_scale=use_scale, scale_mode=scale_mode)
        else:
            pw = pw_cls(in_ch, out_ch, kernel_size=1, bias=False)

        # Keep names block.0/1/2/3/4/5 compatible with FP32 TinyDSCNN checkpoints.
        self.block = nn.Sequential(
            dw,
            nn.BatchNorm2d(in_ch),
            act_layer,
            pw,
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True) if act == "relu" else nn.Hardtanh(inplace=True),
        )

    def set_binarization_enabled(self, enabled: bool) -> None:
        """Enable/disable the binary forward path for this block.

        This is used by progressive binarization. When disabled, BinaryConv2d
        layers use their latent FP32 weights and BinaryActivation becomes identity.
        """
        if isinstance(self.block[0], BinaryConv2d):
            self.block[0].binarize = bool(enabled)
        if isinstance(self.block[3], BinaryConv2d):
            self.block[3].binarize = bool(enabled)
        if isinstance(self.act_in, BinaryActivation):
            self.act_in.enabled = bool(enabled) and self.binary_act_before_dw
        if isinstance(self.act_mid_binary, BinaryActivation):
            self.act_mid_binary.enabled = bool(enabled) and self.binary_act_before_pw

    def binary_status(self) -> Dict[str, bool]:
        return {
            "dw_weight": bool(isinstance(self.block[0], BinaryConv2d) and self.block[0].binarize),
            "pw_weight": bool(isinstance(self.block[3], BinaryConv2d) and self.block[3].binarize),
            "act_in": bool(isinstance(self.act_in, BinaryActivation) and self.act_in.enabled),
            "act_mid": bool(isinstance(self.act_mid_binary, BinaryActivation) and self.act_mid_binary.enabled),
        }

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.act_in(x)
        x = self.block[0](x)
        x = self.block[1](x)
        x = self.block[2](x)
        x = self.act_mid_binary(x)
        x = self.block[3](x)
        x = self.block[4](x)
        x = self.block[5](x)
        return x


class TinyBinaryDSCNN(nn.Module):
    """Tiny hybrid-binary DS-CNN for keyword spotting.

    V4 adds an optional representation/embedding head. When --embedding_dim is
    left as 0, the model is backward-compatible with V3 and the classifier uses
    the pooled DS-CNN feature directly. When --embedding_dim > 0, the pooled
    feature is projected to a compact embedding before classification, and that
    embedding can be optimized by prototype / contrastive losses and visualized
    by t-SNE.

    Default binary policy is deliberately conservative:
      - first Conv2d is FP32
      - depthwise conv is FP32
      - pointwise conv weights are binary
      - final Linear can be binary or FP32; for accuracy use --fp32_fc
    """

    def __init__(
        self,
        num_classes: int,
        width: int = 16,
        dropout: float = 0.1,
        use_scale: bool = True,
        scale_mode: str = "per_channel",
        binary_fc: bool = False,
        first_layer_binary: bool = False,
        binary_policy: str = "pw_weight",
        act: str = "relu",
        embedding_dim: int = 0,
    ) -> None:
        super().__init__()
        first_conv_cls = BinaryConv2d if first_layer_binary else nn.Conv2d
        if first_layer_binary:
            first_conv = first_conv_cls(1, width, kernel_size=5, stride=(2, 2), padding=2, bias=False, use_scale=use_scale, scale_mode=scale_mode)
        else:
            first_conv = first_conv_cls(1, width, kernel_size=5, stride=(2, 2), padding=2, bias=False)

        first_act = nn.ReLU(inplace=True) if act == "relu" else nn.Hardtanh(inplace=True)
        self.features = nn.Sequential(
            first_conv,
            nn.BatchNorm2d(width),
            first_act,
            BinaryDSConvBlock(width, width + 8, stride=(1, 1), use_scale=use_scale, scale_mode=scale_mode, policy=binary_policy, act=act),
            BinaryDSConvBlock(width + 8, width * 2, stride=(2, 2), use_scale=use_scale, scale_mode=scale_mode, policy=binary_policy, act=act),
            BinaryDSConvBlock(width * 2, width * 3, stride=(1, 2), use_scale=use_scale, scale_mode=scale_mode, policy=binary_policy, act=act),
            BinaryDSConvBlock(width * 3, width * 4, stride=(1, 1), use_scale=use_scale, scale_mode=scale_mode, policy=binary_policy, act=act),
        )
        self.pool = nn.AdaptiveAvgPool2d((1, 1))

        self.backbone_dim = width * 4
        self.embedding_dim = int(embedding_dim)
        if self.embedding_dim > 0:
            self.embedding = nn.Sequential(
                nn.Linear(self.backbone_dim, self.embedding_dim, bias=False),
                nn.LayerNorm(self.embedding_dim),
                nn.ReLU(inplace=True) if act == "relu" else nn.Hardtanh(inplace=True),
            )
            classifier_in_dim = self.embedding_dim
        else:
            self.embedding = nn.Identity()
            classifier_in_dim = self.backbone_dim

        self.final_act = BinaryActivation() if binary_fc else nn.Identity()
        linear_cls = BinaryLinear if binary_fc else nn.Linear
        if binary_fc:
            fc = linear_cls(classifier_in_dim, num_classes, use_scale=use_scale, scale_mode=scale_mode)
        else:
            fc = linear_cls(classifier_in_dim, num_classes)
        self.classifier = nn.Sequential(nn.Dropout(p=dropout), fc)

        self.num_classes = num_classes
        self.width = width
        self.dropout = dropout
        self.use_scale = use_scale
        self.scale_mode = scale_mode
        self.binary_fc = binary_fc
        self.first_layer_binary = first_layer_binary
        self.binary_policy = binary_policy
        self.act = act

    def binary_blocks(self) -> List[BinaryDSConvBlock]:
        return [m for m in self.features if isinstance(m, BinaryDSConvBlock)]

    def set_binary_blocks_enabled(self, active_blocks: int) -> None:
        blocks = self.binary_blocks()
        for idx, block in enumerate(blocks):
            block.set_binarization_enabled(idx < active_blocks)

    def set_binary_fc_enabled(self, enabled: bool) -> None:
        for m in self.classifier.modules():
            if isinstance(m, BinaryLinear):
                m.binarize = bool(enabled)
        if isinstance(self.final_act, BinaryActivation):
            self.final_act.enabled = bool(enabled)

    def extract_embedding(self, x: torch.Tensor) -> torch.Tensor:
        """Return the representation used by the classifier.

        This is the key interface for few-shot / incremental KWS: freeze or
        fine-tune the DS-CNN encoder, compute class prototypes from a few support
        utterances, then classify query utterances by nearest prototype.
        """
        x = self.features(x)
        x = self.pool(x).flatten(1)
        x = self.embedding(x)
        return x

    def forward(
        self,
        x: torch.Tensor,
        return_feature: bool = False,
        return_logits_and_feature: bool = False,
    ):
        feat = self.extract_embedding(x)
        feat_for_cls = self.final_act(feat)
        logits = self.classifier(feat_for_cls)
        if return_logits_and_feature:
            return logits, feat
        if return_feature:
            return feat
        return logits

# Optional FP32 reference model. This is only used to create compatible checkpoints or inspect naming.
class DSConvBlock(nn.Module):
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
        self.classifier = nn.Sequential(nn.Dropout(p=dropout), nn.Linear(width * 4, num_classes))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.features(x)
        x = self.pool(x).flatten(1)
        return self.classifier(x)


# -------------------------
# Model statistics and binary packing
# -------------------------
def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def estimate_storage_bits(model: nn.Module) -> Dict[str, float]:
    """Estimate trainable-parameter storage if BinaryConv/Linear weights are stored as 1 bit.

    BN, first full-precision layer, biases, and latent training weights are not counted as binary.
    The returned estimate is for inference storage, not PyTorch checkpoint size.
    """
    total_fp32_bits = 0
    estimated_bits = 0
    binary_weight_bits = 0
    scale_bits = 0
    full_precision_bits = 0

    for module in model.modules():
        direct_params = list(module.named_parameters(recurse=False))
        for name, param in direct_params:
            if not param.requires_grad:
                continue
            total_fp32_bits += param.numel() * 32

            is_binary_weight = name == "weight" and isinstance(module, (BinaryConv2d, BinaryLinear))
            if is_binary_weight:
                estimated_bits += param.numel()
                binary_weight_bits += param.numel()
                if getattr(module, "use_scale", False):
                    # XNOR-style alpha. per_channel uses one FP32 alpha per output channel;
                    # per_tensor uses one alpha for the whole tensor.
                    if getattr(module, "scale_mode", "per_channel") == "per_tensor":
                        n_alpha = 1
                    else:
                        n_alpha = param.shape[0]
                    estimated_bits += n_alpha * 32
                    scale_bits += n_alpha * 32
            else:
                estimated_bits += param.numel() * 32
                full_precision_bits += param.numel() * 32

    return {
        "fp32_bits": float(total_fp32_bits),
        "estimated_binary_bits": float(estimated_bits),
        "fp32_kb": total_fp32_bits / 8 / 1024,
        "estimated_binary_kb": estimated_bits / 8 / 1024,
        "compression_ratio": total_fp32_bits / max(1, estimated_bits),
        "binary_weight_bits": float(binary_weight_bits),
        "scale_bits": float(scale_bits),
        "full_precision_bits": float(full_precision_bits),
    }


def print_storage_report(model: nn.Module) -> None:
    s = estimate_storage_bits(model)
    print(f"[INFO] Trainable parameters: {count_parameters(model):,}")
    print(f"[INFO] FP32 trainable storage estimate       : {s['fp32_kb']:.2f} KB")
    print(f"[INFO] Binary inference storage estimate    : {s['estimated_binary_kb']:.2f} KB")
    print(f"[INFO] Approx. weight-storage compression   : {s['compression_ratio']:.2f}x")


def clamp_binary_latent_weights(model: nn.Module) -> None:
    """Keep latent real-valued binary weights in a stable range."""
    for module in model.modules():
        if isinstance(module, (BinaryConv2d, BinaryLinear)):
            module.weight.data.clamp_(-1.0, 1.0)


def _module_name_to_np_key(name: str) -> str:
    return name.replace(".", "__")


def export_packed_binary_weights(model: nn.Module, out_path: Union[str, Path]) -> None:
    """Export binary layer weights as packed bits.

    This file is intended for storage inspection and custom C/FPGA/NPU deployment.
    PyTorch/TorchScript checkpoints still store latent real-valued weights.
    """
    arrays = {}
    meta = {}
    for name, module in model.named_modules():
        if isinstance(module, (BinaryConv2d, BinaryLinear)):
            w = module.weight.detach().cpu()
            sign01 = (w >= 0).to(torch.uint8).numpy().reshape(-1)
            packed = np.packbits(sign01)
            key = _module_name_to_np_key(name)
            arrays[f"{key}__packed_bits"] = packed
            arrays[f"{key}__shape"] = np.array(w.shape, dtype=np.int64)
            if getattr(module, "use_scale", False):
                scale = _weight_scale(w, scale_mode=getattr(module, "scale_mode", "per_channel")).squeeze().numpy().astype(np.float32)
                arrays[f"{key}__scale"] = scale
            if module.bias is not None:
                arrays[f"{key}__bias"] = module.bias.detach().cpu().numpy().astype(np.float32)
            meta[name] = {
                "type": module.__class__.__name__,
                "shape": list(w.shape),
                "use_scale": bool(getattr(module, "use_scale", False)),
                "scale_mode": str(getattr(module, "scale_mode", "per_channel")),
                "binarize_runtime_enabled": bool(getattr(module, "binarize", True)),
                "bit_mapping": "1 means +1, 0 means -1",
            }
    arrays["__meta_json"] = np.array(json.dumps(meta, ensure_ascii=False))
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out_path, **arrays)
    print(f"[INFO] Saved packed binary weights: {out_path}")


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
                samples, test_size=args.test_ratio, random_state=args.seed, stratify=labels
            )
            train_val_labels = [label for _, label in train_val]
            val_ratio_adjusted = args.val_ratio / max(1e-6, 1.0 - args.test_ratio)
            train_samples, val_samples = train_test_split(
                train_val, test_size=val_ratio_adjusted, random_state=args.seed, stratify=train_val_labels
            )
    else:
        samples, class_names = scan_gscd(args.data_dir, keywords=keywords)
        labels = [label for _, label in samples]
        train_val, test_samples = train_test_split(
            samples, test_size=args.test_ratio, random_state=args.seed, stratify=labels
        )
        train_val_labels = [label for _, label in train_val]
        val_ratio_adjusted = args.val_ratio / max(1e-6, 1.0 - args.test_ratio)
        train_samples, val_samples = train_test_split(
            train_val, test_size=val_ratio_adjusted, random_state=args.seed, stratify=train_val_labels
        )

    train_ds = SpeechCommandDataset(
        train_samples,
        sample_rate=args.sample_rate,
        n_mels=args.n_mels,
        train=True,
        max_seconds=args.max_seconds,
        augment=not args.no_aug,
        spec_augment=not args.no_spec_aug,
    )
    val_ds = SpeechCommandDataset(
        val_samples, sample_rate=args.sample_rate, n_mels=args.n_mels, train=False, max_seconds=args.max_seconds
    )
    test_ds = SpeechCommandDataset(
        test_samples, sample_rate=args.sample_rate, n_mels=args.n_mels, train=False, max_seconds=args.max_seconds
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


def build_binary_model(num_classes: int, args) -> TinyBinaryDSCNN:
    return TinyBinaryDSCNN(
        num_classes=num_classes,
        width=args.width,
        dropout=args.dropout,
        use_scale=not args.no_weight_scale,
        scale_mode=args.weight_scale_mode,
        binary_fc=not args.fp32_fc,
        first_layer_binary=args.binary_first_layer,
        binary_policy=args.binary_policy,
        act=args.binary_act,
        embedding_dim=args.embedding_dim,
    )


def load_matching_state_dict(
    model: nn.Module,
    state: Dict[str, torch.Tensor],
    source_name: str = "checkpoint",
) -> Tuple[List[str], List[str], List[str]]:
    """Load only tensors whose names and shapes match the current model.

    This avoids hard failures when trying width=24 from a width=16 checkpoint.
    It is still best to initialize from the same width when possible.
    """
    model_state = model.state_dict()
    filtered: Dict[str, torch.Tensor] = {}
    skipped_shape: List[str] = []
    unexpected: List[str] = []
    for key, value in state.items():
        if key not in model_state:
            unexpected.append(key)
            continue
        if tuple(value.shape) != tuple(model_state[key].shape):
            skipped_shape.append(f"{key}: ckpt{tuple(value.shape)} -> model{tuple(model_state[key].shape)}")
            continue
        filtered[key] = value
    missing, _ = model.load_state_dict(filtered, strict=False)
    print(f"[INFO] Loaded {len(filtered)}/{len(model_state)} matching tensors from {source_name}")
    return list(missing), unexpected, skipped_shape


def load_fp32_init_if_needed(model: nn.Module, args, class_names: List[str]) -> None:
    if not args.fp32_init_ckpt:
        return
    ckpt = torch_load(args.fp32_init_ckpt, map_location="cpu")
    state = ckpt.get("model", ckpt)
    missing, unexpected, skipped_shape = load_matching_state_dict(model, state, args.fp32_init_ckpt)
    print(f"[INFO] Loaded initialization checkpoint: {args.fp32_init_ckpt}")
    if "class_names" in ckpt and ckpt["class_names"] != class_names:
        print("[WARN] Class names in initialization checkpoint differ from current dataset.")
        print(f"[WARN] ckpt class_names={ckpt['class_names']}")
        print(f"[WARN] data class_names={class_names}")
    if skipped_shape:
        print(f"[WARN] Skipped {len(skipped_shape)} shape-mismatched tensors during initialization.")
        for item in skipped_shape[:8]:
            print(f"[WARN]   {item}")
        if len(skipped_shape) > 8:
            print(f"[WARN]   ... {len(skipped_shape) - 8} more")
    if missing and args.verbose_init:
        print(f"[INFO] Missing keys during initialization: {missing}")
    if unexpected and args.verbose_init:
        print(f"[INFO] Unexpected keys during initialization: {unexpected}")


def build_teacher_from_ckpt(
    ckpt_path: str,
    num_classes: int,
    class_names: List[str],
    device: torch.device,
    fallback_width: int = 16,
) -> Optional[nn.Module]:
    if not ckpt_path:
        return None
    ckpt = torch_load(ckpt_path, map_location="cpu")
    state = ckpt.get("model", ckpt)
    teacher_width = int(ckpt.get("width", fallback_width))
    teacher_dropout = float(ckpt.get("dropout", 0.0))
    teacher = TinyDSCNN(num_classes=num_classes, width=teacher_width, dropout=teacher_dropout)
    missing, unexpected, skipped_shape = load_matching_state_dict(teacher, state, f"teacher {ckpt_path}")
    if skipped_shape:
        print(f"[WARN] Teacher checkpoint had {len(skipped_shape)} shape mismatches. Check --teacher_ckpt and class order.")
    if "class_names" in ckpt and ckpt["class_names"] != class_names:
        print("[WARN] Teacher class names differ from current dataset.")
        print(f"[WARN] teacher class_names={ckpt['class_names']}")
        print(f"[WARN] data class_names={class_names}")
    teacher.to(device)
    teacher.eval()
    for p in teacher.parameters():
        p.requires_grad_(False)
    print(f"[INFO] Loaded FP32 teacher: {ckpt_path} | width={teacher_width}")
    return teacher


class PrototypeCompactnessLoss(nn.Module):
    """Pull embeddings from the same class toward their class prototype.

    This is a simple few-shot-friendly representation loss. Cross entropy still
    provides inter-class discrimination, while this loss makes each keyword form
    a tighter cluster in embedding space.
    """

    def __init__(self, normalize: bool = False) -> None:
        super().__init__()
        self.normalize = bool(normalize)

    def forward(self, features: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        if features.numel() == 0:
            return torch.zeros((), device=features.device, dtype=features.dtype)
        if self.normalize:
            features = F.normalize(features, dim=1)
        classes = torch.unique(labels)
        losses = []
        for cls in classes:
            mask = labels == cls
            if int(mask.sum().item()) < 2:
                continue
            center = features[mask].mean(dim=0, keepdim=True)
            losses.append((features[mask] - center).pow(2).sum(dim=1).mean())
        if not losses:
            return torch.zeros((), device=features.device, dtype=features.dtype)
        return torch.stack(losses).mean()


class SupConLoss(nn.Module):
    """Supervised contrastive loss for keyword embeddings.

    It encourages samples with the same keyword label to be close and samples
    from different keywords to be separated in the normalized embedding space.
    """

    def __init__(self, temperature: float = 0.2, eps: float = 1e-8) -> None:
        super().__init__()
        self.temperature = float(temperature)
        self.eps = float(eps)

    def forward(self, features: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        if features.size(0) < 2:
            return torch.zeros((), device=features.device, dtype=features.dtype)
        features = F.normalize(features, dim=1)
        labels = labels.view(-1, 1)
        positive_mask = torch.eq(labels, labels.T).to(features.dtype)
        self_mask = torch.eye(features.size(0), device=features.device, dtype=features.dtype)
        positive_mask = positive_mask * (1.0 - self_mask)
        if positive_mask.sum() <= 0:
            return torch.zeros((), device=features.device, dtype=features.dtype)

        logits = torch.matmul(features, features.T) / max(self.temperature, self.eps)
        logits = logits - logits.max(dim=1, keepdim=True).values.detach()
        logits_mask = 1.0 - self_mask
        exp_logits = torch.exp(logits) * logits_mask
        log_prob = logits - torch.log(exp_logits.sum(dim=1, keepdim=True).clamp_min(self.eps))
        mean_log_prob_pos = (positive_mask * log_prob).sum(dim=1) / positive_mask.sum(dim=1).clamp_min(self.eps)
        valid = positive_mask.sum(dim=1) > 0
        return -mean_log_prob_pos[valid].mean()


@torch.no_grad()
def extract_features(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    max_samples: int = 0,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Extract embeddings, labels and predictions from a loader."""
    model.eval()
    all_features: List[torch.Tensor] = []
    all_labels: List[torch.Tensor] = []
    all_preds: List[torch.Tensor] = []
    seen = 0
    for x, y, _, _ in loader:
        x = x.to(device, non_blocking=True)
        logits, feat = model(x, return_logits_and_feature=True)
        pred = logits.argmax(dim=1).cpu()
        feat = feat.cpu()
        y_cpu = y.cpu()
        if max_samples and seen + feat.size(0) > max_samples:
            keep = max(0, max_samples - seen)
            if keep == 0:
                break
            feat = feat[:keep]
            y_cpu = y_cpu[:keep]
            pred = pred[:keep]
        all_features.append(feat)
        all_labels.append(y_cpu)
        all_preds.append(pred)
        seen += feat.size(0)
        if max_samples and seen >= max_samples:
            break
    if not all_features:
        return np.empty((0, 0), dtype=np.float32), np.empty((0,), dtype=np.int64), np.empty((0,), dtype=np.int64)
    return (
        torch.cat(all_features, dim=0).numpy(),
        torch.cat(all_labels, dim=0).numpy(),
        torch.cat(all_preds, dim=0).numpy(),
    )


def save_prototypes(features: np.ndarray, labels: np.ndarray, class_names: List[str], out_path: Union[str, Path]) -> None:
    """Save class prototypes computed from extracted embeddings."""
    if features.size == 0 or labels.size == 0:
        print("[WARN] No features available; skip prototype export.")
        return
    prototypes = []
    valid_class_ids = []
    valid_class_names = []
    for idx, name in enumerate(class_names):
        mask = labels == idx
        if mask.any():
            prototypes.append(features[mask].mean(axis=0))
            valid_class_ids.append(idx)
            valid_class_names.append(name)
    if not prototypes:
        print("[WARN] No class prototypes computed; skip prototype export.")
        return
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        out_path,
        prototypes=np.stack(prototypes).astype(np.float32),
        class_ids=np.asarray(valid_class_ids, dtype=np.int64),
        class_names=np.asarray(valid_class_names),
    )
    print(f"[INFO] Saved class prototypes: {out_path}")


def balanced_limit_features(
    features: np.ndarray,
    labels: np.ndarray,
    preds: np.ndarray,
    class_names: List[str],
    samples_per_class: int = 0,
    max_samples: int = 0,
    seed: int = 42,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Select a class-balanced subset for visualization/export.

    This avoids t-SNE plots that only show the first several classes when the
    DataLoader is ordered by class and --tsne_max_samples truncates early.
    If samples_per_class > 0, take at most that many examples per class.
    Otherwise, when max_samples > 0, distribute the budget roughly evenly
    across all classes that are present.
    """
    if features.size == 0 or labels.size == 0:
        return features, labels, preds

    rng = np.random.default_rng(seed)
    present_classes = [idx for idx in range(len(class_names)) if np.any(labels == idx)]
    if not present_classes:
        return features, labels, preds

    if samples_per_class and samples_per_class > 0:
        per_class = int(samples_per_class)
    elif max_samples and max_samples > 0 and labels.shape[0] > max_samples:
        per_class = max(1, int(np.ceil(max_samples / len(present_classes))))
    else:
        return features, labels, preds

    selected: List[int] = []
    for cls in present_classes:
        cls_idx = np.flatnonzero(labels == cls)
        if cls_idx.size > per_class:
            cls_idx = rng.choice(cls_idx, size=per_class, replace=False)
        selected.extend(cls_idx.tolist())

    selected = np.asarray(selected, dtype=np.int64)
    rng.shuffle(selected)

    if max_samples and max_samples > 0 and selected.size > max_samples:
        selected = selected[:max_samples]

    return features[selected], labels[selected], preds[selected]


def plot_training_curves(history: List[Dict[str, float]], out_dir: Union[str, Path]) -> None:
    """Plot loss and accuracy curves from the training history."""
    if not history:
        return
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception as exc:  # pragma: no cover
        print(f"[WARN] matplotlib is unavailable; skip training-curve plotting: {exc}")
        return

    out_dir = Path(out_dir)
    epochs = [row["epoch"] for row in history]
    train_loss = [row["train_loss"] for row in history]
    val_loss = [row["val_loss"] for row in history]
    train_acc = [row["train_acc"] for row in history]
    val_acc = [row["val_acc"] for row in history]

    plt.figure(figsize=(7, 5))
    plt.plot(epochs, train_loss, label="Train loss")
    plt.plot(epochs, val_loss, label="Val loss")
    if "train_total_loss" in history[-1]:
        plt.plot(epochs, [row["train_total_loss"] for row in history], label="Train total loss")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.title("Training and Validation Loss")
    plt.legend()
    plt.grid(True, linestyle="--", alpha=0.3)
    plt.tight_layout()
    plt.savefig(out_dir / "loss_curve.png", dpi=300)
    plt.close()

    plt.figure(figsize=(7, 5))
    plt.plot(epochs, train_acc, label="Train accuracy")
    plt.plot(epochs, val_acc, label="Val accuracy")
    plt.xlabel("Epoch")
    plt.ylabel("Accuracy")
    plt.title("Training and Validation Accuracy")
    plt.legend()
    plt.grid(True, linestyle="--", alpha=0.3)
    plt.tight_layout()
    plt.savefig(out_dir / "accuracy_curve.png", dpi=300)
    plt.close()
    print(f"[INFO] Saved curves: {out_dir / 'loss_curve.png'}, {out_dir / 'accuracy_curve.png'}")


def plot_tsne_embeddings(
    features: np.ndarray,
    labels: np.ndarray,
    class_names: List[str],
    out_path: Union[str, Path],
    title: str = "t-SNE of Keyword Embeddings",
    seed: int = 42,
) -> None:
    """Plot a 2-D t-SNE view of the learned embedding space."""
    if features.shape[0] < 5:
        print("[WARN] Too few features for t-SNE; skip t-SNE plotting.")
        return
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception as exc:  # pragma: no cover
        print(f"[WARN] matplotlib is unavailable; skip t-SNE plotting: {exc}")
        return

    perplexity = min(30, max(2, (features.shape[0] - 1) // 3))
    z = TSNE(
        n_components=2,
        perplexity=perplexity,
        init="pca",
        learning_rate="auto",
        random_state=seed,
    ).fit_transform(features)

    class_counts = {name: int((labels == idx).sum()) for idx, name in enumerate(class_names)}
    print(f"[INFO] t-SNE class counts: {class_counts}")

    plt.figure(figsize=(8, 6))
    for idx, name in enumerate(class_names):
        mask = labels == idx
        if mask.any():
            plt.scatter(z[mask, 0], z[mask, 1], s=14, alpha=0.75, label=name)
    plt.xlabel("t-SNE 1")
    plt.ylabel("t-SNE 2")
    plt.title(title)
    plt.legend(markerscale=1.5, fontsize=8, loc="best")
    plt.grid(True, linestyle="--", alpha=0.2)
    plt.tight_layout()
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_path, dpi=300)
    plt.close()
    print(f"[INFO] Saved t-SNE plot: {out_path}")


def compute_student_loss(
    student_logits: torch.Tensor,
    labels: torch.Tensor,
    teacher_logits: Optional[torch.Tensor],
    args,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    ce = F.cross_entropy(student_logits, labels, label_smoothing=args.label_smoothing)
    if teacher_logits is None or args.distill_alpha <= 0.0:
        zero = torch.zeros((), device=student_logits.device, dtype=student_logits.dtype)
        return ce, ce.detach(), zero
    t = float(args.distill_temperature)
    kd = F.kl_div(
        F.log_softmax(student_logits / t, dim=1),
        F.softmax(teacher_logits / t, dim=1),
        reduction="batchmean",
    ) * (t * t)
    loss = (1.0 - args.distill_alpha) * ce + args.distill_alpha * kd
    return loss, ce.detach(), kd.detach()


def count_progressive_stages(model: nn.Module, include_fc: bool = False) -> int:
    n = len([m for m in model.modules() if isinstance(m, BinaryDSConvBlock)])
    if include_fc and any(isinstance(m, BinaryLinear) for m in model.modules()):
        n += 1
    return n


def update_progressive_binarization(model: TinyBinaryDSCNN, args, epoch: int) -> str:
    """Enable binary blocks gradually.

    Stage 0 means binary modules run as FP32 latent-weight layers. Stage N means
    all target binary modules are active.
    """
    blocks = [m for m in model.modules() if isinstance(m, BinaryDSConvBlock)]
    include_fc = bool(args.progressive_include_fc)
    total_stages = len(blocks) + (1 if include_fc and model.binary_fc else 0)

    if not args.progressive_binarization:
        for block in blocks:
            block.set_binarization_enabled(True)
        model.set_binary_fc_enabled(True)
        return f"binary_stages={total_stages}/{total_stages}"

    start = int(args.progressive_start_epoch)
    end = int(args.progressive_end_epoch)
    if epoch < start:
        active = 0
    elif end <= start:
        active = total_stages
    else:
        ratio = (epoch - start + 1) / max(1, end - start + 1)
        active = int(np.ceil(ratio * total_stages))
        active = max(0, min(total_stages, active))

    active_blocks = min(active, len(blocks))
    for idx, block in enumerate(blocks):
        block.set_binarization_enabled(idx < active_blocks)
    if include_fc and model.binary_fc:
        model.set_binary_fc_enabled(active > len(blocks))
    else:
        model.set_binary_fc_enabled(True)
    return f"binary_stages={active}/{total_stages}, active_blocks={active_blocks}/{len(blocks)}"


def train(args) -> None:
    set_seed(args.seed)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    train_loader, val_loader, test_loader, class_names = make_loaders(args)
    device = torch.device(args.device if args.device else ("cuda" if torch.cuda.is_available() else "cpu"))

    model = build_binary_model(num_classes=len(class_names), args=args)
    load_fp32_init_if_needed(model, args, class_names)
    model.to(device)

    teacher_ckpt = args.teacher_ckpt.strip()
    if not teacher_ckpt and args.distill_alpha > 0.0 and args.fp32_init_ckpt:
        teacher_ckpt = args.fp32_init_ckpt
        print(f"[INFO] --teacher_ckpt not set; using --fp32_init_ckpt as teacher: {teacher_ckpt}")
    teacher = build_teacher_from_ckpt(
        teacher_ckpt,
        num_classes=len(class_names),
        class_names=class_names,
        device=device,
        fallback_width=args.width,
    ) if args.distill_alpha > 0.0 else None

    print(model)
    print_storage_report(model)
    print(f"[INFO] Device: {device}")
    print(f"[INFO] Binary policy: first_layer_binary={args.binary_first_layer}, binary_policy={args.binary_policy}, binary_fc={not args.fp32_fc}, act={args.binary_act}, weight_scale={not args.no_weight_scale}, scale_mode={args.weight_scale_mode}")
    print(f"[INFO] Distillation: enabled={teacher is not None}, alpha={args.distill_alpha}, temperature={args.distill_temperature}")
    print(f"[INFO] Progressive binarization: enabled={args.progressive_binarization}, start={args.progressive_start_epoch}, end={args.progressive_end_epoch}, include_fc={args.progressive_include_fc}")
    print(f"[INFO] Augmentation: waveform_aug={not args.no_aug}, spec_aug={not args.no_spec_aug}")
    print(f"[INFO] Representation learning: embedding_dim={args.embedding_dim}, proto_weight={args.proto_loss_weight}, contrastive_weight={args.contrastive_loss_weight}, feature_l2_norm={args.feature_l2_norm}")
    print(f"[INFO] Visualization: plot_curves={not args.no_plot_curves}, plot_tsne={args.plot_tsne}, tsne_split={args.tsne_split}, tsne_max_samples={args.tsne_max_samples}")

    prototype_loss_fn = PrototypeCompactnessLoss(normalize=args.feature_l2_norm).to(device)
    contrastive_loss_fn = SupConLoss(temperature=args.contrastive_temperature).to(device)

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)

    best_val_acc = 0.0
    history = []

    for epoch in range(1, args.epochs + 1):
        prog_status = update_progressive_binarization(model, args, epoch)
        if args.progressive_binarization:
            print(f"[INFO] Epoch {epoch:03d}: {prog_status}")
        model.train()
        running_loss = 0.0
        running_ce = 0.0
        running_kd = 0.0
        running_proto = 0.0
        running_contrastive = 0.0
        running_total = 0
        running_correct = 0

        pbar = tqdm(train_loader, desc=f"Epoch {epoch:03d}/{args.epochs}", ncols=100)
        for x, y, _, _ in pbar:
            x = x.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)
            logits, features = model(x, return_logits_and_feature=True)
            teacher_logits = None
            if teacher is not None:
                with torch.no_grad():
                    teacher_logits = teacher(x)
            cls_loss, ce_loss, kd_loss = compute_student_loss(logits, y, teacher_logits, args)
            proto_loss = prototype_loss_fn(features, y) if args.proto_loss_weight > 0 else torch.zeros((), device=device)
            contrastive_loss = contrastive_loss_fn(features, y) if args.contrastive_loss_weight > 0 else torch.zeros((), device=device)
            loss = cls_loss + args.proto_loss_weight * proto_loss + args.contrastive_loss_weight * contrastive_loss
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), max_norm=args.grad_clip)
            optimizer.step()
            if args.clamp_binary_weights:
                clamp_binary_latent_weights(model)

            pred = logits.argmax(dim=1)
            bs = y.size(0)
            running_loss += loss.item() * bs
            running_ce += ce_loss.item() * bs
            running_kd += kd_loss.item() * bs
            running_proto += proto_loss.detach().item() * bs
            running_contrastive += contrastive_loss.detach().item() * bs
            running_total += bs
            running_correct += (pred == y).sum().item()
            postfix = {
                "loss": f"{running_loss / max(1, running_total):.4f}",
                "acc": f"{running_correct / max(1, running_total):.4f}",
            }
            if teacher is not None:
                postfix["ce"] = f"{running_ce / max(1, running_total):.4f}"
                postfix["kd"] = f"{running_kd / max(1, running_total):.4f}"
            if args.proto_loss_weight > 0:
                postfix["proto"] = f"{running_proto / max(1, running_total):.4f}"
            if args.contrastive_loss_weight > 0:
                postfix["con"] = f"{running_contrastive / max(1, running_total):.4f}"
            pbar.set_postfix(**postfix)

        scheduler.step()

        train_loss = running_loss / max(1, running_total)
        train_ce = running_ce / max(1, running_total)
        train_kd = running_kd / max(1, running_total)
        train_proto = running_proto / max(1, running_total)
        train_contrastive = running_contrastive / max(1, running_total)
        train_acc = running_correct / max(1, running_total)
        val_loss, val_acc, _, _ = evaluate(model, val_loader, device)
        row = {
            "epoch": epoch,
            "train_total_loss": train_loss,
            "train_loss": train_ce,
            "train_ce": train_ce,
            "train_kd": train_kd,
            "train_proto": train_proto,
            "train_contrastive": train_contrastive,
            "train_acc": train_acc,
            "val_loss": val_loss,
            "val_acc": val_acc,
            "lr": optimizer.param_groups[0]["lr"],
            "progressive_status": prog_status,
        }
        history.append(row)
        print(
            f"Epoch {epoch:03d}: "
            f"train_total_loss={train_loss:.4f} train_ce={train_ce:.4f} "
            f"train_acc={train_acc:.4f} val_loss={val_loss:.4f} val_acc={val_acc:.4f} "
            f"proto={train_proto:.4f} contrastive={train_contrastive:.4f} "
            f"{prog_status}"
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
            "model_type": "tiny_binary_dscnn",
            "use_scale": not args.no_weight_scale,
            "weight_scale_mode": args.weight_scale_mode,
            "binary_fc": not args.fp32_fc,
            "first_layer_binary": args.binary_first_layer,
            "binary_policy": args.binary_policy,
            "binary_act": args.binary_act,
            "embedding_dim": args.embedding_dim,
            "storage_estimate": estimate_storage_bits(model),
            "representation_learning": {
                "embedding_dim": args.embedding_dim,
                "proto_loss_weight": args.proto_loss_weight,
                "contrastive_loss_weight": args.contrastive_loss_weight,
                "contrastive_temperature": args.contrastive_temperature,
                "feature_l2_norm": args.feature_l2_norm,
            },
            "distillation": {
                "teacher_ckpt": teacher_ckpt,
                "alpha": args.distill_alpha,
                "temperature": args.distill_temperature,
                "label_smoothing": args.label_smoothing,
            },
            "progressive_binarization": {
                "enabled": args.progressive_binarization,
                "start_epoch": args.progressive_start_epoch,
                "end_epoch": args.progressive_end_epoch,
                "include_fc": args.progressive_include_fc,
            },
        }
        torch.save(ckpt, out_dir / "last.pt")
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            torch.save(ckpt, out_dir / "best.pt")
            print(f"[INFO] Saved best checkpoint: val_acc={best_val_acc:.4f}")

        with open(out_dir / "history.json", "w", encoding="utf-8") as f:
            json.dump(history, f, indent=2, ensure_ascii=False)
        if not args.no_plot_curves:
            plot_training_curves(history, out_dir)

    print("[INFO] Loading best checkpoint for test evaluation...")
    best = torch_load(out_dir / "best.pt", map_location=device)
    model.load_state_dict(best["model"])
    # Evaluate the deployable binary model, not a partially enabled progressive stage.
    for block in [m for m in model.modules() if isinstance(m, BinaryDSConvBlock)]:
        block.set_binarization_enabled(True)
    model.set_binary_fc_enabled(True)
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

    # V4 representation export and visualization. The test split is useful for
    # showing final class separation; train prototypes are useful for few-shot /
    # incremental keyword matching.
    model.to(device)
    if args.save_embeddings or args.plot_tsne:
        train_feat, train_lab, _ = extract_features(model, train_loader, device, max_samples=args.prototype_max_samples)
        save_prototypes(train_feat, train_lab, class_names, out_dir / "class_prototypes_train.npz")

    if args.save_embeddings or (args.plot_tsne and args.tsne_split in {"val", "both"}):
        val_feat, val_lab, val_pred = extract_features(model, val_loader, device, max_samples=0)
        val_feat, val_lab, val_pred = balanced_limit_features(
            val_feat, val_lab, val_pred, class_names,
            samples_per_class=args.tsne_samples_per_class,
            max_samples=args.tsne_max_samples,
            seed=args.seed,
        )
        if args.save_embeddings:
            np.savez_compressed(out_dir / "embeddings_val.npz", features=val_feat, labels=val_lab, preds=val_pred, class_names=np.asarray(class_names))
        if args.plot_tsne and args.tsne_split in {"val", "both"}:
            plot_tsne_embeddings(val_feat, val_lab, class_names, out_dir / "tsne_val.png", title="t-SNE of Validation Keyword Embeddings", seed=args.seed)

    if args.save_embeddings or (args.plot_tsne and args.tsne_split in {"test", "both"}):
        test_feat, test_lab, test_pred = extract_features(model, test_loader, device, max_samples=0)
        test_feat, test_lab, test_pred = balanced_limit_features(
            test_feat, test_lab, test_pred, class_names,
            samples_per_class=args.tsne_samples_per_class,
            max_samples=args.tsne_max_samples,
            seed=args.seed,
        )
        if args.save_embeddings:
            np.savez_compressed(out_dir / "embeddings_test.npz", features=test_feat, labels=test_lab, preds=test_pred, class_names=np.asarray(class_names))
        if args.plot_tsne and args.tsne_split in {"test", "both"}:
            plot_tsne_embeddings(test_feat, test_lab, class_names, out_dir / "tsne_test.png", title="t-SNE of Test Keyword Embeddings", seed=args.seed)

    export_packed_binary_weights(model.cpu(), out_dir / "packed_binary_weights.npz")


# -------------------------
# Inference / export
# -------------------------
def load_model_from_ckpt(ckpt_path: str, device: torch.device) -> Tuple[TinyBinaryDSCNN, Dict]:
    ckpt = torch_load(ckpt_path, map_location=device)
    class_names = ckpt["class_names"]
    model = TinyBinaryDSCNN(
        num_classes=len(class_names),
        width=int(ckpt.get("width", 16)),
        dropout=float(ckpt.get("dropout", 0.0)),
        use_scale=bool(ckpt.get("use_scale", True)),
        scale_mode=str(ckpt.get("weight_scale_mode", "per_channel")),
        binary_fc=bool(ckpt.get("binary_fc", False)),
        first_layer_binary=bool(ckpt.get("first_layer_binary", False)),
        binary_policy=str(ckpt.get("binary_policy", "pw_weight")),
        act=str(ckpt.get("binary_act", "relu")),
        embedding_dim=int(ckpt.get("embedding_dim", 0)),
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
        [(args.wav_path, 0)], sample_rate=sample_rate, n_mels=n_mels, train=False, max_seconds=args.max_seconds
    )
    feat, _, _ = dataset[0]
    x = feat.unsqueeze(0).unsqueeze(0).to(device)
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

    traced = torch.jit.trace(model, dummy)
    ts_path = out_dir / "tiny_binary_dscnn_kws.torchscript.pt"
    traced.save(str(ts_path))
    print(f"[INFO] Saved TorchScript model: {ts_path}")

    onnx_path = out_dir / "tiny_binary_dscnn_kws.onnx"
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

    export_packed_binary_weights(model, out_dir / "packed_binary_weights.npz")

    with open(out_dir / "export_meta.json", "w", encoding="utf-8") as f:
        json.dump(
            {
                "class_names": ckpt["class_names"],
                "sample_rate": int(ckpt.get("sample_rate", args.sample_rate)),
                "n_mels": n_mels,
                "input_shape": "[batch, 1, n_mels, time]",
                "feature": "per-utterance normalized log-mel spectrogram",
                "model_type": "tiny_binary_dscnn",
                "embedding_dim": int(ckpt.get("embedding_dim", 0)),
                "binary_policy": {
                    "first_layer_binary": bool(ckpt.get("first_layer_binary", False)),
                    "binary_policy": str(ckpt.get("binary_policy", "pw_weight")),
                    "binary_fc": bool(ckpt.get("binary_fc", False)),
                    "use_scale": bool(ckpt.get("use_scale", True)),
                    "weight_scale_mode": str(ckpt.get("weight_scale_mode", "per_channel")),
                    "bn_precision": "fp32 during training; can be fused for deployment",
                },
                "storage_estimate": estimate_storage_bits(model),
            },
            f,
            indent=2,
            ensure_ascii=False,
        )
    print_storage_report(model)


# -------------------------
# CLI
# -------------------------
def build_argparser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Tiny Binary PyTorch DS-CNN for keyword spotting")
    parser.add_argument("--mode", choices=["train", "infer", "export"], default="train")
    parser.add_argument("--data_dir", default=r"D:\gzp\post_grats\voice_recog\dataset\GSCD")
    parser.add_argument("--out_dir", default="runs_binary_kws")
    parser.add_argument("--ckpt", default="runs_binary_kws/best.pt")
    parser.add_argument("--wav_path", default="")

    parser.add_argument(
        "--keywords",
        default=DEFAULT_KEYWORDS,
        help="Comma-separated class order. Use --keywords '' to scan all folders.",
    )

    parser.add_argument("--download", action="store_true", help="Download and extract Google Speech Commands before running.")
    parser.add_argument("--download_only", action="store_true", help="Only download/extract dataset, then exit.")
    parser.add_argument("--gsc_version", choices=["v0.01", "v0.02"], default="v0.02")
    parser.add_argument("--force_download", action="store_true", help="Download archive again even if it already exists.")
    parser.add_argument("--force_extract", action="store_true", help="Extract archive again even if keyword folders already exist.")
    parser.add_argument("--use_official_split", action="store_true", help="Use validation_list.txt/testing_list.txt when available.")

    parser.add_argument("--sample_rate", type=int, default=16000)
    parser.add_argument("--n_mels", type=int, default=40)
    parser.add_argument("--max_seconds", type=float, default=None, help="Optional max audio length. None means variable length.")

    parser.add_argument("--epochs", type=int, default=80)
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=2e-4, help="For binary fine-tuning from FP32, 1e-4 to 3e-4 is usually safer.")
    parser.add_argument("--weight_decay", type=float, default=1e-5)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--width", type=int, default=16, help="16 is tiny; 24 is usually more accurate.")

    # V4 representation / few-shot learning options.
    parser.add_argument("--embedding_dim", type=int, default=0, help="0 keeps V3-compatible pooled features; >0 adds an embedding projection head, e.g. 64 or 128.")
    parser.add_argument("--proto_loss_weight", type=float, default=0.0, help="Weight for prototype compactness loss. Try 0.05~0.2 for few-shot-friendly embeddings.")
    parser.add_argument("--contrastive_loss_weight", type=float, default=0.0, help="Weight for supervised contrastive loss. Try 0.01~0.1.")
    parser.add_argument("--contrastive_temperature", type=float, default=0.2, help="Temperature for supervised contrastive loss.")
    parser.add_argument("--feature_l2_norm", action="store_true", help="L2-normalize features inside prototype loss.")
    parser.add_argument("--save_embeddings", action="store_true", help="Save validation/test embeddings and train-set class prototypes as .npz files.")
    parser.add_argument("--prototype_max_samples", type=int, default=0, help="Max train samples for prototype export. 0 means all samples.")
    parser.add_argument("--plot_tsne", action="store_true", help="Plot t-SNE of learned embeddings after training.")
    parser.add_argument("--tsne_split", choices=["val", "test", "both"], default="test", help="Which split to visualize with t-SNE.")
    parser.add_argument("--tsne_max_samples", type=int, default=2000, help="Max samples used for t-SNE to avoid very slow visualization.")
    parser.add_argument("--tsne_samples_per_class", type=int, default=0, help="Balanced t-SNE sampling: max examples per class. 0 means distribute --tsne_max_samples across present classes.")
    parser.add_argument("--no_plot_curves", action="store_true", help="Disable automatic loss/accuracy curve plotting.")
    parser.add_argument("--val_ratio", type=float, default=0.10)
    parser.add_argument("--test_ratio", type=float, default=0.10)
    parser.add_argument("--num_workers", type=int, default=0, help="Use 0 if audio reading has worker/backend issues on AutoDL.")
    parser.add_argument("--device", default="", help="cuda, cpu, or empty for auto")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--topk", type=int, default=5)
    parser.add_argument("--grad_clip", type=float, default=5.0)
    parser.add_argument("--no_aug", action="store_true", help="Disable waveform augmentation during binary fine-tuning.")
    parser.add_argument("--no_spec_aug", action="store_true", help="Disable SpecAugment during binary fine-tuning.")

    parser.add_argument("--fp32_init_ckpt", default="", help="Optional FP32 TinyDSCNN checkpoint for binary fine-tuning.")
    parser.add_argument("--binary_first_layer", action="store_true", help="Also binarize the first convolution. Not recommended for accuracy.")
    parser.add_argument("--fp32_fc", action="store_true", default=True, help="Keep final classifier Linear in FP32 instead of binary. Default=True in v2 for accuracy.")
    parser.add_argument("--binary_fc", dest="fp32_fc", action="store_false", help="Use binary final classifier. More compact but usually less accurate.")
    parser.add_argument("--binary_policy", choices=["fp32", "pw_weight", "pw_weight_act", "all_weight", "full_bnn"], default="pw_weight", help="Binarization policy for DSConv blocks. Start with pw_weight; avoid full_bnn until the hybrid model works.")
    parser.add_argument("--binary_act", choices=["relu", "hardtanh"], default="relu", help="Activation used after BN. ReLU is better for FP32 checkpoint compatibility.")
    parser.add_argument("--no_weight_scale", action="store_true", help="Disable XNOR-style binary weight scaling alpha.")
    parser.add_argument("--weight_scale_mode", choices=["per_channel", "per_tensor"], default="per_channel", help="XNOR scaling alpha granularity. per_channel is usually more accurate; per_tensor is slightly simpler for deployment.")
    parser.add_argument("--clamp_binary_weights", action=argparse.BooleanOptionalAction, default=True, help="Clamp latent binary weights to [-1,1] after each update.")
    parser.add_argument("--verbose_init", action="store_true", help="Print full missing/unexpected key lists when loading checkpoints.")

    # Knowledge distillation: FP32 teacher -> binary student.
    parser.add_argument("--teacher_ckpt", default="", help="Optional FP32 TinyDSCNN teacher checkpoint. If empty and --distill_alpha>0, --fp32_init_ckpt is used as teacher.")
    parser.add_argument("--distill_alpha", type=float, default=0.0, help="Weight of teacher KL loss. 0 disables distillation. Try 0.3~0.7.")
    parser.add_argument("--distill_temperature", type=float, default=3.0, help="Softmax temperature for teacher-student KL distillation.")
    parser.add_argument("--label_smoothing", type=float, default=0.0, help="Optional label smoothing for cross entropy. Try 0.02~0.05 if validation oscillates.")

    # Progressive binarization.
    parser.add_argument("--progressive_binarization", action="store_true", help="Enable binary blocks gradually instead of all at epoch 1.")
    parser.add_argument("--progressive_start_epoch", type=int, default=1, help="First epoch where a binary stage is enabled.")
    parser.add_argument("--progressive_end_epoch", type=int, default=20, help="Epoch by which all binary stages are enabled.")
    parser.add_argument("--progressive_include_fc", action="store_true", help="If --binary_fc is used, also enable binary FC as the last progressive stage.")
    return parser


def main() -> None:
    # The warning is harmless but very noisy in torchaudio 2.8.
    warnings.filterwarnings("ignore", message=".*torchaudio.load_with_torchcodec.*")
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
