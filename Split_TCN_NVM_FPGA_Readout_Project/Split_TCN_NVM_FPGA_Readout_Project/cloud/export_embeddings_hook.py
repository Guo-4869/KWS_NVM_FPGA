"""
把本文件中的 extract_embedding() 接入你现有的Tiny-TCN训练脚本。

推荐直接在原模型类中增加 forward_features()：
    stem -> 4 blocks -> masked mean/max pool -> concat
并返回 [B,24]。
"""
from __future__ import annotations
import numpy as np
import torch


@torch.inference_mode()
def export_embeddings(model, dataloader, output_npz: str, device: str = "cuda"):
    model.eval().to(device)
    all_x, all_y, all_paths = [], [], []

    for batch in dataloader:
        # 按你的Dataset返回格式调整
        features, lengths, labels, paths = batch
        embedding = model.forward_features(
            features.to(device),
            lengths.to(device),
        )
        all_x.append(embedding.cpu().numpy().astype(np.float32))
        all_y.append(labels.numpy().astype(np.int64))
        all_paths.extend(paths)

    np.savez_compressed(
        output_npz,
        embeddings=np.concatenate(all_x),
        labels=np.concatenate(all_y),
        paths=np.asarray(all_paths),
    )
