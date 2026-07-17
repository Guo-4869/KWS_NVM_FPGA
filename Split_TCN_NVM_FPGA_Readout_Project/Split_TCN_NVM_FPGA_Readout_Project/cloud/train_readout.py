from __future__ import annotations
import argparse, json
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset


def load_npz(path):
    z = np.load(path)
    x = torch.from_numpy(z["embeddings"]).float()
    y = torch.from_numpy(z["labels"]).long()
    if x.ndim != 2 or x.shape[1] != 24:
        raise ValueError(f"Expected embeddings [N,24], got {tuple(x.shape)}")
    return x, y


@torch.inference_mode()
def evaluate(model, loader, device):
    model.eval()
    correct = total = 0
    loss_sum = 0.0
    ce = nn.CrossEntropyLoss(reduction="sum")
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        logits = model(x)
        loss_sum += ce(logits, y).item()
        correct += (logits.argmax(1) == y).sum().item()
        total += y.numel()
    return {"loss": loss_sum / total, "accuracy": correct / total}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--train_npz", required=True)
    p.add_argument("--val_npz", required=True)
    p.add_argument("--test_npz", required=True)
    p.add_argument("--out_dir", required=True)
    p.add_argument("--epochs", type=int, default=100)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--batch_size", type=int, default=256)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = p.parse_args()

    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)

    xt, yt = load_npz(args.train_npz)
    xv, yv = load_npz(args.val_npz)
    xs, ys = load_npz(args.test_npz)

    train_loader = DataLoader(TensorDataset(xt, yt), args.batch_size, shuffle=True)
    val_loader = DataLoader(TensorDataset(xv, yv), 1024)
    test_loader = DataLoader(TensorDataset(xs, ys), 1024)

    model = nn.Linear(24, 10).to(args.device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    ce = nn.CrossEntropyLoss()
    best = -1.0

    for epoch in range(args.epochs):
        model.train()
        for x, y in train_loader:
            x, y = x.to(args.device), y.to(args.device)
            opt.zero_grad(set_to_none=True)
            loss = ce(model(x), y)
            loss.backward()
            opt.step()

        val = evaluate(model, val_loader, args.device)
        print(f"epoch={epoch:03d} val_acc={val['accuracy']:.4f}")
        if val["accuracy"] > best:
            best = val["accuracy"]
            torch.save(
                {"state_dict": model.state_dict(), "epoch": epoch, "val": val},
                out / "best_readout.pt",
            )

    ckpt = torch.load(out / "best_readout.pt", map_location=args.device, weights_only=False)
    model.load_state_dict(ckpt["state_dict"])
    metrics = {
        "val": evaluate(model, val_loader, args.device),
        "test": evaluate(model, test_loader, args.device),
    }
    (out / "metrics.json").write_text(json.dumps(metrics, indent=2))
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
