import torch
from tiny_tcn_kws_pytorch_autodl import TinyTCN

ckpt_path = "best.pt"
ckpt = torch.load(
    ckpt_path,
    map_location="cpu",
    weights_only=False,
)

model = TinyTCN(
    num_classes=len(ckpt["class_names"]),
    n_mels=int(ckpt.get("n_mels", 40)),
    width=int(ckpt.get("width", 24)),
    num_blocks=int(ckpt.get("num_blocks", 4)),
    kernel_size=int(ckpt.get("kernel_size", 5)),
    expansion=int(ckpt.get("expansion", 2)),
    dropout=float(ckpt.get("dropout", 0.1)),
)

model.load_state_dict(ckpt["model"])

num_params = sum(p.numel() for p in model.parameters())
trainable_params = sum(
    p.numel() for p in model.parameters() if p.requires_grad
)

fp32_bytes = sum(
    p.numel() * p.element_size()
    for p in model.parameters()
)

print(f"总参数量: {num_params:,}")
print(f"可训练参数量: {trainable_params:,}")
print(f"FP32参数大小: {fp32_bytes / 1024:.2f} KiB")
print(f"理论INT8参数大小: {num_params / 1024:.2f} KiB")