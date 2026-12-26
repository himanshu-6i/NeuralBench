"""PyTorch ML architectures + analytical FLOPs estimators + pure NumPy MLP baseline."""

from __future__ import annotations

import math
from typing import Tuple

import numpy as np
import torch
import torch.nn as nn


class BenchMLP(nn.Module):
    def __init__(self, in_features: int, num_classes: int, hidden: int = 256, depth: int = 3) -> None:
        super().__init__()
        self.flatten = nn.Flatten()
        layers = []
        d = in_features
        for _ in range(depth):
            layers.append(nn.Linear(d, hidden))
            layers.append(nn.GELU())
            d = hidden
        layers.append(nn.Linear(d, num_classes))
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(self.flatten(x))


class ResBlock(nn.Module):
    def __init__(self, dim: int) -> None:
        super().__init__()
        self.fc1 = nn.Linear(dim, dim)
        self.norm1 = nn.LayerNorm(dim)
        self.act = nn.GELU()
        self.fc2 = nn.Linear(dim, dim)
        self.norm2 = nn.LayerNorm(dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.act(self.norm1(self.fc1(x)))
        h = self.norm2(self.fc2(h))
        return self.act(x + h)


class ResidualMLP(nn.Module):
    def __init__(self, in_features: int, num_classes: int, hidden: int = 256, blocks: int = 3) -> None:
        super().__init__()
        self.flatten = nn.Flatten()
        self.proj = nn.Sequential(nn.Linear(in_features, hidden), nn.GELU())
        self.blocks = nn.Sequential(*[ResBlock(hidden) for _ in range(blocks)])
        self.head = nn.Linear(hidden, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.proj(self.flatten(x))
        h = self.blocks(h)
        return self.head(h)


class BenchConvNet(nn.Module):
    def __init__(self, input_shape: Tuple[int, ...], num_classes: int, width: int = 32) -> None:
        super().__init__()
        c = input_shape[0] if len(input_shape) == 3 else 1
        self.features = nn.Sequential(
            nn.Conv2d(c, width, kernel_size=3, padding=1),
            nn.BatchNorm2d(width),
            nn.ReLU(inplace=False),
            nn.MaxPool2d(2),
            nn.Conv2d(width, width * 2, kernel_size=3, padding=1),
            nn.BatchNorm2d(width * 2),
            nn.ReLU(inplace=False),
            nn.MaxPool2d(2),
            nn.Conv2d(width * 2, width * 2, kernel_size=3, padding=1),
            nn.ReLU(inplace=False),
            nn.AdaptiveAvgPool2d((2, 2)),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(width * 2 * 4, 128),
            nn.ReLU(inplace=False),
            nn.Linear(128, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.dim() == 2:
            side = int(math.ceil(math.sqrt(x.shape[1])))
            pad = side * side - x.shape[1]
            if pad > 0:
                x = torch.nn.functional.pad(x, (0, pad))
            x = x.view(x.shape[0], 1, side, side)
        return self.classifier(self.features(x))


class MiniTransformer(nn.Module):
    """Compact Transformer encoder treating input features/patches as token sequences."""

    def __init__(
        self,
        in_features: int,
        num_classes: int,
        d_model: int = 128,
        nhead: int = 4,
        num_layers: int = 2,
        seq_len: int = 16,
    ) -> None:
        super().__init__()
        self.seq_len = seq_len
        self.token_dim = max(1, math.ceil(in_features / seq_len))
        self.padded_in = self.seq_len * self.token_dim
        self.input_proj = nn.Linear(self.token_dim, d_model)
        self.pos_emb = nn.Parameter(torch.randn(1, seq_len, d_model) * 0.02)
        enc_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=d_model * 4,
            dropout=0.0,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(enc_layer, num_layers=num_layers)
        self.norm = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        flat = x.flatten(1)
        if flat.shape[1] < self.padded_in:
            flat = torch.nn.functional.pad(flat, (0, self.padded_in - flat.shape[1]))
        elif flat.shape[1] > self.padded_in:
            flat = flat[:, : self.padded_in]
        tokens = flat.view(flat.shape[0], self.seq_len, self.token_dim)
        h = self.input_proj(tokens) + self.pos_emb
        h = self.encoder(h)
        h = self.norm(h.mean(dim=1))
        return self.head(h)


def build_model(
    arch: str, input_shape: Tuple[int, ...], num_classes: int, hidden_dim: int = 256
) -> nn.Module:
    in_features = int(math.prod(input_shape))
    if arch == "mlp":
        return BenchMLP(in_features, num_classes, hidden=hidden_dim, depth=3)
    if arch == "resnet_mlp":
        return ResidualMLP(in_features, num_classes, hidden=hidden_dim, blocks=3)
    if arch == "cnn":
        width = max(16, min(64, hidden_dim // 4))
        return BenchConvNet(input_shape, num_classes, width=width)
    if arch == "transformer":
        d_model = max(64, min(256, (hidden_dim // 4) * 4))
        seq_len = 16 if in_features >= 16 else max(4, in_features)
        return MiniTransformer(in_features, num_classes, d_model=d_model, nhead=4, num_layers=2, seq_len=seq_len)
    raise ValueError(f"Unknown model architecture '{arch}'.")


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())


def model_size_mb(model: nn.Module) -> float:
    total_bytes = 0
    for p in model.parameters():
        total_bytes += p.numel() * p.element_size()
    for b in model.buffers():
        total_bytes += b.numel() * b.element_size()
    return total_bytes / (1024.0 * 1024.0)


def estimate_forward_flops_per_sample(model: nn.Module, input_shape: Tuple[int, ...]) -> float:
    """Estimate forward-pass FLOPs for batch=1 via forward hooks on Linear/Conv2d/MHA."""
    flops = 0.0
    hooks = []

    def linear_hook(mod: nn.Linear, inp, out):
        nonlocal flops
        n_vecs = out.numel() / max(mod.out_features, 1)
        flops += 2.0 * n_vecs * mod.in_features * mod.out_features

    def conv_hook(mod: nn.Conv2d, inp, out):
        nonlocal flops
        bs, c_out, h_out, w_out = out.shape
        kh, kw = mod.kernel_size
        flops += 2.0 * bs * c_out * h_out * w_out * (mod.in_channels / mod.groups) * kh * kw

    def mha_hook(mod: nn.MultiheadAttention, inp, out):
        nonlocal flops
        q = inp[0]
        if q.dim() == 3:
            seq = q.shape[1] if mod.batch_first else q.shape[0]
            d = mod.embed_dim
            # QK^T + AV attention score FLOPs (linear projections counted separately when applicable)
            flops += 4.0 * seq * seq * d

    for m in model.modules():
        if isinstance(m, nn.Linear):
            hooks.append(m.register_forward_hook(linear_hook))
        elif isinstance(m, nn.Conv2d):
            hooks.append(m.register_forward_hook(conv_hook))
        elif isinstance(m, nn.MultiheadAttention):
            hooks.append(m.register_forward_hook(mha_hook))

    was_training = model.training
    model.eval()
    device = next(model.parameters()).device
    with torch.inference_mode():
        dummy = torch.zeros((1, *input_shape), dtype=torch.float32, device=device)
        model(dummy)
    for h in hooks:
        h.remove()
    if was_training:
        model.train()
    return float(flops)


class NumpyBaselineMLP:
    """Pure NumPy 2-layer MLP (ReLU + Softmax CE) for framework overhead comparisons."""

    def __init__(self, in_features: int, hidden: int, num_classes: int, seed: int = 42) -> None:
        rng = np.random.default_rng(seed)
        self.W1 = (rng.standard_normal((in_features, hidden)) * np.sqrt(2.0 / in_features)).astype(np.float32)
        self.b1 = np.zeros((1, hidden), dtype=np.float32)
        self.W2 = (rng.standard_normal((hidden, num_classes)) * np.sqrt(2.0 / hidden)).astype(np.float32)
        self.b2 = np.zeros((1, num_classes), dtype=np.float32)

    def forward(self, X: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        z1 = X @ self.W1 + self.b1
        a1 = np.maximum(0.0, z1)
        logits = a1 @ self.W2 + self.b2
        return z1, a1, logits

    def train_step(self, X: np.ndarray, y: np.ndarray, lr: float) -> Tuple[float, float]:
        bs = len(X)
        z1, a1, logits = self.forward(X)
        shifted = logits - logits.max(axis=1, keepdims=True)
        exp_l = np.exp(shifted)
        probs = exp_l / exp_l.sum(axis=1, keepdims=True)
        loss = float(-np.mean(np.log(np.clip(probs[np.arange(bs), y], 1e-12, 1.0))))
        acc = float(np.mean(np.argmax(probs, axis=1) == y))

        dlogits = probs
        dlogits[np.arange(bs), y] -= 1.0
        dlogits /= bs

        dW2 = a1.T @ dlogits
        db2 = dlogits.sum(axis=0, keepdims=True)
        da1 = dlogits @ self.W2.T
        dz1 = da1 * (z1 > 0.0)
        dW1 = X.T @ dz1
        db1 = dz1.sum(axis=0, keepdims=True)

        self.W2 -= lr * dW2
        self.b2 -= lr * db2
        self.W1 -= lr * dW1
        self.b1 -= lr * db1
        return loss, acc
