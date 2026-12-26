"""Reproducible synthetic ML datasets tailored for CPU/GPU training & inference benchmarks."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Tuple

import numpy as np


@dataclass
class DatasetBundle:
    name: str
    task: str
    X_train: np.ndarray
    y_train: np.ndarray
    X_val: np.ndarray
    y_val: np.ndarray
    input_shape: Tuple[int, ...]
    num_classes: int


def _split(
    X: np.ndarray, y: np.ndarray, val_frac: float, rng: np.random.Generator
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    idx = rng.permutation(len(X))
    cut = int(len(X) * (1.0 - val_frac))
    tr, va = idx[:cut], idx[cut:]
    return X[tr], y[tr], X[va], y[va]


def make_spiral(n_samples: int = 6000, n_classes: int = 4, noise: float = 0.22, seed: int = 42) -> DatasetBundle:
    """Nonlinear multi-class spiral dataset (expanded with harmonic features)."""
    rng = np.random.default_rng(seed)
    per_class = max(16, n_samples // n_classes)
    X_list, y_list = [], []
    for k in range(n_classes):
        r = np.linspace(0.05, 1.0, per_class, dtype=np.float32)
        t = np.linspace(k * 4.0, (k + 1.0) * 4.0, per_class, dtype=np.float32) + rng.normal(
            0, noise, per_class
        ).astype(np.float32)
        x0 = r * np.sin(t)
        x1 = r * np.cos(t)
        feats = np.stack([x0, x1, r, np.sin(2 * t), np.cos(2 * t), x0 * x1, x0**2, x1**2], axis=1)
        X_list.append(feats.astype(np.float32))
        y_list.append(np.full(per_class, k, dtype=np.int64))
    X = np.concatenate(X_list, axis=0)
    y = np.concatenate(y_list, axis=0)
    X_tr, y_tr, X_va, y_va = _split(X, y, 0.2, rng)
    return DatasetBundle(
        name="spiral",
        task="classification",
        X_train=X_tr,
        y_train=y_tr,
        X_val=X_va,
        y_val=y_va,
        input_shape=(X.shape[1],),
        num_classes=n_classes,
    )


def make_moons(n_samples: int = 6000, noise: float = 0.14, seed: int = 42) -> DatasetBundle:
    rng = np.random.default_rng(seed)
    half = n_samples // 2
    t1 = np.linspace(0, np.pi, half, dtype=np.float32)
    t2 = np.linspace(0, np.pi, n_samples - half, dtype=np.float32)
    x1 = np.stack([np.cos(t1), np.sin(t1)], axis=1)
    x2 = np.stack([1.0 - np.cos(t2), 0.5 - np.sin(t2)], axis=1)
    X_raw = np.concatenate([x1, x2], axis=0) + rng.normal(0, noise, (n_samples, 2)).astype(np.float32)
    # Add mild radial/polynomial features to make hidden dims richer
    r = np.linalg.norm(X_raw, axis=1, keepdims=True)
    X = np.concatenate([X_raw, X_raw**2, r, (X_raw[:, :1] * X_raw[:, 1:])], axis=1).astype(np.float32)
    y = np.concatenate([np.zeros(half, dtype=np.int64), np.ones(n_samples - half, dtype=np.int64)])
    X_tr, y_tr, X_va, y_va = _split(X, y, 0.2, rng)
    return DatasetBundle(
        name="moons",
        task="classification",
        X_train=X_tr,
        y_train=y_tr,
        X_val=X_va,
        y_val=y_va,
        input_shape=(X.shape[1],),
        num_classes=2,
    )


def make_high_dim(
    n_samples: int = 6000, n_features: int = 128, n_classes: int = 8, seed: int = 42
) -> DatasetBundle:
    """High-dimensional clustered classification benchmark stressing large GEMM layers."""
    rng = np.random.default_rng(seed)
    centers = rng.normal(0, 1.35, size=(n_classes, n_features)).astype(np.float32)
    y = rng.integers(0, n_classes, size=n_samples, dtype=np.int64)
    X = centers[y] + rng.normal(0, 1.0, size=(n_samples, n_features)).astype(np.float32)
    X_tr, y_tr, X_va, y_va = _split(X, y, 0.2, rng)
    return DatasetBundle(
        name="high_dim",
        task="classification",
        X_train=X_tr,
        y_train=y_tr,
        X_val=X_va,
        y_val=y_va,
        input_shape=(n_features,),
        num_classes=n_classes,
    )


def make_vision_grid(n_samples: int = 3200, size: int = 28, seed: int = 42) -> DatasetBundle:
    """
    Synthetic 1x28x28 geometric pattern classification (4 classes:
    horizontal bar, vertical bar, diagonal, hollow ring) for CNN & Transformer benchmarks.
    """
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:size, 0:size].astype(np.float32)
    y = rng.integers(0, 4, size=n_samples, dtype=np.int64)
    X = np.zeros((n_samples, 1, size, size), dtype=np.float32)

    for i in range(n_samples):
        cls = int(y[i])
        cx = rng.uniform(7.0, size - 7.0)
        cy = rng.uniform(7.0, size - 7.0)
        if cls == 0:
            img = np.exp(-((yy - cy) ** 2) / 5.0)
        elif cls == 1:
            img = np.exp(-((xx - cx) ** 2) / 5.0)
        elif cls == 2:
            d = (xx - cx) - (yy - cy)
            img = np.exp(-(d**2) / 8.0)
        else:
            rad = np.sqrt((xx - cx) ** 2 + (yy - cy) ** 2)
            r0 = rng.uniform(5.0, 9.0)
            img = np.exp(-((rad - r0) ** 2) / 4.5)
        img += rng.normal(0.0, 0.18, size=(size, size)).astype(np.float32)
        X[i, 0] = img

    X_tr, y_tr, X_va, y_va = _split(X, y, 0.2, rng)
    return DatasetBundle(
        name="vision_grid",
        task="classification",
        X_train=X_tr,
        y_train=y_tr,
        X_val=X_va,
        y_val=y_va,
        input_shape=(1, size, size),
        num_classes=4,
    )


def load_dataset(name: str, n_samples: int = 4096, seed: int = 42) -> DatasetBundle:
    if name == "spiral":
        return make_spiral(n_samples=n_samples, seed=seed)
    if name == "moons":
        return make_moons(n_samples=n_samples, seed=seed)
    if name == "high_dim":
        return make_high_dim(n_samples=n_samples, seed=seed)
    if name == "vision_grid":
        return make_vision_grid(n_samples=n_samples, seed=seed)
    raise ValueError(f"Unknown dataset '{name}'. Choose from: spiral, moons, high_dim, vision_grid.")
