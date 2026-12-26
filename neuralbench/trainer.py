"""Real ML model training benchmark (PyTorch CPU/CUDA/AMP + pure NumPy MLP baseline)."""

from __future__ import annotations

import math
import time
from typing import Any, Callable, Dict, List, Optional

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from neuralbench.datasets import load_dataset
from neuralbench.models import (
    NumpyBaselineMLP,
    build_model,
    count_parameters,
    estimate_forward_flops_per_sample,
    model_size_mb,
)
from neuralbench.storage import get_store


def run_training_benchmark(
    dataset_name: str = "spiral",
    arch: str = "mlp",
    epochs: int = 12,
    batch_size: int = 64,
    learning_rate: float = 1e-3,
    hidden_dim: int = 256,
    n_samples: int = 4096,
    device_pref: str = "auto",
    use_amp: bool = False,
    include_numpy_baseline: bool = False,
    progress_cb: Optional[Callable[[Dict[str, Any]], None]] = None,
    save: bool = True,
) -> Dict[str, Any]:
    """Train a model while capturing epoch-level throughput, loss, accuracy, and FLOPs/s."""
    torch.manual_seed(42)
    np.random.seed(42)

    bundle = load_dataset(dataset_name, n_samples=n_samples, seed=42)
    cuda_avail = torch.cuda.is_available()
    if device_pref == "cuda" and cuda_avail:
        device = torch.device("cuda")
    elif device_pref == "auto" and cuda_avail:
        device = torch.device("cuda")
    else:
        device = torch.device("cpu")

    amp_active = bool(use_amp and device.type == "cuda")

    model = build_model(arch, bundle.input_shape, bundle.num_classes, hidden_dim=hidden_dim).to(device)
    params = count_parameters(model)
    size_mb = model_size_mb(model)
    fwd_flops_sample = estimate_forward_flops_per_sample(model, bundle.input_shape)
    # Training step ≈ forward + backward (backward ≈ 2x forward FLOPs)
    train_flops_sample = 3.0 * fwd_flops_sample

    train_ds = TensorDataset(torch.from_numpy(bundle.X_train), torch.from_numpy(bundle.y_train))
    val_x = torch.from_numpy(bundle.X_val).to(device)
    val_y = torch.from_numpy(bundle.y_val).to(device)
    loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, drop_last=False)

    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=1e-4)
    criterion = nn.CrossEntropyLoss()
    scaler = torch.amp.GradScaler("cuda", enabled=amp_active) if device.type == "cuda" else None

    history: List[Dict[str, Any]] = []
    t_total_start = time.perf_counter()

    for epoch in range(1, epochs + 1):
        model.train()
        running_loss = 0.0
        correct = 0
        seen = 0
        grad_norm_sum = 0.0
        steps = 0

        if device.type == "cuda":
            torch.cuda.synchronize()
        t_ep0 = time.perf_counter()

        for bx, by in loader:
            bx = bx.to(device, non_blocking=True)
            by = by.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)

            if amp_active and scaler is not None:
                with torch.amp.autocast("cuda", dtype=torch.float16):
                    logits = model(bx)
                    loss = criterion(logits, by)
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                gn = torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
                scaler.step(optimizer)
                scaler.update()
            else:
                logits = model(bx)
                loss = criterion(logits, by)
                loss.backward()
                gn = torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
                optimizer.step()

            bs_cur = bx.size(0)
            running_loss += float(loss.item()) * bs_cur
            correct += int((logits.argmax(dim=1) == by).sum().item())
            seen += bs_cur
            grad_norm_sum += float(gn.item()) if math.isfinite(float(gn.item())) else 0.0
            steps += 1

        if device.type == "cuda":
            torch.cuda.synchronize()
        ep_ms = (time.perf_counter() - t_ep0) * 1000.0
        throughput = seen / max(ep_ms / 1000.0, 1e-9)
        est_gflops = (train_flops_sample * seen / 1e9) / max(ep_ms / 1000.0, 1e-9)

        model.eval()
        with torch.inference_mode():
            v_logits = model(val_x)
            v_loss = float(criterion(v_logits, val_y).item())
            v_acc = float((v_logits.argmax(dim=1) == val_y).float().mean().item()) * 100.0

        row = {
            "epoch": epoch,
            "train_loss": round(running_loss / max(seen, 1), 4),
            "train_acc": round((correct / max(seen, 1)) * 100.0, 2),
            "val_loss": round(v_loss, 4),
            "val_acc": round(v_acc, 2),
            "epoch_ms": round(ep_ms, 2),
            "step_ms": round(ep_ms / max(steps, 1), 3),
            "samples_per_sec": round(throughput, 1),
            "estimated_gflops": round(est_gflops, 2),
            "grad_norm": round(grad_norm_sum / max(steps, 1), 4),
        }
        history.append(row)
        if progress_cb is not None:
            progress_cb({"type": "epoch", "data": row, "total_epochs": epochs})

    total_ms = (time.perf_counter() - t_total_start) * 1000.0

    # Optional pure NumPy 2-layer MLP comparison (for tabular/flattened inputs)
    numpy_compare = None
    if include_numpy_baseline:
        X_tr_flat = bundle.X_train.reshape(len(bundle.X_train), -1)
        np_model = NumpyBaselineMLP(X_tr_flat.shape[1], min(hidden_dim, 256), bundle.num_classes)
        t_np0 = time.perf_counter()
        np_epochs = min(epochs, 5)
        np_hist = []
        for ep in range(1, np_epochs + 1):
            te0 = time.perf_counter()
            losses, accs = [], []
            for start in range(0, len(X_tr_flat), batch_size):
                l, a = np_model.train_step(
                    X_tr_flat[start : start + batch_size],
                    bundle.y_train[start : start + batch_size],
                    lr=max(learning_rate * 20.0, 0.02),
                )
                losses.append(l)
                accs.append(a)
            ms = (time.perf_counter() - te0) * 1000.0
            np_hist.append(
                {
                    "epoch": ep,
                    "loss": round(float(np.mean(losses)), 4),
                    "acc": round(float(np.mean(accs)) * 100.0, 2),
                    "epoch_ms": round(ms, 2),
                    "samples_per_sec": round(len(X_tr_flat) / max(ms / 1000.0, 1e-9), 1),
                }
            )
        numpy_compare = {
            "epochs_run": np_epochs,
            "total_ms": round((time.perf_counter() - t_np0) * 1000.0, 2),
            "avg_samples_per_sec": round(float(np.mean([r["samples_per_sec"] for r in np_hist])), 1),
            "final_acc": np_hist[-1]["acc"],
            "history": np_hist,
        }

    avg_sps = float(np.mean([h["samples_per_sec"] for h in history]))
    avg_gf = float(np.mean([h["estimated_gflops"] for h in history]))

    payload: Dict[str, Any] = {
        "config": {
            "dataset": dataset_name,
            "arch": arch,
            "epochs": epochs,
            "batch_size": batch_size,
            "learning_rate": learning_rate,
            "hidden_dim": hidden_dim,
            "n_samples": n_samples,
            "device": str(device),
            "amp_fp16": amp_active,
        },
        "model_stats": {
            "parameters": params,
            "size_mb": round(size_mb, 3),
            "forward_flops_per_sample": round(fwd_flops_sample, 0),
            "input_shape": list(bundle.input_shape),
            "num_classes": bundle.num_classes,
        },
        "total_training_ms": round(total_ms, 2),
        "avg_samples_per_sec": round(avg_sps, 1),
        "avg_estimated_gflops": round(avg_gf, 2),
        "final_val_acc": history[-1]["val_acc"],
        "final_val_loss": history[-1]["val_loss"],
        "history": history,
        "numpy_baseline": numpy_compare,
    }
    summary = {
        "arch": arch,
        "dataset": dataset_name,
        "device": str(device),
        "val_acc": history[-1]["val_acc"],
        "samples_per_sec": round(avg_sps, 1),
        "total_ms": round(total_ms, 1),
        "params": params,
    }
    if save:
        saved = get_store().save_run(
            category="training",
            name=f"{arch.upper()} on {dataset_name} ({str(device).upper()})",
            device=str(device),
            summary=summary,
            payload=payload,
        )
        payload["run_id"] = saved["id"]
        payload["created_at"] = saved["created_at"]
    return payload
