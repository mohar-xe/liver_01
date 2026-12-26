"""Standalone BODIPY-only baseline training loop.

Mirrors train() in official_baseline.ipynb:
- AdamW + OneCycleLR
- Optional CUDA float16 autocast + GradScaler
- ThreadedCellDataset + optional sorted random subset (max_train_cells)
- Batch-level rot90 augmentation
- Visible-pixel MSE on target[:, 0:1] (BODIPY only)
- Checkpoint saved to <model_directory_path>/bodipy_unet.pt
"""

from __future__ import annotations

import json
import os
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
from tqdm.auto import tqdm

from crunch_broad_liver_1 import CellDataset, ThreadedCellDataset, TrainingCell

from src.data import BODIPY_INDEX, apply_batch_rot90, channel_scales, make_threaded_dataset, model_inputs
from src.losses import build_loss
from src.models import UNet, build_bodipy_model


DEFAULT_CHECKPOINT_NAME = "bodipy_unet.pt"


def resolve_device(device: str | None = None) -> str:
    if device is not None:
        return device
    return "cuda" if torch.cuda.is_available() else "cpu"


def set_seed(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _sanitized_config(config: dict[str, Any]) -> dict[str, Any]:
    """Convert config to JSON/weights_only-safe Python primitives."""
    return json.loads(json.dumps(config))


def train_bodipy(
    dataset: CellDataset[TrainingCell],
    model_directory_path: str | os.PathLike[str],
    config: dict[str, Any],
    device: str | None = None,
    checkpoint_name: str = DEFAULT_CHECKPOINT_NAME,
) -> dict[str, Any]:
    """Train the BODIPY-only model and save checkpoint + train_summary.json."""
    dev = resolve_device(device)
    seed = int(config["seed"])
    epochs = int(config["epochs"])
    batch_size = int(config["batch_size"])
    lr = float(config["learning_rate"])
    weight_decay = float(config.get("weight_decay", 1e-4))
    max_train_cells = config.get("max_train_cells", None)
    sample_size = int(config.get("scale_sample_size", 500))
    num_threads = int(config.get("num_threads", 4))
    rotation_aug = str(config.get("rotation_aug", "batch_rot90"))
    loss_name = str(config.get("loss", "visible_mse"))
    use_amp = bool(config.get("mixed_precision", True)) and dev.startswith("cuda")

    out_dir = Path(model_directory_path)
    out_dir.mkdir(parents=True, exist_ok=True)

    set_seed(seed)
    generator = torch.Generator().manual_seed(seed)
    if dev.startswith("cuda"):
        torch.backends.cudnn.benchmark = True

    t0 = time.perf_counter()
    input_scales = channel_scales(dataset, "inputs", seed, sample_size=sample_size)
    target_scales = channel_scales(
        dataset,
        "target",
        seed,
        sample_size=sample_size,
        target_indices=(BODIPY_INDEX,),
    )

    model = build_bodipy_model(config).to(dev)
    criterion = build_loss(loss_name)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    wrapped: Any = make_threaded_dataset(dataset, num_threads=num_threads)
    train_cell_count = len(dataset)
    if max_train_cells is not None and len(dataset) > int(max_train_cells):
        rng = np.random.default_rng(seed)
        positions = rng.choice(len(dataset), int(max_train_cells), replace=False)
        wrapped = torch.utils.data.Subset(wrapped, np.sort(positions).tolist())
        train_cell_count = int(max_train_cells)
        print(f"[train_bodipy] training on {train_cell_count} of {len(dataset)} cells")
    else:
        print(f"[train_bodipy] training on all {train_cell_count} cells")

    loader = torch.utils.data.DataLoader(
        wrapped,
        batch_size=batch_size,
        shuffle=True,
        drop_last=True,
        generator=generator,
        pin_memory=dev.startswith("cuda"),
    )
    if len(loader) == 0:
        raise ValueError(
            f"DataLoader produced 0 batches (train_cell_count={train_cell_count}, batch_size={batch_size})."
        )

    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        optimizer,
        lr,
        total_steps=epochs * len(loader),
    )

    target_scales_t = torch.as_tensor(target_scales, device=dev, dtype=torch.float32).view(1, -1, 1, 1)
    epoch_losses: list[float] = []

    try:
        for epoch in range(epochs):
            model.train()
            batch_losses: list[float] = []

            for batch in tqdm(loader, desc=f"epoch {epoch + 1}/{epochs}", leave=False):
                x = model_inputs(
                    batch.inputs.to(dev, non_blocking=True),
                    batch.condition.to(dev, non_blocking=True),
                    input_scales,
                )
                y = (
                    batch.target[:, BODIPY_INDEX : BODIPY_INDEX + 1].to(dev, non_blocking=True)
                    / target_scales_t
                )
                visible = batch.visible.to(dev, non_blocking=True)

                x, y, visible = apply_batch_rot90(x, y, visible, generator, mode=rotation_aug)

                with torch.autocast(
                    device_type="cuda" if dev.startswith("cuda") else "cpu",
                    dtype=torch.float16,
                    enabled=use_amp,
                ):
                    prediction = model(x)

                loss = criterion(prediction, y, visible)

                optimizer.zero_grad()
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
                scheduler.step()

                batch_losses.append(float(loss.item()))

            mean_loss = float(np.mean(batch_losses))
            epoch_losses.append(mean_loss)
            print(f"[train_bodipy] epoch {epoch + 1}/{epochs}: loss {mean_loss:.6f}")
    finally:
        # Cleanly close ThreadedCellDataset pool if it was wrapped in Subset or directly
        base_threaded = wrapped.dataset if isinstance(wrapped, torch.utils.data.Subset) else wrapped
        if hasattr(base_threaded, "close"):
            base_threaded.close()

    elapsed_seconds = float(time.perf_counter() - t0)
    checkpoint_path = out_dir / checkpoint_name
    safe_cfg = _sanitized_config(config)

    checkpoint = {
        "state_dict": model.state_dict(),
        "in_channels": int(config.get("in_channels", 4)),
        "out_channels": int(config.get("out_channels", 1)),
        "width": int(config.get("width", 32)),
        "depth": int(config.get("depth", 4)),
        "input_scales": input_scales.tolist(),
        "target_scales": target_scales.tolist(),
        "config": safe_cfg,
        "epoch_losses": epoch_losses,
        "train_cell_count": train_cell_count,
        "elapsed_seconds": elapsed_seconds,
    }
    torch.save(checkpoint, checkpoint_path)

    summary = {
        "experiment_name": safe_cfg.get("experiment_name"),
        "checkpoint_path": str(checkpoint_path),
        "device": dev,
        "mixed_precision": use_amp,
        "train_cell_count": train_cell_count,
        "batches_per_epoch": len(loader),
        "epoch_losses": epoch_losses,
        "final_loss": epoch_losses[-1],
        "input_scales": input_scales.tolist(),
        "target_scales": target_scales.tolist(),
        "elapsed_seconds": elapsed_seconds,
        "n_params": int(sum(p.numel() for p in model.parameters())),
    }
    (out_dir / "train_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"[train_bodipy] saved {checkpoint_path} ({elapsed_seconds:.1f}s)")
    return summary


def load_bodipy_model(
    model_directory_path: str | os.PathLike[str],
    device: str | None = None,
    checkpoint_name: str = DEFAULT_CHECKPOINT_NAME,
) -> tuple[UNet, np.ndarray, np.ndarray, dict[str, Any]]:
    """Load a saved BODIPY checkpoint in eval mode."""
    dev = resolve_device(device)
    checkpoint_path = Path(model_directory_path) / checkpoint_name
    checkpoint = torch.load(checkpoint_path, map_location=dev, weights_only=True)

    model = UNet(
        in_channels=int(checkpoint.get("in_channels", 4)),
        out_channels=int(checkpoint.get("out_channels", 1)),
        width=int(checkpoint["width"]),
        depth=int(checkpoint.get("depth", 4)),
    ).to(dev).eval()
    model.load_state_dict(checkpoint["state_dict"])

    input_scales = np.asarray(checkpoint["input_scales"], dtype=np.float32)
    target_scales = np.asarray(checkpoint["target_scales"], dtype=np.float32)
    return model, input_scales, target_scales, checkpoint
