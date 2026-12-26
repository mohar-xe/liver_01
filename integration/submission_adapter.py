"""CrunchDAO submission adapter preserving the official train() and infer() contract.

This file does NOT implement MitoTracker. Instead, it trains/loads the BODIPY-only
branch cleanly and defines the merge point where your teammate's MitoTracker branch
plugs in before producing the final combined submission:

    prediction_writer.write(cell_id, image, embedding, features)
      - image:     [2, 256, 256] uint16 (BODIPY at index 0, MitoTracker at index 1)
      - embedding: [2, 384] float32 (BODIPY at index 0, MitoTracker at index 1)
      - features:  [23] float64 (9 BODIPY features, then 14 MitoTracker features)
"""

from __future__ import annotations

import json
from collections import deque
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
import torch
from tqdm.auto import tqdm

from crunch_broad_liver_1 import (
    FEATURE_NAMES,
    Cell,
    CellDataset,
    PredictionWriter,
    TrainingCell,
)
from crunch_broad_liver_1.embedding import DinoEmbedder
from crunch_broad_liver_1.feature_extraction import FeatureExtractorPool

from src.infer_bodipy import _use_batched_loader, predict_bodipy_images_batch
from src.train_bodipy import load_bodipy_model, resolve_device, train_bodipy

DEFAULT_CONFIG_PATH = Path(__file__).resolve().parent.parent / "configs" / "baseline_bodipy.json"


def _load_config(config_path: str | Path = DEFAULT_CONFIG_PATH) -> dict[str, Any]:
    return json.loads(Path(config_path).read_text(encoding="utf-8"))


# Placeholder hook signature for the teammate's MitoTracker branch:
#   mitotracker_trainer(dataset, model_directory_path) -> None
#   mitotracker_predictor(batch, model_directory_path, device) -> np.ndarray [B, 256, 256] uint16
MitoTrackerTrainer = Callable[[CellDataset[TrainingCell], str], None]
MitoTrackerBatchPredictor = Callable[[Any, str, str], np.ndarray]


def train(
    dataset: CellDataset[TrainingCell],
    model_directory_path: str,
    *,
    bodipy_config: dict[str, Any] | None = None,
    mitotracker_trainer: MitoTrackerTrainer | None = None,
) -> None:
    """Crunch-compatible train() entry point.

    In a standalone Crunch submission notebook, wrap this so Crunch only injects
    `(dataset, model_directory_path)` and the teammate's trainer is called inside.
    """
    cfg = _load_config() if bodipy_config is None else bodipy_config
    train_bodipy(dataset, model_directory_path, cfg)

    if mitotracker_trainer is not None:
        mitotracker_trainer(dataset, model_directory_path)


def infer(
    dataset: CellDataset[Cell],
    prediction_writer: PredictionWriter,
    model_directory_path: str,
    dino_directory_path: str,
    feature_models_directory_path: str,
    *,
    bodipy_config: dict[str, Any] | None = None,
    mitotracker_predictor: MitoTrackerBatchPredictor | None = None,
) -> None:
    """Crunch-compatible infer() entry point merging BODIPY + MitoTracker predictions."""
    if mitotracker_predictor is None:
        raise RuntimeError(
            "MitoTracker predictor is not connected. This branch only predicts BODIPY (channel 0). "
            "Pass your teammate's mitotracker_predictor before generating a combined submission."
        )

    cfg = _load_config() if bodipy_config is None else bodipy_config
    device = resolve_device()
    batch_size = int(cfg.get("infer_batch_size", 128))
    num_threads = int(cfg.get("num_threads", 16))
    feature_processes = cfg.get("feature_extract_processes", None)
    background_workers = int(cfg.get("background_workers", 4))
    if device.startswith("cuda"):
        torch.backends.cudnn.benchmark = True

    def measure_and_write(cell_ids, images, embeddings, cell_masks, nucleus_masks) -> None:
        features = np.asarray(feature_extractor.measure(images, cell_masks, nucleus_masks), dtype=np.float64)
        n = len(cell_ids)
        if images.shape != (n, 2, 256, 256) or images.dtype != np.uint16:
            raise ValueError(f"Expected images uint16 ({n}, 2, 256, 256), got {images.dtype} {images.shape}")
        if embeddings.shape != (n, 2, 384) or not np.isfinite(embeddings).all():
            raise ValueError(f"Invalid embeddings shape/values: {embeddings.shape}")
        if features.shape != (n, len(FEATURE_NAMES)) or np.isinf(features).any():
            raise ValueError(f"Invalid features shape/values: {features.shape}")
        for cid, img, emb, feat in zip(cell_ids, images, embeddings, features):
            prediction_writer.write(cid, img, emb, feat)

    with (
        _use_batched_loader(dataset, batch_size=batch_size, num_threads=num_threads, device=device) as loader,
        FeatureExtractorPool(feature_models_directory_path, processes=feature_processes) as feature_extractor,
        ThreadPoolExecutor(background_workers) as background,
    ):
        bodipy_model, input_scales, target_scales, _ = load_bodipy_model(model_directory_path, device)
        embedder = DinoEmbedder(dino_directory_path, device)
        measuring: deque = deque()

        for batch in tqdm(loader, desc="infer_combined"):
            bodipy_u16 = predict_bodipy_images_batch(
                bodipy_model, input_scales, target_scales, batch.inputs, batch.condition, device
            )
            mito_raw = np.asarray(mitotracker_predictor(batch, model_directory_path, device))
            if mito_raw.dtype != np.uint16:
                raise ValueError(
                    f"MitoTracker predictor must return uint16 counts, got {mito_raw.dtype}"
                )
            mito_u16 = mito_raw
            if mito_u16.shape != bodipy_u16.shape:
                raise ValueError(f"MitoTracker output shape {mito_u16.shape} != BODIPY {bodipy_u16.shape}")

            images = np.stack([bodipy_u16, mito_u16], axis=1)  # [B, 2, 256, 256] uint16
            cell_masks = batch.cell_mask.numpy().astype(bool)
            nucleus_masks = batch.nucleus_mask.numpy().astype(bool)

            # Embed both channels with the official DinoEmbedder.embed_targets()
            embeddings = np.asarray(embedder.embed_targets(images, cell_masks), dtype=np.float32)

            measuring.append(
                background.submit(measure_and_write, batch.cell_id, images, embeddings, cell_masks, nucleus_masks)
            )
            if len(measuring) > background_workers:
                measuring.popleft().result()

        for future in measuring:
            future.result()
