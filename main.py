"""CrunchDAO CLI entrypoint for Broad Liver 1 (`broad-liver-1`).

Usage (from project root):
    crunch push --no-pip-freeze --dry --main-file main.py
    crunch push --no-pip-freeze --main-file main.py -m "describe change"

Contract required by CrunchDAO's runner (from official_baseline.ipynb):
    train(dataset, model_directory_path) -> None
    infer(dataset, prediction_writer, model_directory_path,
          dino_directory_path, feature_models_directory_path) -> None

Both target channels are wired in:
    - Channel 0 (BODIPY):      src/train_bodipy.py & src/infer_bodipy.py
                               -> bodipy_unet.pt, train_summary.json
    - Channel 1 (MitoTracker): integration/mitotracker_branch.py
                               -> mitotracker_unet.pt, mitotracker_train_summary.json
"""

from __future__ import annotations

from crunch_broad_liver_1 import Cell, CellDataset, PredictionWriter, TrainingCell

from integration.mitotracker_branch import (
    clear_mitotracker_cache,
    predict_mitotracker_batch,
    train_mitotracker,
)
from integration.submission_adapter import (
    infer as _adapter_infer,
    train as _adapter_train,
)


def train(
    dataset: CellDataset[TrainingCell],
    model_directory_path: str,
) -> None:
    """Crunch-compatible train() entrypoint for BODIPY + MitoTracker."""
    try:
        _adapter_train(
            dataset=dataset,
            model_directory_path=model_directory_path,
            mitotracker_trainer=train_mitotracker,
        )
    finally:
        clear_mitotracker_cache()


def infer(
    dataset: CellDataset[Cell],
    prediction_writer: PredictionWriter,
    model_directory_path: str,
    dino_directory_path: str,
    feature_models_directory_path: str,
) -> None:
    """Crunch-compatible infer() entrypoint for BODIPY + MitoTracker."""
    try:
        _adapter_infer(
            dataset=dataset,
            prediction_writer=prediction_writer,
            model_directory_path=model_directory_path,
            dino_directory_path=dino_directory_path,
            feature_models_directory_path=feature_models_directory_path,
            mitotracker_predictor=predict_mitotracker_batch,
        )
    finally:
        clear_mitotracker_cache()
