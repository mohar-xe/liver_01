"""BODIPY-only evaluation using the exact competition scoring implementation.

Reuses crunch_broad_liver_1.scoring directly (LocalScorer, pixel_scores_per_cell,
cosine_per_cell, Standardizer) without re-implementing or approximating any formula.
"""

from __future__ import annotations

import csv
import json
from collections.abc import Callable, Sequence
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from crunch_broad_liver_1 import (
    CONDITION_NAMES,
    FEATURE_NAMES,
    FEATURE_NAMES_PER_CHANNEL,
    ZERO_IF_MISSING,
    CellDataset,
    TrainingCell,
)
from crunch_broad_liver_1.embedding import DinoEmbedder
from crunch_broad_liver_1.scoring import (
    LocalScorer,
    cosine_per_cell,
    pixel_scores_per_cell,
)

from src.data import BODIPY_INDEX, BODIPY_NAME
from src.infer_bodipy import BODIPY_EMBED_COLUMNS, BodipyPredictionStore

BODIPY_FEATURES: tuple[str, ...] = FEATURE_NAMES_PER_CHANNEL["BODIPY"]
_BODIPY_FEATURE_INDICES = np.array([FEATURE_NAMES.index(f) for f in BODIPY_FEATURES], dtype=np.int64)
_CHUNK_SIZE = 128

RESULTS_COLUMNS = (
    "timestamp_utc",
    "experiment_name",
    "model_type",
    "n_eval_cells",
    "local_test_percent",
    "seed",
    "epochs",
    "max_train_cells",
    "train_cell_count",
    "final_train_loss",
    "mae_score",
    "rmse_score",
    "cosine_score",
    "PIXEL",
    "dino_centred",
    "feature_cosine",
    "EMBEDDING",
    "unmix_ld_area_frac_bias",
    "thr_bright_area_frac_bias",
    "config_json",
    "notes",
)


def _compute_lipid_bias_table(
    pred_features_9: np.ndarray,
    real_features_9: np.ndarray,
    conditions: np.ndarray,
) -> pd.DataFrame:
    """Compare predicted vs real BODIPY features (overall + per condition) for bias diagnosis."""
    rows: list[dict[str, Any]] = []
    scopes: list[tuple[str, np.ndarray]] = [("ALL", np.ones(len(conditions), dtype=bool))]
    for cid, cname in enumerate(CONDITION_NAMES):
        mask = conditions == cid
        if mask.any():
            scopes.append((f"{cid}: {cname}", mask))

    for scope_name, mask in scopes:
        for j, fname in enumerate(BODIPY_FEATURES):
            p = pred_features_9[mask, j].astype(np.float64)
            r = real_features_9[mask, j].astype(np.float64)
            valid = np.isfinite(p) & np.isfinite(r)
            p_mean = float(np.nanmean(p)) if np.isfinite(p).any() else float("nan")
            r_mean = float(np.nanmean(r)) if np.isfinite(r).any() else float("nan")
            p_med = float(np.nanmedian(p)) if np.isfinite(p).any() else float("nan")
            r_med = float(np.nanmedian(r)) if np.isfinite(r).any() else float("nan")
            rows.append(
                {
                    "scope": scope_name,
                    "feature": fname,
                    "zero_if_missing": fname in ZERO_IF_MISSING,
                    "n_cells": int(mask.sum()),
                    "n_both_finite": int(valid.sum()),
                    "pred_nan_rate": float(np.isnan(p).mean()),
                    "real_nan_rate": float(np.isnan(r).mean()),
                    "pred_mean": p_mean,
                    "real_mean": r_mean,
                    "mean_bias": p_mean - r_mean if np.isfinite(p_mean) and np.isfinite(r_mean) else float("nan"),
                    "pred_median": p_med,
                    "real_median": r_med,
                }
            )
    return pd.DataFrame(rows)


def _score_bodipy_with_scorer(
    scorer: LocalScorer,
    read_bodipy_images: Callable[[slice], np.ndarray],
    pred_embeddings: np.ndarray,
    pred_features_9: np.ndarray,
) -> dict[str, Any]:
    """Compute exact BODIPY-only scores using LocalScorer's fitted references."""
    n = len(scorer.cell_ids)
    if pred_embeddings.shape != (n, 384):
        raise ValueError(f"Expected embeddings ({n}, 384), got {pred_embeddings.shape}")
    if pred_features_9.shape != (n, len(BODIPY_FEATURES)):
        raise ValueError(f"Expected features ({n}, {len(BODIPY_FEATURES)}), got {pred_features_9.shape}")

    mae_chunks: list[np.ndarray] = []
    rmse_chunks: list[np.ndarray] = []
    cos_chunks: list[np.ndarray] = []

    ref = scorer._pixel_references[BODIPY_NAME]
    for start in range(0, n, _CHUNK_SIZE):
        sl = slice(start, start + _CHUNK_SIZE)
        real_pair, masks = scorer._read_real(scorer.cell_ids[sl])
        pred_ch = read_bodipy_images(sl)
        ps = pixel_scores_per_cell(pred_ch, real_pair[:, BODIPY_INDEX], masks, ref)
        mae_chunks.append(ps.mae_score)
        rmse_chunks.append(ps.rmse_score)
        cos_chunks.append(ps.cosine_score)

    mae_arr = np.concatenate(mae_chunks)
    rmse_arr = np.concatenate(rmse_chunks)
    cos_arr = np.concatenate(cos_chunks)

    dino_arr = cosine_per_cell(
        pred_embeddings.astype(np.float32),
        scorer._dataset.embeddings[BODIPY_NAME][scorer._positions],
        scorer._mean_embeddings[BODIPY_NAME],
    )

    standardize = scorer._standardizers[BODIPY_NAME]
    real_features_9 = scorer._features[:, _BODIPY_FEATURE_INDICES]
    real_z = standardize(real_features_9)
    pred_z = standardize(pred_features_9)
    feat_arr = cosine_per_cell(pred_z, real_z)
    feat_arr[~real_z.any(axis=1)] = np.nan  # exact LocalScorer rule

    def _summarize(mask: np.ndarray) -> dict[str, float]:
        m_mae = float(np.nanmean(mae_arr[mask]))
        m_rmse = float(np.nanmean(rmse_arr[mask]))
        m_cos = float(np.nanmean(cos_arr[mask]))
        m_dino = float(np.nanmean(dino_arr[mask]))
        m_feat = float(np.nanmean(feat_arr[mask]))
        return {
            "mae_score": m_mae,
            "rmse_score": m_rmse,
            "cosine_score": m_cos,
            "PIXEL": float(np.mean([m_mae, m_rmse, m_cos])),
            "dino_centred": m_dino,
            "feature_cosine": m_feat,
            "EMBEDDING": float(np.mean([m_dino, m_feat])),
        }

    overall = _summarize(np.ones(n, dtype=bool))
    conditions = scorer._dataset.metadata["condition"].to_numpy(np.int64)[scorer._positions]

    per_cond_rows: list[dict[str, Any]] = []
    for cid, cname in enumerate(CONDITION_NAMES):
        mask = conditions == cid
        if not mask.any():
            continue
        row: dict[str, Any] = {"condition": cid, "condition_name": cname, "n_cells": int(mask.sum())}
        row.update(_summarize(mask))
        per_cond_rows.append(row)

    lipid_bias = _compute_lipid_bias_table(pred_features_9, real_features_9, conditions)
    overall_bias = lipid_bias[lipid_bias["scope"] == "ALL"].set_index("feature")
    return {
        "n_cells": n,
        "overall": pd.Series(overall),
        "per_condition": pd.DataFrame(per_cond_rows),
        "lipid_bias": lipid_bias,
        "lipid_bias_summary": {
            "unmix_ld_area_frac_bias": float(overall_bias.loc["Unmix_LD_AreaFractionCyto", "mean_bias"]),
            "thr_bright_area_frac_bias": float(overall_bias.loc["Thr_BODIPY_BrightAreaFrac_Cyto", "mean_bias"]),
        },
        "per_cell": {
            "cell_id": list(scorer.cell_ids),
            "condition": conditions,
            "mae_score": mae_arr,
            "rmse_score": rmse_arr,
            "cosine_score": cos_arr,
            "dino_centred": dino_arr,
            "feature_cosine": feat_arr,
        },
    }


def evaluate_bodipy_store(
    train_dataset: CellDataset[TrainingCell],
    store: BodipyPredictionStore,
    cell_ids: Sequence[str] | None = None,
    reference_cell_count: int = 2000,
    seed: int = 42,
) -> dict[str, Any]:
    """Score saved BODIPY predictions from a BodipyPredictionStore."""
    eval_ids = list(store.cell_ids if cell_ids is None else cell_ids)
    scorer = LocalScorer(train_dataset, eval_ids, reference_cell_count=reference_cell_count, seed=seed)
    aligned_ids = scorer.cell_ids  # LocalScorer orders by train_dataset order

    embeddings = store.embeddings.loc[aligned_ids, list(BODIPY_EMBED_COLUMNS)].to_numpy(np.float32)
    features_9 = store.features.loc[aligned_ids, list(BODIPY_FEATURES)].to_numpy(np.float64)

    return _score_bodipy_with_scorer(
        scorer,
        read_bodipy_images=lambda sl: store.read_images(aligned_ids[sl]),
        pred_embeddings=embeddings,
        pred_features_9=features_9,
    )


def evaluate_condition_means_bodipy(
    train_dataset: CellDataset[TrainingCell],
    cell_ids: Sequence[str],
    embedder: DinoEmbedder,
    reference_cell_count: int = 2000,
    seed: int = 42,
) -> dict[str, Any]:
    """Evaluate the official condition-means baseline on BODIPY using LocalScorer logic."""
    scorer = LocalScorer(train_dataset, cell_ids, reference_cell_count=reference_cell_count, seed=seed)
    condition_images = scorer._compute_condition_images()  # [6, 2, 256, 256] uint16
    conditions = scorer._dataset.metadata["condition"].to_numpy(np.int64)
    scored_conditions = conditions[scorer._positions]

    emb_chunks: list[np.ndarray] = []
    for start in range(0, len(scorer.cell_ids), _CHUNK_SIZE):
        sl = slice(start, start + _CHUNK_SIZE)
        masks = np.stack([scorer._dataset.cell_mask(cid) for cid in scorer.cell_ids[sl]])
        emb_chunks.append(embedder.embed(condition_images[scored_conditions[sl], BODIPY_INDEX], masks, BODIPY_NAME))
    embeddings = np.concatenate(emb_chunks, axis=0)

    others = scorer._dataset.features.iloc[scorer._other_positions][list(BODIPY_FEATURES)]
    medians = others.groupby(pd.Series(conditions[scorer._other_positions], index=others.index)).median()
    features_9 = medians.reindex(scored_conditions).to_numpy(np.float64)

    return _score_bodipy_with_scorer(
        scorer,
        read_bodipy_images=lambda sl: condition_images[scored_conditions[sl], BODIPY_INDEX],
        pred_embeddings=embeddings,
        pred_features_9=features_9,
    )


def log_experiment_result(
    results_csv_path: str | Path,
    *,
    experiment_name: str,
    model_type: str,
    eval_result: dict[str, Any],
    config: dict[str, Any],
    train_summary: dict[str, Any] | None = None,
    notes: str = "",
) -> None:
    """Append one experiment result row to experiments/results.csv."""
    path = Path(results_csv_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    overall = eval_result["overall"]
    bias = eval_result["lipid_bias_summary"]

    row = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "experiment_name": experiment_name,
        "model_type": model_type,
        "n_eval_cells": int(eval_result["n_cells"]),
        "local_test_percent": config.get("local_test_percent"),
        "seed": config.get("seed"),
        "epochs": config.get("epochs") if train_summary is not None else "",
        "max_train_cells": config.get("max_train_cells") if train_summary is not None else "",
        "train_cell_count": train_summary.get("train_cell_count") if train_summary is not None else "",
        "final_train_loss": f"{train_summary['final_loss']:.6f}" if train_summary is not None else "",
        "mae_score": f"{float(overall['mae_score']):.6f}",
        "rmse_score": f"{float(overall['rmse_score']):.6f}",
        "cosine_score": f"{float(overall['cosine_score']):.6f}",
        "PIXEL": f"{float(overall['PIXEL']):.6f}",
        "dino_centred": f"{float(overall['dino_centred']):.6f}",
        "feature_cosine": f"{float(overall['feature_cosine']):.6f}",
        "EMBEDDING": f"{float(overall['EMBEDDING']):.6f}",
        "unmix_ld_area_frac_bias": f"{float(bias['unmix_ld_area_frac_bias']):.6f}",
        "thr_bright_area_frac_bias": f"{float(bias['thr_bright_area_frac_bias']):.6f}",
        "config_json": json.dumps(config, sort_keys=True),
        "notes": notes,
    }

    write_header = not path.exists() or path.stat().st_size == 0
    with path.open("a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(RESULTS_COLUMNS))
        if write_header:
            writer.writeheader()
        writer.writerow(row)
