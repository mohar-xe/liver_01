# Broad Liver 1 (`broad-liver-1`) — Dual-Channel U-Net Baseline

Code repository for the CrunchDAO **Metabolic Liver Disease Machine Learning Competition — Part 1 (`broad-liver-1`)**, organized into independent single-channel branches behind a unified CrunchDAO submission entrypoint:

- **Channel 0 — BODIPY (lipid droplets):** `src/train_bodipy.py`, `src/infer_bodipy.py`, `src/eval_bodipy.py`, `configs/baseline_bodipy.json`
- **Channel 1 — MitoTracker (mitochondria):** `integration/mitotracker_branch.py`, `configs/baseline_mitotracker.json`
- **Combined CrunchDAO entrypoint:** `main.py` → `integration/submission_adapter.py`
- **Untouched reference baseline:** [`official_baseline.ipynb`](official_baseline.ipynb) (`70,808` bytes, downloaded reference copy — do not modify)

> **Current status (2026-12-26):** Exp 0 (dual single-channel U-Net baseline) is submitted as submission #1 and ran on CrunchDAO `gcp-gpu` (run 153699, exit 0, 1 h 48 m 36 s). Prediction 127831 is `successful`, but Crunch skipped scoring because no target is resolved yet; `crunch leaderboard` shows no target, so there is no score or rank yet. Run traces show the GPU reached 100% peak (train avg 76%, infer avg 40%), while CPU (7% train, 53% infer) and RAM (4.84 of 120 GiB) were lightly used. The *Box Utilization Patch* below and in [`HANDOFF.md`](HANDOFF.md) is applied locally and passes `scripts/verify_local.py`, but it has not yet run on Crunch. See [`WORKFLOW_SIMPLIFIED.md`](WORKFLOW_SIMPLIFIED.md) for the exact commands used.

## Repository Structure

| Path | Description |
|---|---|
| `main.py` | Root Crunch CLI entrypoint exposing `train(dataset, model_directory_path)` and `infer(dataset, prediction_writer, model_directory_path, dino_directory_path, feature_models_directory_path)`. |
| `integration/submission_adapter.py` | Combines BODIPY + MitoTracker into `[B, 2, 256, 256]` `uint16`, embeds via `DinoEmbedder.embed_targets()`, runs `FeatureExtractorPool`, validates shapes/dtypes, and writes once per cell. |
| `integration/mitotracker_branch.py` | MitoTracker (`target[1]`) U-Net trainer, checkpoint caching across batches, and batch inference (`mitotracker_unet.pt`, `mitotracker_train_summary.json`). |
| `configs/baseline_bodipy.json` | Exp 0 BODIPY hyperparameters (exact official baseline replica, `out_channels=1`). |
| `configs/baseline_mitotracker.json` | Exp 0 MitoTracker hyperparameters (exact official baseline replica, `out_channels=1`, `target_index=1`). |
| `src/models.py` | Baseline `UNet` (`in_channels=4`, `width=32`, `depth=4`, `7,766,273` params), `build_channel_model()`, `build_bodipy_model()`. |
| `src/data.py` | `channel_scales()`, `model_inputs()`, `apply_batch_rot90()`, `make_threaded_dataset()`, `make_top_band_split()`, `TopBandMaskedDataset`, `InferSubsetDataset`. |
| `src/losses.py` | `visible_mse_loss()` and `build_loss()`. |
| `src/train_bodipy.py` | BODIPY training loop (`bodipy_unet.pt`, `train_summary.json`), checkpoint loader (`weights_only=True`), `resolve_device()`, `set_seed()`. |
| `src/infer_bodipy.py` | BODIPY-only inference, `predict_bodipy_images_batch()`, `_use_batched_loader()`, `BodipyFeaturePool`, `BodipyPredictionStore`. |
| `src/eval_bodipy.py` | BODIPY-only evaluation wrapper around `crunch_broad_liver_1.scoring` + CSV logger (dev only; not imported by `main.py`). |
| `requirements.txt` | Minimal cloud dependencies for `crunch push --no-pip-freeze`. |
| `Method description.md` | Required 3-section CrunchDAO method description (both branches). |
| `scripts/verify_local.py` | Automated local CPU checks + mocked end-to-end `main.train()` → `main.infer()` test. |
| `scripts/crunch_workflow.ps1` | PowerShell helper for `check`, `setup-apikey`, `dry-push`, `push` (requires `-ConfirmSubmit`). |
| `scripts/stage_crunch.ps1` | Stages only CrunchDAO submission files into ignored `.crunch_staging/` (keeps GitHub packaging separate from Crunch packaging). |
| `notebooks/kaggle_bodipy_runner.ipynb` | Optional Kaggle T4 fallback runner for BODIPY Exp 0. |
| `kaggle_deploy/` | Optional Kaggle dataset/kernel metadata templates. |
| `experiments/results.csv` | Experiment log (header-only; 0 runs recorded). |
| `official_baseline.ipynb` | Untouched downloaded reference notebook. |
| `WORKFLOW_SIMPLIFIED.md` | Short Crunch CLI workflow guide. |
| `HANDOFF.md` | Full technical audit, risks, status breakdown, and teammate handoff. |

## Local Verification (no dataset, no GPU)

```powershell
python scripts/verify_local.py
```

Note: `crunch-broad-liver-1[feature-extraction]>=0.2.0` (along with Linux-only wheels `vigra==1.12.3` and `fastfilters==0.3.post5`) and `crunch-cli` are **not** required for `scripts/verify_local.py`, which mocks `crunch_broad_liver_1` locally. Real training, feature extraction, and Crunch CLI commands require a Linux/GPU or CrunchDAO environment (Windows requires `conda` for `vigra`/`fastfilters`).

## Packaging Separation: GitHub vs CrunchDAO

- **`.gitignore`** is configured for **GitHub collaboration** — it keeps all source code, configs, scripts, notebooks, experiments, and docs tracked while excluding datasets (`data/`), checkpoints (`*.pt`, `resources/`), generated outputs (`prediction/`, `bodipy_work/`, `dist/`, `.crunch_staging/`), caches, virtualenvs, and credentials.
- **CrunchDAO submission staging** is kept separate via `scripts/stage_crunch.ps1`, which copies only the files needed by Crunch (`main.py`, `requirements.txt`, `Method description.md`, `src/`, `integration/`, `configs/`, and optional `resources/`) into `.crunch_staging/` (ignored by Git).
- The existing `scripts/crunch_workflow.ps1` helper continues to work as before.

## Exp 0 Run Record (2026-12-26)

- **Submission:** #1, `Exp 0: dual single-channel U-Net baseline (BODIPY + MitoTracker)`, pushed from `.crunch_staging` with `crunch push --no-pip-freeze --main-file main.py`.
- **Run:** 153699, runtime `gcp-gpu` (NVIDIA T4, 32 CPU cores, 128 GB RAM), `--force-first-train true`.
- **Timing:** created 15:29:04 UTC, started 15:33:08 UTC, ended 17:21:45 UTC, duration 1:48:36, exit code 0.
- **Training:** BODIPY 50,000 of 578,262 cells, 1,562 batches/epoch, 2 epochs, loss 0.009949 → 0.002934, 1,453.6 s. MitoTracker same settings, loss 0.009434 → 0.004343, 1,273.4 s.
- **Inference:** 1,151 batches, 3.06 s/it, 58 min 36 s. Wrote `prediction_features.parquet` (13.3 MB), `prediction_embedding.parquet` (339 MB), `prediction_images.tar` (2.71 GB).
- **Model files:** `bodipy_unet.pt` and `mitotracker_unet.pt` (31.1 MB each) plus two train summaries.
- **Quota used:** 1 h 48 m 36 s of 15 h (13 h 11 m 24 s remaining after the run).
- **Score:** prediction 127831 is `successful`, but scoring was skipped because no target is resolved yet; `crunch leaderboard` reports `no target` (no ranked position yet).
- **Run traces:** train GPU avg 76% (peak 100%), infer GPU avg 40% (peak 100%); CPU avg 7% (train) and 53% (infer); RAM peak 4.84 GiB of 120 GiB; VRAM peak 5.54 GiB.
- **Baseline saved:** this record and the `exp0_dual_unet_baseline` row in `experiments/results.csv` are the comparison baseline for later runs.

## Box Utilization Patch (Applied Locally, Not Yet Run on Crunch)

The run log shows the box was underused:

| Phase | Log evidence | Throughput |
|---|---|---|
| BODIPY training | 1,562 batches/epoch, ~12 min/epoch, `2.0 it/s` | ~65 cells/s |
| MitoTracker training | 1,562 batches/epoch, ~10 min/epoch | ~80 cells/s |
| Inference | 1,151 batches, `3.06 s/it`, 58 min 36 s | ~21 cells/s |

Root causes found in code, configs, and run traces:

1. `num_threads: 4` in both configs. The GPU box has 32 CPU cores; only 4 threads decode TIFF crops.
2. `DataLoader` runs with `num_workers=0`; collation is single-process in the main loop.
3. `batch_size: 32` and `infer_batch_size: 64` are too small for a T4 with 16 GB and a 7.77M-parameter U-Net.
4. Inference is one serial loop (U-Net predict → DINO embedding → feature pool → gzip/tar write). GPU average drops to 40% here; CPU average is 53%.
5. Training used only 50,000 cells and 2 epochs. Traces show train GPU avg 76% but CPU avg only 7% and RAM 4.84 of 120 GiB.

Correction to the first log-only reading: run traces show the GPU was not mostly idle. Train GPU average was 76% (peak 100%) and infer GPU average was 40% (peak 100%). The box was still lightly used in CPU, RAM, and VRAM.

Applied changes (2026-12-26):

1. `num_threads` raised from 4 to 16 in both configs (data loading threads).
2. Training `batch_size` raised from 32 to 64 (safe for T4 16 GB VRAM) and `infer_batch_size` from 64 to 128.
3. `pin_memory=True` and non-blocking GPU copies added in both training loops, the inference loader, and both batch predictors. `torch.backends.cudnn.benchmark=True` is set on CUDA.
4. `feature_extract_processes: 24` and `background_workers: 4` added to configs and used in `integration/submission_adapter.py` (feature pool processes and background write queue depth).
5. Training cell count and epochs are unchanged (50,000 cells × 2 epochs per branch), so this run is a direct speed comparison against Exp 0.

Local check: `scripts/verify_local.py` passes. The cloud run is not started yet, so the speed gain is not measured yet.

## Next Steps

See [`HANDOFF.md`](HANDOFF.md) for the complete prioritized checklist, exact CrunchDAO verification steps, and known risks.
