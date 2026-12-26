# Simplified Kaggle-Free Workflow (Crunch CLI)

Kaggle is **not required** for submitting to `broad-liver-1`. Both target channels are now implemented locally:
- **Channel 0 (`BODIPY`)**: `src/train_bodipy.py`, `src/infer_bodipy.py`, `configs/baseline_bodipy.json` → `bodipy_unet.pt`, `train_summary.json`
- **Channel 1 (`MitoTracker`)**: `integration/mitotracker_branch.py`, `configs/baseline_mitotracker.json` → `mitotracker_unet.pt`, `mitotracker_train_summary.json`

`official_baseline.ipynb` is untouched. Existing `notebooks/kaggle_bodipy_runner.ipynb` and `kaggle_deploy/` are preserved as optional fallbacks and tracked in GitHub. To keep **CrunchDAO submission packaging separate from GitHub**, use `scripts/stage_crunch.ps1` to copy only Crunch-required files into `.crunch_staging/` (gitignored).

## Local verification (no dataset, no GPU)

```powershell
powershell -ExecutionPolicy Bypass -File scripts/crunch_workflow.ps1 -Action check
```

## One-time Crunch CLI setup

1. Install Crunch CLI:
   ```powershell
   pip install crunch-cli --upgrade
   ```
2. On Crunch Hub (`outside-quail`), create a persistent **API Key** (avoid 3-minute single-use setup tokens) and run the Hub's exact `crunch setup` command (or use `-Action setup-apikey`). Never paste tokens or keys into chat or files.
3. Stage submission files and verify packaging without uploading:
   ```powershell
   powershell -ExecutionPolicy Bypass -File scripts/stage_crunch.ps1
   cd .crunch_staging
   crunch push --no-pip-freeze --dry --main-file main.py -m "Dry run dual-branch baseline"
   ```
   *(If `crunch` expects `.crunch/` in the working directory, run `crunch setup` inside `.crunch_staging/`, or run `scripts/crunch_workflow.ps1 -Action dry-push` from repo root.)*
4. When ready to submit (ask/confirm first):
   ```powershell
   powershell -ExecutionPolicy Bypass -File scripts/crunch_workflow.ps1 -Action push -ConfirmSubmit -Message "Dual-branch BODIPY + MitoTracker U-Net baseline"
   ```
5. On Crunch Hub, create a Run with **Force first train? = Yes** so CrunchDAO trains both models on the full `default` dataset on their GPU and runs inference on all validation cells.

## Exp 0 Run Record (2026-12-26, Cloud Shell)

Commands used:

```bash
set -a; . ./.env; set +a          # loads CRUNCH_API_KEY
cd .crunch_staging
crunch push --no-pip-freeze --main-file main.py -m "Exp 0: dual single-channel U-Net baseline (BODIPY + MitoTracker)"
crunch run create --submission @last --force-first-train true --runtime gcp-gpu
crunch run logs 153699 --follow
crunch run show 153699
crunch quota
crunch leaderboard --around 10
```

Result:

- Submission #1 uploaded; run 153699 created on `gcp-gpu` (T4, 32 cores, 128 GB).
- Run started 15:33:08 UTC, ended 17:21:45 UTC (1 h 48 m 36 s), exit code 0.
- Training: BODIPY loss 0.009949 → 0.002934 (1,453.6 s); MitoTracker loss 0.009434 → 0.004343 (1,273.4 s), 50,000 cells × 2 epochs each.
- Inference: 1,151 batches, 3.06 s/it, 58 min 36 s.
- Prediction 127831 is `successful`; scoring was skipped because no target is resolved yet; `crunch leaderboard` shows `no target` (not ranked yet).
- Run traces: train GPU avg 76% (peak 100%), infer GPU avg 40% (peak 100%); CPU avg 7% train / 53% infer; RAM peak 4.84 GiB of 120 GiB; VRAM peak 5.54 GiB.
- Baseline saved in `experiments/results.csv` (`exp0_dual_unet_baseline`).
- Quota used 1 h 48 m 36 s, 13 h 11 m 24 s remaining.

### Box Utilization Patch (applied locally, 2026-12-26)

Log analysis shows training ran at ~2 it/s (batch 32) and inference at 3 s per batch (64 cells). Traces show the GPU reached peak 100% (train avg 76%, infer avg 40%), while CPU and RAM stayed low. Main causes: `num_threads: 4` of 32 cores, `DataLoader(num_workers=0)`, small batches, and serial CPU work (feature extraction, DINO embedding, gzip/tar write) during inference.

Applied: `num_threads` 4 → 16, training `batch_size` 32 → 64, `infer_batch_size` 64 → 128, `pin_memory` and non-blocking GPU copies, `cudnn.benchmark=True` on CUDA, `feature_extract_processes: 24`, `background_workers: 4`. Cell count and epochs stay at 50,000 × 2 per branch. `scripts/verify_local.py` passes. Not yet run on Crunch.
