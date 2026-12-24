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
