# Broad Liver 1 — Team Working Notes

Working notes for our two-person team on **Metabolic Liver Disease ML Competition — Part 1**.
Team split: one owner for the **BODIPY (lipid droplets)** channel, one owner for the **MitoTracker (mitochondria)** channel.

> **Hard rule for this project:** this laptop is for notes, reading, and light editing only.
> No training, inference, or heavy computation here. All compute happens on **Colab / Kaggle free**
> for development, and on **Crunch cloud** for final training/inference (code submissions).

---

## Competition snapshot

| Item | Details |
|---|---|
| Competition | Metabolic Liver Disease Machine Learning Competition — Part 1 (`broad-liver-1`) |
| Host | Eric and Wendy Schmidt Center (Broad Institute), with the Diabetes Initiative, Novo Nordisk Foundation Center for Genomic Mechanisms of Disease, and MGH |
| Platform | Crunch (`hub.crunchdao.com`) |
| Prize pool | Part 1: **$7,000** (total across 4 parts: $50,000) |
| Task | Predict two held-out fluorescent channels — **BODIPY (lipid droplets)** and **MitoTracker (mitochondria)** — from Hoechst (nucleus), Phalloidin/WGA (actin/membrane), brightfield, and condition |
| Cells | Hep3B human liver cell line; 256×256 crops (76 µm wide) |
| Data size | 721,869 cells from 108 wells |
| Conditions | 6: normoxia or hypoxia × 3 free-fatty-acid levels (baseline, low, high) |
| Part 1 perturbations | None (gene knockdowns start in Part 2) |
| Input shape | `float32 [3, 256, 256]` = Hoechst, Phalloidin/WGA, brightfield (counts / 65,535) |
| Target shape | `float32 [2, 256, 256]` = BODIPY, then MitoTracker (counts / 65,535) |
| Leaderboards | **Pixel** and **Embedding**; both scored as one combined score each; prizes on both |
| Baseline to beat | U-Net quickstarter with default parameters |
| Team limit | 8 members; only the **team leader** is ranked |
| Submission limits | 5/day (UTC), 10 successful/week; predictions ≤ 12 GiB total; `resources/` ≤ 10 GB |
| Start | Dec 21, 2026, 16:00 UTC |
| Submission deadline | **Mar 1, 2027, 16:00 UTC** |
| Run selection deadline | **Mar 3, 2027** |
| Private test evaluation | ~Mar 17, 2027 |
| Late submissions | Allowed until Jul 15, 2027, but **no prizes** |

---

## Repo index

| File | What it covers |
|---|---|
| `01-prerequisites.md` | Skills, tooling, and checklists needed before starting |
| `02-biology-knowledge.md` | Minimum biology + the 23 handcrafted features explained |
| `03-task-data-scoring.md` | Exact task, data layout, submission format, scoring formulas, rules |
| `04-team-split-lipid-vs-mito.md` | How the BODIPY vs MitoTracker split works and how we integrate |
| `05-cloud-setup-colab-kaggle.md` | Cloud-only setup for Colab / Kaggle + Crunch workflow |

---

## Ground rules we agreed on

1. **One team entry.** Only the team leader is ranked; prizes are split equally among team members.
2. **One combined submission.** Both channels must be produced by the same selected run (or prediction file set). The two channel models are merged into one pipeline before submitting.
3. **Shared contract.** Same preprocessing, same masks, same condition encoding, same local validation split, one shared evaluation script.
4. **Cloud only.** No training on the laptop. Small dataset (~6 GB) on Colab/Kaggle for development; full training in Crunch cloud via code submission.
5. **Method description is mandatory.** Must be a real description (≥5 sentences per section: Method Description, Rationale, Data and Resources Used). No placeholders.
6. **No public sharing of code/methods/results** before the Schmidt Center publishes its research paper on the competition.
7. **Disclose external resources** (data, pretrained models, embeddings) in the method description.

---

## Key links

- Competition page: https://hub.crunchdao.com/competitions/broad-liver-1
- Rules: https://hub.crunchdao.com/competitions/broad-liver-1/rules
- Datasets tab: https://hub.crunchdao.com/competitions/broad-liver-1/resources/datasets
- Quickstarters: https://hub.crunchdao.com/competitions/broad-liver-1/resources/quickstarters
- Competition docs (detailed): https://docs.crunchdao.com/competitions/competitions/broad-liver/crunch-1
- Scoring code: https://github.com/crunchdao/crunch-broad-liver-1/blob/master/crunch_broad_liver_1/scoring.py
- Python package: https://github.com/crunchdao/crunch-broad-liver-1
- Crunch participation docs: https://docs.crunchdao.com/competitions/participate
- Teams docs: https://docs.crunchdao.com/competitions/teams
- Whitelisted libraries: https://hub.crunchdao.com/competitions/broad-liver-1/resources/whitelisted-libraries
- Crash course lectures: https://www.youtube.com/playlist?list=PLKocS2ay-K3w
- Forum: https://forum.crunchdao.com/ · Discord: https://discord.crunchdao.com/

---

## Immediate next steps

- [ ] Both: register on Crunch, accept rules, form team, designate leader.
- [ ] Both: watch crash course (biology / tech / data); read `02-biology-knowledge.md` and `03-task-data-scoring.md`.
- [ ] Decide who owns BODIPY vs MitoTracker (tie-breaker: run the quickstarter on `small`, compare per-channel hardness; weaker channel = bigger upside).
- [ ] Both: get Colab or Kaggle running with the `small` dataset (~6 GB) and the U-Net quickstarter.
- [ ] Agree on shared preprocessing/mask/eval interface (`04-team-split-lipid-vs-mito.md`).
- [ ] Submit a combined baseline early; use it as the reference to beat.
