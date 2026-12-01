# Sybil-1.5 pilot on NLST dev (plan round 2, step 1)

**Status:** written and committed before any Sybil-1.5 score exists (first commit `3f5d6cf`; review fixes `b2d1812` and the commit adding this version). Dev only (Sybil's dev split); the test split is not touched. Descriptive: no hypothesis, nothing here is "confirmed". Task `sybil15_pilot` ($3.00, lead 1 Dec 2026), account `shforghani2002`. Plan context: `docs/DECEMBER_PLAN_R2_2026-12-01.md`.

**Reviews before launch (Gemini 4 Neon, AI Studio, Extra High, 1 Dec):** round 1 (whole bundle; reply stopped at 10 min, findings read from its thoughts and checked) found the outdated P1 reference and run-safety issues; round 2 was split in three (A evaluation fidelity, B cloud mechanics: both stopped early, findings read from their thoughts; C analysis: full answer). Every accepted finding is fixed in this version; the log lists them.

## 1. What the pilot must answer
| ID | Question | Readout | Gate |
|---|---|---|---|
| P1 | Does our run reproduce the authors' own setup check? | seed0 on the authors' example volume (`examples/rve_example`, `examples/nlst.csv`). The README's [-1.546875] x 6 (test loss 0.5797) belongs to an older checkpoint: GitHub issue #3 of `YalaLab/pillar-finetune` (closed 18 Jun 2026; the authors reproduced the discrepancy) shows the current Sybil-1.5 seed0 (md5 `9de5c2c1…73bc`) gives [-2.21875] x 6, test loss 0.6579. | all 6 logits within 0.04 of -2.21875 (about 2-3 bf16 steps), seed0 md5 recorded against the issue's, else **STOP** |
| P2 | Does Sybil-1.5's preprocessing take the true slice spacing? | for every pilot series: RAVE's recorded z spacing (`processing_metadata.original_spacing[2]`) against the spacing measured in the cloud from the same series' slice positions (median step; x2 for "half"); the dev table's `true_spacing` as a cross-check (one set-A series has 0 there: duplicate slice positions, reported separately); counts, missing values | "full" expected equal within 0.01 mm; "half" (every second slice) 2x within 0.02 mm |
| P3 | Is the score stable when an overlapping series is replaced by a non-overlapping one (the H7 situation)? | all stretched pilot series (spacing/thickness <= 0.65; here all = 0.5): Δ = ensemble 1-year logit (half - full): mean, SD, share with \|Δ\| >= 0.25 x SD of the ensemble 1-year logit over **set B** (random exams without a one-year cancer); reported for all, for the cancers of set A, and for B + C. Next to it, Sybil v1's Δ (z-fix - main, mean member 1-year logit) on the same series from the existing dev files, each model against its own set-B SD. These are different interventions (v1: size of its z-stretch error; 1.5: slice thinning at correct spacing): side by side, not a test. A+B pooled SD only as a secondary. | descriptive |
| P4 | What does one scan cost? | download and RAVE seconds on "full" rows (mean, median, p90), RAVE on "half" rows separately; scoring seconds per series per seed with the start-up separated (pilot run minus the 2-series smoke run); projection of GPU and CPU hours for the test run (about 6,330 series <= 2.5 mm); billed cost from the ledger | decides the test-run design |
| P5 | Is the output sane? | AUROC of the ensemble 1-year logit, set A (one-year cancers) against set B; Sybil v1's AUROC on the same exams as a reference; Spearman with Sybil v1 within A and within B (pooled A+B as a secondary, it is case-control) | descriptive; dev is optimistic for both models |
| P6 | How are the 3 seeds combined? | the authors' rule (`scripts/ensemble.py`: mean of the 3 seeds' `survival` logits); between-seed SD for each year on "full" series | the rule is fixed now for all later steps |

## 2. Sample (`s15_pilot_manifest.py`, seed 20261201)
From the dev exam table (`exams_dev.csv`, 7,336 exams) and the dev scan list (`manifest_dev.csv`), series with slice thickness <= 2.5 mm (as Sybil-1.5's own NLST evaluation):
- **A:** 30 exams with a lung cancer within 1 year (y1 = 1). **B:** 40 exams with y1 = 0. **C:** 30 exams with 0 < spacing/thickness <= 0.65, not in A or B.
- Every selected series with 0 < spacing/thickness <= 0.65 (5 in A, 1 in B, 30 in C) is run twice: "full" (all slices) and "half" (every second slice by position; DICOM files otherwise untouched). 100 exams (100 participants), 136 series runs.
- The outcome is used only to draw A and B. The cloud list holds **no outcome and no set label** and is sorted by series UID; sets and outcomes stay in the local `pilot_sets.csv`.

## 3. Pipeline (the authors' code, pinned)
- `pillar-finetune` @ `47506d5267cb448867fe415d416910ce6aad9422` (installed from its `uv.lock`; flash-attn 2.8.3 from the official prebuilt wheel matching torch 2.8 and its C++ ABI).
- `rave` (rad-vision-engine) @ `20adeb873021c864e9410fae8898b0c8da309769` (the commit in `uv.lock`), installed editable as in the authors' README so that it finds its exporter settings; config `configs/ct_chest.yaml` (1.25 mm, middle 256 slices, 256 x 256 centre crop, 10-bit HEVC export).
- Weights: Hugging Face `YalaLab/Pillar0-Sybil-1.5` (seed0, seed1, seed2 `epoch=2.ckpt`) and the backbone code and config of `YalaLab/Pillar0-ChestCT` (loaded by the authors' code), both with revisions recorded; token from the Modal secret `hf-read`. Pickle checkpoints are loaded only inside the cloud container.
- Scoring: the authors' command `scripts/train.py configs/csv_dataset.yaml --resume <seed>/epoch=2.ckpt --evaluate` (test phase only), one run per seed, on a CSV of our RVE files (split = test; y and time_at_event are dummies, never read); outputs `<run>/<seed>/checkpoints/3/test.csv`. A seed counts as done only when its output has one row per series.
- Cloud: CPU containers download each series from IDC and run RAVE; one L4 container scores all series with the 3 seeds. Every finished series is saved at once on the volume `imgsae-s15`. The smoke run also compares RAVE's decoded volume with an independent SimpleITK rebuild of the same series (both slice orders).

## 4. Stop rules
P1 fails; errors above 5% of series runs; any non-finite logit; a seed without one row per series; the money guard refuses; a P2 mismatch on a "full" series (reported and investigated before any later step).

## 5. Outputs
`results/s15/pilot/`: `pilot_scores.csv` (per series: all 6 years per seed and ensemble, geometry, timings, set, y1 added locally) and `pilot_summary.json` (P1-P6), and a short report. Committed before they are interpreted.

## 6. What it decides
Go / no-go and design of the test-run plan (step 2): cost per series, the seed rule, whether thick (> 2.5 mm) series need their own handling, and whether the spacing test belongs in the confirmatory plan.
