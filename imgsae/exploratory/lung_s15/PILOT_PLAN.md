# Sybil-1.5 pilot on NLST dev (plan round 2, step 1)

**Status:** written and committed before any Sybil-1.5 score exists. Dev only (Sybil's dev split); the test split is not touched. Descriptive: no hypothesis, nothing here is "confirmed". Task `sybil15_pilot` ($3.00, lead 1 Dec 2026), account `shforghani2002`. Plan context: `docs/DECEMBER_PLAN_R2_2026-12-01.md`.

## 1. What the pilot must answer
| ID | Question | Readout | Gate |
|---|---|---|---|
| P1 | Does our run reproduce the authors' own setup check? | seed0 on the authors' example volume (`examples/rve_example`, `examples/nlst.csv`). The README's [-1.546875] x 6 (test loss 0.5797) belongs to an older checkpoint: GitHub issue #3 of `YalaLab/pillar-finetune` (closed 18 Jun 2026; the authors reproduced the discrepancy) shows the current Sybil-1.5 seed0 (md5 `9de5c2c1…73bc`) gives [-2.21875] x 6, test loss 0.6579. Found by the Neon review of this plan (1 Dec), checked by reading the issue. | all 6 logits within 0.04 of -2.21875 (about 2-3 bf16 steps), and seed0 md5 recorded against the issue's, else **STOP** |
| P2 | Does Sybil-1.5's preprocessing take the true slice spacing? | for every pilot series: RAVE's recorded z spacing (`processing_metadata.original_spacing[2]`) against the DICOM spacing in our dev table (`true_spacing`, from slice positions) | reported as counts; "full" expected equal within 0.01 mm; "half" (every second slice) expected 2x within 0.02 mm |
| P3 | Is the score stable when an overlapping series is replaced by a non-overlapping one (the H7 situation)? | set C (stretched, spacing/thickness <= 0.65): Δ = ensemble 1-year logit (half - full): mean, SD, share with \|Δ\| >= 0.25 x SD of the ensemble 1-year logit over sets A and B; next to Sybil v1's Δ (z-fix - main, mean member 1-year logit) on the same series, from the existing dev files | descriptive |
| P4 | What does one scan cost? | seconds per series for download, RAVE, and model per seed; billed cost; projection for the test run (about 6,330 series <= 2.5 mm) | decides the test-run design |
| P5 | Is the output sane? | AUROC of the ensemble 1-year logit, set A (one-year cancers) against set B (no cancer within 1 year); Spearman with Sybil v1 on A and B | descriptive; dev is optimistic for both models |
| P6 | How are the 3 seeds combined? | the authors' rule (`scripts/ensemble.py`: mean of the 3 seeds' `survival` logits); between-seed SD | the rule is fixed now for all later steps |

## 2. Sample (`s15_pilot_manifest.py`, seed 20261201)
From the dev exam table (`exams_dev.csv`, 7,336 exams) and the dev scan list (`manifest_dev.csv`), series with slice thickness <= 2.5 mm (as Sybil-1.5's own NLST evaluation):
- **A:** 30 exams with a lung cancer within 1 year (y1 = 1).
- **B:** 40 exams with y1 = 0.
- **C:** 30 exams with 0 < spacing/thickness <= 0.65 (stretched for Sybil v1), not in A or B; each is run twice: "full" (all slices) and "half" (every second slice by position, DICOM files untouched otherwise).
- 100 exams, 130 series runs. The outcome is used only to draw A and B; the cloud list has no outcome column.

## 3. Pipeline (the authors' code, pinned)
- `pillar-finetune` @ `47506d5267cb448867fe415d416910ce6aad9422` (installed from its `uv.lock`; flash-attn 2.8.3 from the official prebuilt wheel matching torch 2.8 and its C++ ABI).
- `rave` (rad-vision-engine) @ `20adeb873021c864e9410fae8898b0c8da309769` (the commit in `uv.lock`), config `configs/ct_chest.yaml` (1.25 mm, middle 256 slices, 256 x 256 centre crop, 10-bit HEVC export).
- Weights: Hugging Face `YalaLab/Pillar0-Sybil-1.5` (seed0, seed1, seed2 `epoch=2.ckpt`) and the backbone code and config of `YalaLab/Pillar0-ChestCT` (loaded by the authors' code), both with revisions recorded; token from the Modal secret `hf-read`. Pickle checkpoints are loaded only inside the cloud container.
- Scoring: the authors' command `scripts/train.py configs/csv_dataset.yaml --resume <seed>/epoch=2.ckpt --evaluate` (test phase only), one run per seed, on a CSV of our RVE files (split = test, dummy y and time_at_event: not used for any readout); outputs `logs/csv/<seed>/checkpoints/3/test.csv`.
- Cloud: CPU containers download each series from IDC and run RAVE; one L4 container scores all series with the 3 seeds. Every finished series is saved at once on the volume `imgsae-s15`.

## 4. Stop rules
P1 fails; errors above 5% of series; any non-finite logit; the money guard refuses; a P2 mismatch on a "full" series (reported and investigated before any later step).

## 5. Outputs
`results/s15/pilot/`: per-series RAVE metadata and timings, per-seed and ensemble logits, `pilot_summary.json` (P1-P6), and a short report. Committed before they are interpreted.

## 6. What it decides
Go / no-go and design of the test-run plan (step 2): cost per series, the seed rule, whether thick (> 2.5 mm) series need their own handling, and whether the spacing test belongs in the confirmatory plan.
