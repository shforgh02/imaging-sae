# Sybil-1.5 pilot on NLST dev: report (1 Dec 2026)

Plan: `imgsae/exploratory/lung_s15/PILOT_PLAN.md` (committed before any score). Outputs: `pilot_summary.json`, `pilot_scores.csv` (this folder). Runs on account shforghani2002, task `sybil15_pilot`: smoke 057 ($0.22, failed in my own check), smoke 058 ($0.22), diag 059 ($0.11), prep 060 ($0.39), score 061 ($0.39): **$1.33 of $3.00**. Descriptive pilot on dev; nothing here is a confirmed result.

## 1. What ran
100 dev exams (A 30 one-year cancers, B 40 without, C 30 stretched), 136 series runs (every stretched series also with every second slice). Preparation: 136 of 136, 0 errors. Scoring with the authors' own evaluate command: 3 seeds, 136 of 136 rows each, exit code 0.

## 2. Answers to P1-P6
| ID | Result |
|---|---|
| P1 | **Passed exactly**: seed0 on the authors' example = [-2.21875] x 6 (GitHub issue #3 value); seed0 md5 = the issue's. Our run reproduces the authors' model path. |
| P2 | Full series: **97 of 99** have RAVE's z spacing = the spacing measured from slice positions (within 0.01 mm); every-second-slice series: 36 of 36 (2x, within 0.02 mm). The mismatches are all series with **duplicate slice positions** (section 3). |
| P3 | Replacing an overlapping series by every second slice barely moves Sybil-1.5: mean Δ 1-year logit **-0.02** (SD 0.13; 11% of series move by >= 1/4 of the set-B SD), against Sybil v1's z-fix shift on the same 36 series **-0.38** (SD 0.60; 69%). Cancers (n = 5): -0.05 vs -0.12. Different interventions, side by side: Sybil-1.5's route has no thickness-as-spacing error, and its score is stable to the reconstruction change behind H7. |
| P4 | Download 10.2 s, RAVE 7.1 s per series (means, full); scoring 1.18 s per series per seed after start-up. Measured cost: prep $0.0029 per series, scoring about $0.0028 per series (3 seeds, start-up included). Projection for the test split (6,330 series <= 2.5 mm): about 6.2 L4 GPU-hours and 31 CPU container-hours, roughly **$20-25** in total (to be fixed in the test-run plan). |
| P5 | AUROC (A vs B, ensemble 1-year logit): **0.89 [0.81, 0.96]**; Sybil v1 on the same exams 0.98 [0.96, 1.00]; difference -0.10 [-0.17, -0.03] (bootstrap, exploratory). Without the broken series (section 3): 0.90. Spearman with Sybil v1 within A 0.24, within B 0.13 (pooled A+B 0.64 is driven by the case mix). **Caution:** dev flatters Sybil v1 (its model selection used dev: dev 0.969 vs test 0.914 overall); 30 cancers; the published Sybil-1.5 test value (0.945) lies inside our interval. A warning sign to watch in the test run, not a result. |
| P6 | Rule fixed: mean of the 3 seeds' logits (authors' `scripts/ensemble.py`). Mean between-seed SD of the 1-year logit 0.45 (set-B SD of the ensemble 0.79): single seeds disagree a lot; the ensemble is needed. |

## 3. Unplanned findings (descriptive)
1. **Duplicate slice positions break Sybil-1.5's preprocessing.** RAVE sorts files by InstanceNumber and SimpleITK takes the z spacing from the first files. In 3 pilot series with duplicate positions: one non-cancer series (set B) got z spacing **0.0145 mm instead of 2.0 mm** and was reduced to a **2-slice volume**, which Sybil-1.5 scored without any warning (1-year logit -1.36, high for this group); one cancer series with doubled slices got 1.24 mm (chest length about right); one Siemens series got 1.77 instead of 1.8 mm. In NLST, **2.8% of dev and 2.5% of test series (<= 2.5 mm)** have at least one duplicate position (160 test series). How the authors handled them in their own cache is not public.
2. **HU range squeeze in the video step.** RAVE converts 16-bit grey to 10-bit YUV in limited ("TV") range while tagging it full range; air decodes to -767 HU, the HU scale is compressed to about 86% (ramp test: slope 0.859). The authors' own example file shows the same codes (air = 64), so our run reproduces theirs. A different ffmpeg build that honours the tag would give the model different intensities: a reproducibility trap, not shown to change scores.
3. **The 6 yearly outputs are one number:** for every pilot series, years 1 to 6 differ by at most 0.014 logit (hazard terms are zero; only the base term varies). Sybil-1.5's "6-year risk" equals its 1-year ranking on these exams.

## 4. What this means for the next step (test-run plan, step 2)
- Go: the pipeline runs as the authors' and costs about $20-25 for the whole test split.
- The plan must pre-specify the handling of series with duplicate positions (as-published scoring as primary; flag every series whose RAVE z spacing differs from the position spacing; a sensitivity analysis without them or with de-duplicated slices), report the 6-year equals 1-year property, and use the 3-seed mean.
- The P5 warning (0.89 on dev) is to be checked on test, where the authors report 0.945.
