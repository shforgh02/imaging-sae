# B1 report: Sybil-1.5 with correct input vs the frozen radiologist form (NLST test split)

Plan: `TEST_PLAN.md` section 8 (amendment A2/B1, addenda 1-3), committed before any B1 score. Outputs committed before reading (46e19cb primary, 3101293 companion). Cost: task s15_b1 about $16.7 (budget $17.5).

## What changed from step 2
Step 2 used the authors' default video export. In our ffmpeg it squeezed the grey scale (air about -771 HU). B1 uses the lossless export, clipped to -1024..3071 HU (the range the video export is meant to keep). Dev check: clipped 0.9475 = raw lossless 0.9475 (video 0.890).

## Results (6,326 of 6,330 exams scored; 4 unscored, 0 cancers)
| Contrast | Sybil-1.5 | Comparator | Difference (95% CI) | Reading |
|---|---|---|---|---|
| **E1 (sole primary)**: baseline, 1 year | 0.958 | form 0.925 | +0.033 (-0.019 to +0.092), p 0.22 | no clear difference |
| E2: all screens, 1 year | 0.946 | form 0.946 | 0.000 (-0.032 to +0.031) | no clear difference |
| E3: baseline, 6 years | 0.776 | form 0.745 | +0.031 (-0.013 to +0.075) | no clear difference |
| vs Sybil v1, E1 | 0.958 | 0.932 | +0.026 (-0.001 to +0.058) | no clear difference |
| vs Sybil v1, E2 | 0.946 | 0.916 | +0.030 (+0.003 to +0.059) | Sybil-1.5 better (exploratory) |
| Form + Sybil-1.5 vs form (baseline, 1 year) | | | +0.034 (+0.001 to +0.073), conditional CI; LR 57.4 | adds information (exploratory) |
| B1 minus step 2 (same exams), E1 / E2 | | | +0.066 (+0.026 to +0.113) / +0.068 (+0.038 to +0.105) | squeezed input cost about 0.07 |

Authors report all-screen 0.945 (v1 0.915): reproduced.

## Sensitivity checks
- S1 orientation (1,100 scans flagged by the z rule, rescored depth-reversed, 3 seeds): E1 +0.023 (-0.023 to +0.077), E2 0.000. Same reading.
- S2 without 160 duplicate-position exams (3 cancers): E1 +0.033 (-0.022 to +0.094). Same reading.
- Slice-spacing shift (H7): Sybil-1.5 b -0.05 (-0.23 to +0.13); Sybil v1 +0.29 (+0.16 to +0.44).

## Caveats (AI Studio findings check, adopted)
1. B1 is an amended primary run (after step 2), not an untouched one; report it together with step 2.
2. "No clear difference" is not equivalence: the E1 estimate favours Sybil-1.5, the interval is wide (39 cancers), and meaningful AI gains remain possible.
3. Comparisons other than E1 are exploratory (no multiplicity control).
4. The 0.07 loss is from the video export as run in our ffmpeg environment; not yet shown for other setups.

Proposed main sentence: "In the amended lossless-input primary analysis (baseline screens, 1-year cancer), Sybil-1.5 did not show superiority over the frozen radiologist form (AUROC 0.958 vs 0.925; difference +0.033, 95% CI -0.019 to +0.092); the interval is compatible with both a small disadvantage and a meaningful AI gain."

## Saved for SAE and automatic form (no rerun needed)
For all test scans and all 3 seeds: early-layer and final fine tokens at 1,536 positions (finder top 1,024 + 512 random), middle and coarse tokens at 3 stages, attention and HU maps. On the Modal volumes (armanfo `/b1` test_A, shforghani2002 `/b1` test_B), about 117 GB, not downloaded.

Files: `test_summary.json`, `test_scores.csv`, `b1_compare.json` (this folder); runs `imgsae/exploratory/lung_l2/results/runs/s15_b1_*.json`.
