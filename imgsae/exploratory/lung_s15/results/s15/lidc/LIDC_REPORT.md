# LIDC report: can Sybil-1.5's features fill the form's nodule items?

Plan: `LIDC_PLAN.md`, committed before any feature (a04cf1f; review fixes 4 Dec, before any feature). Output committed before reading: c7a1538. Exploratory; external public data (LIDC-IDRI). Cost: task s15_lidc about $3.74 (limit $5.0).

## What was done
- 883 CT series; for each nodule group (3-4 readers: 1,367 groups, 687 patients) the readers' consensus outline went through Sybil-1.5's own preprocessing.
  - Fingerprint check (model input = prepared scan): 883/883.
  - Mask HU vs outline HU: median difference 15 HU.
- 3 seeds. Step 3's frozen probe was used (linear, patient-grouped 5 x 5 cross-validation, 99% bootstrap intervals).
- Blocks:
  - A = simple image measures at the nodule's centre point (no outline).
  - Tc = Sybil-1.5 token at the centre point.
  - Tw = tokens weighted by the outline.
  - H = the readers' outline measures (step 3).

## Results (AUROC; gain with 99% interval, seed 0; seeds passing the rule "gain >= 0.05 and interval above 0")
| Finding | A (point measures) | A + Sybil-1.5 token | Gain | Seeds | Reading | H (outline) | H + tokens |
|---|---|---|---|---|---|---|---|
| Malignancy suspicion | 0.889 | 0.916 | +0.028 (+0.014 to +0.042) | 0/3 | not shown | 0.941 | 0.945 |
| Spiculation | 0.792 | 0.829 | +0.037 (+0.014 to +0.064) | 0/3 | not shown | 0.859 | 0.861 |
| Sub-solid | 0.923 | 0.958 | +0.036 (+0.004 to +0.070) | 0/3 | not shown (ceiling) | 0.994 | 0.994 |
| Calcification | 0.974 | 0.978 | +0.004 | 0/3 | not shown (ceiling) | 0.992 | 0.991 |
| **Ill-defined margin** | 0.846 | 0.902 | **+0.056 (+0.026 to +0.088)** | **3/3** | **shown** | 0.942 | 0.947 |

- For malignancy, spiculation and sub-solid, the interval is above 0 in all 3 seeds, but the gain is below the pre-set 0.05.
- Beyond the outline measures (Q2): 0/3 seeds for all 5 findings; gains -0.002 to +0.005 (Sybil v1 in step 3: at most +0.010).

**Descriptive (tokens alone, mean over seeds):**

| Block | Malignancy | Spiculation | Sub-solid | Calcification | Margin |
|---|---|---|---|---|---|
| Tc | 0.908 | 0.824 | 0.936 | 0.971 | 0.883 |
| Tw | 0.919 | 0.841 | 0.961 | 0.978 | 0.905 |
| Early token, outline-weighted | 0.914 | 0.829 | 0.965 | 0.986 | 0.899 |
| Sybil v1 tokens (step 3 design) | 0.825 | 0.822 | 0.784 | 0.678 | 0.757 |
| Generic video network | 0.58 | 0.58 | 0.66 | 0.46 | 0.66 |

- Tw minus the best v1 member: +0.08, +0.01 (-0.02 to +0.04), +0.15, +0.26, +0.11.
- Size: Spearman with the readers' volume: point measures 0.81, token 0.90, both 0.91.
- Full rating scales: point measures + token stay below the outline measures + token (malignancy 0.76 vs 0.80, texture 0.51 vs 0.62, margin 0.62 vs 0.74, sphericity 0.33 vs 0.54).
- Finder (trained on NLST cancers): its top cell is on or next to a nodule in 54% of scans. A nodule's best cell is in the top 20 for 2% (< 6 mm), 16% (6-10 mm), 63% (10-20 mm) and 95% (>= 20 mm) of nodules. False positives were not measured.
- Scan score vs the most suspicious nodule: AUROC 0.817 (v1 0.785).
- Without z-flagged scans: same.

## What it shows
- At one point given by the readers, Sybil-1.5's tokens hold much of what the readers rate. They also estimate nodule size well. Sybil v1's tokens held much less, except for spiculation.
- Beyond simple measures at the same point, the pre-registered gain is met only for **ill-defined margin**. Malignancy, spiculation and sub-solid show smaller gains. Calcification shows no gain, because the point measures alone already reach 0.974.
- Beyond the readers' outline measures: nothing, as with Sybil v1.

## Caveats (AI Studio findings check, adopted)
1. Not automatic: the centre point came from the readers. The current finder reliably reaches only nodules of 20 mm or more, and its false positives were not measured.
2. Margin passes the rule, but its interval (+0.026 to +0.088) does not prove a true gain of at least 0.05. The smaller gains are not called significant.
3. The v1 comparison is confounded by a 19 times smaller cell. It compares the models as used, not their training.
4. The early tokens alone are as good as the final tokens. A + early token was not tested, so the margin gain may be low-level (local texture) rather than deep.
5. Labels are subjective ratings of 3-4 readers on selected nodules, not pathology. Ceilings limit calcification, sub-solid and every outline comparison.

**Main sentence (draft):** "At reader-given LIDC-IDRI nodule centroids, Sybil-1.5's tokens met the pre-registered >= 0.05 AUROC gain over simple point measures only for ill-defined margin (+0.056, all 3 seeds), added nothing beyond the readers' outline measures, and do not yet allow an automatic form without a reliable nodule finder."

Files: `s15_lidc_summary.json`, `s15_lidc_nodules.csv`, `analysis_stdout.txt` (this folder); nodule files locally in `imgsae_data/s15_lidc/copy/`; B1-style token files on the cloud volume (forghanishayan, `/lidc/tokens*`).
