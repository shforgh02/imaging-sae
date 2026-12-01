# Step 2 report: Sybil-1.5 against the frozen radiologist form on the NLST test split

Date: 1-2 Dec 2026. Plan: `imgsae/exploratory/lung_s15/TEST_PLAN.md` (frozen `b64f679`, amendment A1 `9eeae2f`, addition `2ef21ef`; all before any test score). Output committed before interpretation: `438c210` (`test_summary.json`, `test_scores.csv`). This report is written after reading the output.

## 1. Result in one paragraph
On single baseline scans (the primary contrast, E1), Sybil-1.5 and the radiologist form are **not clearly different** for 1-year cancer (AUROC 0.892 vs 0.925; difference -0.033, 95% interval -0.094 to +0.021). On all screens, the form, which had prior scans on years 1-2, is **better** than single-scan Sybil-1.5 (-0.068, -0.112 to -0.029). For 6-year cancer at baseline there is **no clear difference**. Sybil-1.5 carries information that the form does not hold (strong test), but adding it to the form raises the AUROC only a little (+0.005 to +0.017; intervals include 0). Sybil-1.5 is **not better than Sybil v1** on this split (1-year: 0.04 lower, interval just includes 0), so the authors' reported +0.03 gain is not seen with the public pipeline as run here. **No positive slice-spacing shift** was seen with Sybil-1.5, clearly below Sybil v1 on the same exam pairs (b = -0.06 vs +0.29); scanners other than GE are untested, and the preprocessing and the model changed together.

## 2. What we wanted, what we did, what happened
| | |
|---|---|
| Wanted | To know whether the newest version of Sybil (Sybil-1.5, a 3D transformer) beats the frozen form (radiologist findings in a logistic model), whether it adds to it, and whether the slice-spacing problem of Sybil v1 is gone. |
| Did | Ran the authors' own pipeline (RAVE preprocessing, 3 seeds, ensemble = mean logit) on all 6,715 test exams; the cloud saw only images; outcomes stayed local. The logits are identical to the authors' command (checked on both accounts: difference 0.0). |
| Happened (what was checked) | The exact check covers the authors' model and scoring on their ready-made example file (P1) and our scoring path (identical logits). Their way of making image files from raw DICOM was run from their public code (RAVE @ 20adeb8, their README command); it cannot be compared with their own unpublished data files. |
| Happened | 6,711 of 6,715 scored (6,326 of the 6,330 primary exams <= 2.5 mm; 99.9%). 4 failed inside the authors' preprocessing (a stray image ~32 cm from the rest of the series; none was a cancer). Cost $13.48 measured of the $30 task budget. |

## 3. Numbers
**Primary and key secondaries (participant bootstrap, 10,000 draws)**
| ID | Population | Exams / cancers | Sybil-1.5 | Form | Difference (95% interval) | Bootstrap p | Reading (fixed in advance) |
|---|---|---|---|---|---|---|---|
| **E1 (primary)** | baseline, <= 2.5 mm, 1-year | 2,141 / 39 | 0.892 | 0.925 | -0.033 (-0.094 to +0.021) | 0.249 | no clear difference |
| E2 | all screens, 1-year | 6,289 / 82 | 0.878 | 0.946 | -0.068 (-0.112 to -0.029) | 0.0008 | the form (prior scans on years 1-2) better than single-scan Sybil-1.5 |
| E3 | baseline, 6-year, complete case | 1,878 / 123 | 0.724 | 0.745 | -0.021 (-0.074 to +0.033) | 0.436 | no clear difference |

**Added value (form + Sybil-1.5, cross-fitted; intervals conditional on the fixed out-of-fold scores)**
| | AUROC form | AUROC form + Sybil-1.5 | Gain (interval) | Test of Sybil-1.5 given the form |
|---|---|---|---|---|
| baseline, 1-year | 0.925 | 0.933 | +0.008 (-0.009 to +0.024) | LR 28.7, p < 0.001 |
| all screens, 1-year | 0.946 | 0.951 | +0.005 (-0.004 to +0.013) | clustered Wald z = 5.6, p < 0.001 |
| baseline, 6-year | 0.745 | 0.762 | +0.017 (-0.010 to +0.043) | LR 23.0, p < 0.001 |

Why a strong test but a small gain: the test asks whether Sybil-1.5 holds *any* information the form does not; with thousands of exams even modest extra information is detected. The AUROC asks how much the *ranking* of cancers improves; the form already ranks very well (0.93-0.95), so there is little room. The combination weights are cross-fitted, but on this test split; they are not validated on outside data.

**Sybil-1.5 vs Sybil v1 (same exams; 2,000 draws)**
| | Sybil-1.5 | v1 (mean logit) | Difference (interval) | v1 calibrated: difference (interval) |
|---|---|---|---|---|
| E1 population | 0.892 | 0.932 | -0.040 (-0.088 to +0.005) | -0.037 (-0.086 to +0.009) |
| E2 population | 0.878 | 0.916 | -0.039 (-0.080 to +0.002) | -0.036 (-0.077 to +0.003) |
| E3 population | 0.724 | 0.732 | -0.008 (-0.055 to +0.039) | -0.003 (-0.052 to +0.043) |

**Slice-spacing effect (H7 analogue; consecutive screens, <= 2.5 mm; 4,081 pairs, 108 change their stretch status)**
| Model | b (change in 1-year logit when a scan becomes stretched) | b per SD of the model's logit |
|---|---|---|
| Sybil-1.5 | -0.056 (-0.179 to +0.060) | -0.06 (-0.19 to +0.06) |
| Sybil v1, same pairs | +0.294 (+0.156 to +0.437) | +0.28 (+0.15 to +0.42) |
Pairs without a GE scanner: only 6 change status; not evaluated (rule: >= 30).

**Checks**
| Check | Result |
|---|---|
| Coverage per half (>= 98% rule) | A 3,144/3,147, B 3,182/3,183 (<= 2.5 mm); all series A 3,322/3,325, B 3,389/3,390 |
| Form AUROC on all vs scored exams | identical (0.946 / 0.946; baseline 0.925 / 0.925): no selection by the failures |
| Geometry flags | 199 scored series (144 of the 160 with duplicate slice positions); without them E1-E3 are unchanged (-0.037, -0.068, -0.023) |
| Slice order not monotonic in InstanceNumber | 180 series (reported) |
| Six-year output | effectively one number: ensemble year-6 minus year-1 median 0, 99th percentile 0.03, above 0.1 in 23 of 6,711 scans (maximum 0.34; per seed maximum 1.01); year-1 and year-6 rankings agree (Spearman 0.9999). Mean between-seed SD of the 1-year logit 0.40 |
| Thick series (> 2.5 mm, audit only) | 385 exams, 4 one-year and 8 six-year cancers: too few to read (1-year AUROC Sybil-1.5 0.948, v1 0.922, form 0.979; 6-year 0.742, 0.679, 0.711) |

## 4. What it shows, and what it does not
- **Shows:** at baseline, a single CT read by the newest Sybil is not clearly better or worse than the radiologist's recorded findings in a simple form. On follow-up screens the form (which used prior scans) is better. Sybil-1.5 holds some extra information, but the gain in AUROC is small and uncertain.
- **Shows:** no positive slice-spacing shift with Sybil-1.5 (b = -0.06, interval -0.18 to +0.06), clearly below Sybil v1 on the same 108 changed pairs (+0.29, +0.16 to +0.44). **Does not show:** that the shift is exactly zero (no equivalence margin; the interval allows a small negative shift), anything about non-GE scanners (6 changed pairs, not evaluated), or whether the change comes from the preprocessing or from the model (both changed). The pilot's direct test (thinning a series: Sybil-1.5 -0.02 vs v1 -0.38) points the same way.
- **Does not show:** that Sybil-1.5 and the form are equivalent (no margin was fixed; the E1 interval is wide, -0.094 to +0.021, with 39 cancers).
- **Does not show:** that Sybil-1.5 is worse than Sybil v1 (intervals include 0), only that the +0.03 gain the authors report is not seen here, with the public pipeline as run here. Possible reasons we cannot separate: differences between their unpublished data files and RAVE run from raw DICOM; their metric (it may be a censoring-adjusted AUC; ours is a binary AUROC); their test population; chance.
- **Not verified:** which NLST participants Sybil-1.5 was trained on. If some of these test exams were in its training data, its numbers here would be optimistic, not pessimistic.

## 5. What can go wrong (and what we did)
| Risk | Prevention |
|---|---|
| Our pipeline differs from the authors' | Model and scoring: authors' example reproduced exactly on all 3 accounts; hooked scoring = authors' command (diff 0.0). Preprocessing from raw DICOM: their public code and README command; their own data files are not public, so this part cannot be checked |
| Failures pick out hard cases | Only 4 failures, no cancer among them; the form's AUROC is the same on all and on scored exams |
| Choices made after seeing results | Plan frozen and reviewed before any score; output committed before reading (`438c210`) |
| Uneven inputs (prior scans) | E1 (single scan on both sides) is the primary; E2 is labelled with the asymmetry |

## 6. Saved for later work (no analysis yet)
- Hidden 1,152-d vectors (input of the risk head) for all 6,711 scans x 3 seeds: `imgsae_data/s15_vol/test_copy/hooked/` (local) and the cloud volumes.
- Inner tokens of seed 0 for all 6,711 scans (512 finest of 32,768 positions, all 1,024 middle and 16 coarsest; 384-d each) on the cloud volumes of the two test accounts (`/vol/tokens`).
