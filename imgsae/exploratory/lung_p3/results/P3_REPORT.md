# Step 3 report: does Sybil encode the radiologists' findings? (LIDC-IDRI probes)

Date: 2-3 Dec 2026. Findings check: AI Studio (Extra High), 3 Dec: rule followed, no sign of leakage or join error; wording corrections applied. Plan `imgsae/exploratory/lung_p3/STEP3_PLAN.md`, frozen `71cc3a2` before any feature existed. Output committed before it was read: `0a759fd` (`p3_probe_summary.json`, `p3_nodules.csv`). Exploratory, external data (LIDC-IDRI), no NLST outcome.

## 1. Result in one paragraph
For all five findings the frozen reading is **"not shown"**: in no member did Sybil's nodule tokens add >= 0.05 AUROC over the best of (size/density/position/acquisition, the same plus a generic video network, the same plus Sybil's own score). Used alone, Sybil's tokens rank the findings much better than the generic network (AUROC 0.72-0.85 vs 0.48-0.68), but less well than the simple measures alone (0.86-0.995); added on top of the simple measures (size, density, position, outline shape, acquisition), Sybil gives at most **+0.010** (spiculation, third member S2; 99% interval +0.000 to +0.019). For four findings the baseline was already above 0.94, so +0.05 was nearly out of reach (ceiling); spiculation (baseline 0.860) is the fair test, and there Sybil adds +0.003 to +0.010.

## 2. What we wanted, what we did, what happened
| | |
|---|---|
| Wanted | The lead's question "one layer deeper: can it show the rad finding?": do Sybil v1's inner tokens at a nodule hold what radiologists rate, beyond size and density? |
| Did | Sybil v1 (5 members, z-fixed input) and r3d_18 with Kinetics-400 weights (Sybil's starting point) on 883 LIDC-IDRI CT series; each nodule's consensus outline pushed through Sybil's own geometry; coverage-weighted layer4 token per nodule; linear probes with tuned penalty, patient-grouped cross-validation (5 folds x 5 repeats); ratings stayed on the PC. |
| Happened | 883/883 series, 0 errors, logits identical to an earlier run (smoke); 2,648 of 2,651 nodule groups with tokens (3 mostly outside Sybil's box). Primary: 1,375 nodule groups with 3-4 annotations, 690 patients. Cloud cost $4.86. |

## 3. Numbers
**Primary (AUROC averaged over 25 test folds; 99% intervals from a patient bootstrap, best baseline taken per draw)**
| Finding | Yes / No | H | H+K | H+L | H+Sybil (5 members) | Best member gain (99% interval) | Members passing | Reading |
|---|---|---|---|---|---|---|---|---|
| Malignancy suspicion | 518 / 660 | 0.940 | 0.941 | 0.940 | 0.940-0.941 | -0.000 (-0.004 to +0.003) | 0/5 | not shown (ceiling) |
| Spiculation | 334 / 763 | 0.860 | 0.859 | 0.860 | 0.863-0.870 | +0.010 (+0.000 to +0.019) | 0/5 | not shown |
| Sub-solid texture | 118 / 1,058 | 0.995 | 0.995 | 0.995 | 0.993-0.995 | -0.000 (-0.001 to +0.001) | 0/5 | not shown (ceiling) |
| Calcification | 155 / 1,121 | 0.992 | 0.991 | 0.992 | 0.992-0.993 | +0.001 (-0.002 to +0.005) | 0/5 | not shown (ceiling) |
| Ill-defined margin | 221 / 890 | 0.943 | 0.945 | 0.945 | 0.946-0.950 | +0.005 (-0.004 to +0.012) | 0/5 | not shown (ceiling) |
H = size, density, position, acquisition (14 values, splines); K = generic video network (same architecture); L = Sybil's 6 yearly logits; Sybil = its layer4 tokens at the nodule.

**Secondary (descriptive)**
| Finding | Tokens alone: generic K | Tokens alone: Sybil (mean of members) | Layer3: H+K / H+Sybil | Highest-weight cell: H+K / H+Sybil | Conditional on the other 4 ratings: gain |
|---|---|---|---|---|---|
| Malignancy | 0.568 | 0.852 | 0.943 / 0.943 | 0.942 / 0.943 | +0.001 |
| Spiculation | 0.578 | 0.830 | 0.856 / 0.868 | 0.855 / 0.866 | +0.001 |
| Sub-solid | 0.682 | 0.828 | 0.995 / 0.995 | 0.995 / 0.995 | -0.000 |
| Calcification | 0.480 | 0.718 | 0.990 / 0.991 | 0.991 / 0.992 | -0.002 |
| Ill-defined margin | 0.672 | 0.793 | 0.947 / 0.954 | 0.949 / 0.951 | +0.002 |
- **All nodules, no middle cases left out** (Spearman of out-of-fold predictions with the reader mean; H vs H+Sybil): malignancy 0.798 vs 0.801; spiculation 0.522 vs 0.539; margin 0.717 vs 0.740; texture 0.609 vs 0.621; lobulation 0.571 vs 0.580; calcification 0.599 vs 0.604; sphericity 0.535 vs 0.538; subtlety 0.775 vs 0.781. Small gains only.
- **Sybil's scan score** ranks scans by their most suspicious nodule (reader malignancy > 3 vs < 3): AUROC 0.785 (596 scans).
- **Nodules with 1-2 annotations:** no gain (-0.005 to +0.005).

## 4. What it shows, and what it does not
- **Shows:** Sybil's nodule tokens rank the findings far better than a same-architecture network not trained on CT (alone 0.72-0.85 vs near chance for malignancy and calcification), yet less well than the simple measures alone; this may mostly reflect basic size, density and location in the tokens rather than finding-specific information. A simple (linear) reader of these tokens finds **nothing meaningful beyond the simple measures** (size, density, position, outline shape, acquisition): at most +0.010 AUROC, also with the finer layer3 and the single highest-weight cell, also on the full rating scales; the small spiculation and margin gains vanish (+0.001, +0.002) when the other four ratings are adjusted for.
- **Does not show:** that Sybil holds nothing more. (a) For four findings the baseline was 0.94-0.995, so a +0.05 gain was nearly impossible (ceiling); leaving out the middle cases (7-20%) made the ceiling sharper; the relative error reduction was at most 10.4%. The full-scale check without left-out cases (Spearman) also shows only small gains (largest: margin 0.717 to 0.740). (b) Probes are linear; information that only a non-linear reader can use is not tested. (c) A layer4 cell covers about 22 x 22 x 20 mm of the patient (Sybil halves the image to 256 pixels, then resamples z to 2.5 mm; 16 x 16 x 8 input voxels), so fine detail (spicules) may be averaged away. (d) The baseline uses the readers' own outlines (volume, diameter, surface area, HU inside the outline): it is a strong baseline that Sybil does not get. (e) "Encoded" is not "used": nothing here says what drives Sybil's risk.
- **For the paper:** we did not find the radiologists' findings as a richer, separate layer inside Sybil v1: at the nodule, what a linear reader can find in Sybil's tokens is already in simple measures of size, density, position and outline shape. This step says nothing about Sybil-1.5 (its tokens on LIDC were not part of it).

## 5. Cost and checks
Cloud $4.86 (smoke crash at start $0.24, smoke $0.19, round 1 $3.69, round 2 $0.74) of the $10 task budget. Smoke: Sybil demo exact, rebuilt volume = Sybil's own, logits identical to the earlier LIDC run; overlays checked by eye. Analysis: frozen code, tested on synthetic features (a planted signal was found, absent signals were not).
