# Step 3 plan: does Sybil encode the radiologists' findings? (LIDC-IDRI probes)

**Status:** written 2 Dec 2026, before any step 3 feature exists; revised after the AI Studio plan review (2 Dec: 3 blockers, 3 important points, all taken); confirmation review "No blockers" with 4 small changes (quantile knots, ratings inside H in the conditional probe, ties as 1/2, s_H up to 30), all taken; cloud code reviewed in 3 narrow parts (forward GO; geometry GO after SEG checks; robustness GO after atomic done-markers and safe work folders), all fixes taken; frozen by the commit that carries this line. Plan round 2, step 3 (`docs/DECEMBER_PLAN_R2_2026-12-01.md`); lead's go: "go step 3" (2 Dec 2026). Exploratory (external data, mechanism question); no NLST outcome and no NLST test data are used.

## 1. Question
The lead asked whether we can go "one layer deeper" and see whether Sybil "can show the rad finding". At a nodule, do the inner tokens of Sybil v1 hold the findings radiologists rate (malignancy suspicion, spiculation, sub-solid texture, calcification, ill-defined margin) **beyond** (a) the nodule's size, density and position, (b) a network of the same architecture that never saw CT (r3d_18 with Kinetics-400 video weights, Sybil's own starting point), and (c) Sybil's own scan score? "Encoded" means linearly readable; it does not mean Sybil uses it for its risk (no causal claim).

## 2. Data (public, external; never used to train Sybil)
- **LIDC-IDRI** (IDC collection `lidc_idri`, CC BY 3.0): CT series with at least one outlined nodule: **883 series, 875 patients**.
- **Annotations:** the IDC DICOM conversion of the LIDC reader annotations (`dicom_lidc_idri_nodules`): 6,859 SR "evaluations" (one per reader per nodule; 9 ratings, pylidc volume/diameter) and 6,859 SEG outlines; annotations already grouped into **2,651 nodule groups** (pylidc clustering). Downloaded fresh with sha256 (`imgsae_data/lidc_p3/sr_manifest.csv`); every SR matched exactly one SEG (`lung_p3/results/p3_labels_summary.json`).
- **Ratings stay on the PC.** The cloud list (`results/p3_cloud_list.csv`, sha256 89522a41...) holds only CT/SEG addresses, nodule group ids and annotation counts.
- **Primary population:** nodule groups with **3-4 annotations** (1,378 groups, 690 patients). Groups with 5-8 annotations (14; clustering errors) and with 1-2 annotations are not in the primary analysis (1-2: secondary).

## 3. Model inputs and token positions (cloud job `cloud/p3_lidc_modal.py`, account forghanishayan, T4)
- Sybil's own preprocessing exactly as the L2 job (per-slice loading = Sybil's loader; torchio Resample + CropOrPad; equal to `Serie.get_volume()`, checked in the smoke), with the **z voxel size = the true slice spacing** (median DICOM position step) for every scan ("z-fixed").
- **Models:** Sybil v1 ensemble, 5 members (each separately); r3d_18 with Kinetics-400 weights on the same input tensor ("K").
- **Nodule mask:** consensus of the group's outlines (voxels outlined by >= 50% of its annotations). The mask goes through the same steps as the image (per-slice cv2 INTER_LINEAR resize to 256, the same Resample and CropOrPad) as a fractional map. Its mass per token cell gives weights; **nodule token = coverage-weighted mean** of the tokens (primary: layer4, 25 x 16 x 16 cells of 8 x 16 x 16 input voxels; secondary: layer3; secondary: the single highest-weight token, saved as *_c).
- **Exclusion (fixed):** nodules with less than 50% of their mask mass inside Sybil's box after crop/pad (Sybil crops wide fields of view and long scans).
- **Size, density, position, acquisition (H, 14 values):** from the SR (local): log mean pylidc volume, mean pylidc diameter, log mean pylidc surface area; in the cloud from the original HU in the consensus mask: mean, SD, 10th, 90th, 95th, 99th percentile and maximum; relative height from the lung top; distance (mm) from the centroid to the boundary of a crude lung mask (air < -400 HU not connected to the image border, components >= 10% of the largest, holes filled per slice); true slice spacing and pixel spacing. The 12 continuous values enter as cubic splines (4 knots at quantiles, fitted in the training folds), the 2 acquisition values linearly. Acquisition tags (maker, kernel, kV, field of view) are recorded.
- **Sybil scan score (L):** the 6 yearly logits (mean of the 5 members), z-fixed input.- Also saved for later work, no analysis here: 20 layer4 lung tokens per scan (cells >= 90% lung, no outline; positions fixed by the series UID), all members and K.

## 4. Targets (labels only; cut points fixed after seeing label counts, before any feature exists)
Reader mean per nodule group (ratings mapped to 1-5; calcification = share of readers rating any calcification). Middle cases are left out.
| Target | Positive | Negative | Counts (3-4 annotations) |
|---|---|---|---|
| Malignancy suspicion | mean > 3 | mean < 3 | 518 / 662 (198 left out) |
| Spiculation | mean >= 2 | mean < 1.5 | 335 / 763 (280) |
| Sub-solid texture | mean <= 3 | mean >= 4.5 | 118 / 1,060 (200) |
| Calcification | share > 0.5 | share = 0 | 155 / 1,124 (99) |
| Ill-defined margin | mean <= 3 | mean >= 4 | 221 / 893 (264) |

## 5. Analysis (`p3_probes.py`, on the PC; committed and tested on synthetic files before any feature exists; revised after the AI Studio plan review of 2 Dec)
- **Arms:** H; H+K; H+L; H+S_m for Sybil member m = 1..5. Tokens enter with all 512 values (standardised; no reduction). The same probe for every arm: L2 logistic regression on [s_H x standardised spline(H), standardised block]; the penalty C (1e-4 ... 1e2, 7 values) and the H weight s_H (1, 10 or 30, so that H is penalised less) are **tuned by an inner 3-fold patient-grouped CV inside every training fold** (score: AUROC).
- **Validation:** 5 folds grouped by patient and stratified by the target, **5 repeats** (seeds 0-4). **AUROC is computed within each test fold** and averaged over the 25 folds; differences likewise.
- **Intervals:** patient bootstrap (2,000 draws, seed 0) of the fold-averaged AUROC (weighted by the draw's patient counts; tied scores count 1/2) on the fixed out-of-fold scores (conditional; no p-values; the training variance is not included), **99% intervals** (5 targets). For each member the difference to the **best baseline is taken within each draw** (max over H, H+K, H+L).
- **Decision per target (fixed):** "**encoded beyond the baselines**" if, for **>= 4 of the 5 members**, AUROC(H+S_m) minus the best of AUROC(H), AUROC(H+K), AUROC(H+L) is **>= 0.05** and the lower 99% bound of that per-draw difference is > 0. Otherwise "**not shown**". The 5 targets are read separately; no claim about the family. Also reported: the relative reduction of 1 - AUROC, the SD of the fold differences, and a **ceiling flag** when the best baseline is above 0.90 (+0.05 may then be out of reach even when errors halve).
- **Secondary (descriptive, 2 repeats, never "confirmed"):** tokens alone (K; Sybil = mean token over members); layer3 tokens; the highest-weight token (one cell instead of the mask-weighted mean); a **conditional probe** with the other 4 primary ratings added to H as linear columns (same weight s_H; does Sybil hold the finding beyond the readers' other ratings?); **all 3-4-annotation nodules without leaving middle cases out**: Spearman correlation of out-of-fold ridge predictions (alpha tuned the same way) with the reader mean, for all 8 ratings (H, H+K, H+L, H+S mean); Sybil's scan logit against the scan's most suspicious 3-4-annotation nodule (max reader mean malignancy > 3 vs < 3; AUROC); the 5 targets on nodule groups with 1-2 annotations (if >= 30 per class).
## 6. Checks and stop rules
- **Before any paid run:** the job's CPU part and the network forward run locally on one real LIDC scan (identical package versions); the logits must match the X5 z-fixed logits of the same scan (computed on a T4).
- **Smoke (cloud, 3 scans scored by X5 too; one with in-plane crop, one with z crop, one with 23 nodule groups):** Sybil's demo case within 0.005 of the published scores; rebuilt volume equal to `Serie.get_volume()`; logits equal to X5's z-fixed logits (checked locally, max |diff| <= 1e-4); every SEG's SOP UID equals the SR's reference and every frame sits on a CT slice (positions within 0.01 mm); PNG overlays of the mapped masks on Sybil's input are looked at.
- **Stop:** a smoke check fails; errors in > 2% of series; non-finite outputs.

## 7. Cost
Account forghanishayan (room $12.40 under its project limit). Smoke about $0.30; run about $6 (T4, about 40 s per scan, 883 scans; X5 measured $0.0067 per LIDC scan for two volumes). Task budget `p3_lidc_probes` $10; the guard checks every launch.

## 8. What this can and cannot show
- **Can:** whether a simple reader can find each finding in Sybil's tokens better than in size/density/position, a generic network and Sybil's own score.
- **Cannot:** that Sybil *uses* the finding for its risk (no causal claim); that a finding is separate from correlated ratings (the conditional probe is only descriptive); that the cells hold only the nodule (a layer4 cell covers about 8 x 16 x 16 input voxels and its receptive field is wider: emphysema, pleura, kernel and protocol can enter; the mask-weighted mean also carries the outline footprint, which is why size is in H); anything about NLST cancer outcomes; anything about Sybil-1.5 (its tokens on LIDC are not in this step). LIDC ratings are subjective and readers knew the nodule size; nodule groups come from automatic clustering; the crude lung mask makes the boundary distance approximate.

## 9. Outputs
Local copy of the cloud features: `imgsae_data/lidc_p3/cloud_copy/` (outside git). `results/p3_probe_summary.json` and `results/p3_nodules.csv` committed before they are read; then `results/P3_REPORT.md`.
