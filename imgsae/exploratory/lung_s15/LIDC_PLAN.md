# LIDC test: can Sybil-1.5's features fill the form's nodule items? (plan)

Date: 4 Dec 2026. The lead's go: "do LIDC test". Written and committed before any Sybil-1.5 LIDC feature exists. Exploratory; external public data (LIDC-IDRI); no NLST data used. Frozen analysis: `s15_lidc_probes.py` (imports step 3's `lung_p3/p3_probes.py` unchanged).

## 1. Question
1. **Automatic form (Q1):** given one point on a nodule (its centroid), do Sybil-1.5's tokens at that point give the radiologists' findings (texture, spiculation, margin, calcification, malignancy suspicion) **beyond simple image measures at the same point**?
2. **Step-3 repeat (Q2):** do Sybil-1.5's finer tokens (10 x 10 x 5 mm cells; Sybil v1: about 22 x 22 x 20 mm) add to the readers' outline measures, where Sybil v1 did not (step 3: at most +0.010)?

## 2. Data
Step 3's list, byte-identical (`results/s15/lidc_cloud.csv`, sha256 89522a41...): 883 LIDC-IDRI CT series (IDC public bucket), 2,651 nodule groups, reader outlines (DICOM SEG). The ratings (SR) stay on the PC, as in step 3.

## 3. Cloud (task `s15_lidc`, account forghanishayan, budget $4.5, expected about $3)
- **Input:** as B1: RAVE lossless export, clipped to -1024..3071 HU at load, no flip (B1 primary).
- **Nodules in the model's frame:** per nodule group, the consensus outline (pixels marked by >= half of its readers; step 3) is written into a mask copy of the series (+1000 inside, -1000 outside, all other tags unchanged), which goes through the same RAVE preprocessing (fine-pilot method). Kept fraction = voxels after / voxels expected; groups below 0.5 are excluded (step 3 rule).
- **Scoring:** the authors' command through our hook, 3 seeds, B1 settings (seed 0 with the finder, seeds 1-2 at seed 0's positions). Per scan and seed (`<key>.nod.npz`): every fine cell a nodule touches plus the 3 x 3 x 3 block around each nodule's centroid cell, with final and early tokens, the input maps (HU mean, SD, max; lung, soft-tissue, ground-glass, calcium fractions), the middle tokens of those cells, the coverage weights; seed 0: finder score and rank. B1's per-scan token file is also kept on the volume (for a later SAE).
- **Checks:** fingerprint per scan (sums of the clipped CT per slice, row and column, from preparation, must equal the model input: proves depth offset, order and axes); C1 = 0; clip check; finite logits; at least 98% of scans with the fingerprint passed per chunk. Smoke (3 series): HU inside the model-frame mask must be close to step 3's HU inside the outline for the same nodules.

## 4. Analysis (frozen; step 3's probe: L2 logistic, inner-tuned, patient-grouped 5 folds x 5 repeats; 99% patient-bootstrap intervals, best baseline per draw)
- **Population:** step 3's primary nodule groups (3-4 annotations, outline measures finite, Sybil v1 tokens), with Sybil-1.5 data in all 3 seeds and kept fraction >= 0.5. **Targets:** step 3's 5 binary findings (middle cases left out).
- **Blocks:**
  - **A**: the point-only measures, needing no outline: the input maps at the centroid cell and their mean over its 3 x 3 x 3 block, plus the cell position (17 values; 12 as splines, 5 linear: same design as step 3's H).
  - **Tc**: Sybil-1.5 final fine token at the centroid cell (384 values).
  - **Tw**: final fine tokens weighted by outline coverage.
  - **Ec, Ew**: the same for the early (patch-embedding) tokens.
  - **Mc**: middle token at the centroid.
  - **H, K, L**: step 3's (reader-outline measures; generic video network; Sybil v1 logits).
- **Primary:**
  - Q1 = A+Tc vs A.
  - Q2 = H+Tw vs the best of H, H+K, H+L.
  - Per finding and seed, a pass needs a gain >= 0.05 AUROC with the 99% lower bound > 0. The reading is "shown" only if **all 3 seeds** pass (step 3 needed >= 80% of members); otherwise "not shown". Ceiling flag if the best baseline is > 0.90.
- **Descriptive:**
  - Tokens alone (Tc, Tw, Ec, Ew, Mc; one probe per seed, AUROCs averaged over seeds; token vectors are never averaged across seeds, review 4 Dec) vs Sybil v1 tokens alone (one probe per member) and K alone on the same nodules (99% interval for each seed's Tw vs the best v1 member); A alone; H alone.
  - Size: Spearman of out-of-fold predictions with the readers' log volume (A, Tc, A+Tc; per seed, averaged).
  - Full rating scales (Spearman; A vs A+Tc, H vs H+Tw).
  - Finder: per scan, top-1 cell on or next to a nodule; per nodule, best cell rank by size.
  - Sybil-1.5 scan logit vs the most suspicious nodule (step 3: v1 0.785).
  - Sensitivity without z-flagged scans.

## 5. What can go wrong
- RAVE keeps a 320 mm box: nodules outside are excluded (counted).
- A 3-5 mm nodule fills only part of one cell: the token mixes nodule and lung. A has the same limit, so the comparison stays fair.
- Ceiling: H was 0.94-0.995 for 4 findings in step 3. Q1's baseline A is weaker, so Q1 has room to show a gain.
- The point still comes from the readers. A fully automatic form also needs a finder; the finder numbers are descriptive only.
- Linear probes only.

## 6. Order and money
1. Smoke: 3 series, about $0.3.
2. Preparation: 8 CPU shards.
3. Scoring: 2 chunks x 3 seeds.
4. Download the small nodule files only (about 200 MB).
5. Run the analysis; commit its output before reading it.
6. One short AI Studio findings check.
7. Report.

Budget: $4.5 for `s15_lidc`, funded by lowering two finished tasks to about their spend: B1 17.5 -> 16.75 and L2 audit 45 -> 42.6. The reserve is not touched, and the total stays under $125.
