# Sybil-1.5 on the NLST test split against the frozen radiologist form (plan round 2, step 2)

**Status:** FROZEN by the commit that adds this file, before any Sybil-1.5 score of a test exam exists. Lead's approval: "do. approve." (1 Dec 2026). The test split was used before (L1 12 Nov, the L2 freeze 18 Nov, X1-X10); Sybil-1.5 scores on it are new; every comparator below is frozen and is never refitted on test. Pilot and fidelity checks: `PILOT_PLAN.md`, `results/s15/pilot/PILOT_REPORT.md`, log 1 Dec.

## 1. Data
- **Exams:** the 6,715 test exams of the L2 assembly (`exams_test.csv`: one series per exam, Sybil's test split, years 0-2). Primary population: the **6,330 with slice thickness <= 2.5 mm** (Sybil-1.5's own NLST evaluation drops thicker series). The 385 thicker exams are scored too, for a separate audit only.
- **Outcomes and comparators (frozen, local only, never sent to the cloud):** y1 (cancer within 1 year), y6 (within 6 years, baseline screens, as in L2), participant id, screen year; the form logits **F1** (1-year) and **F6** (6-year) fitted on Sybil's train participants (L1/L2); Sybil v1 as published (mean member logit from `arrays_test_main.npz`; calibrated s1/s6 from the assembly).
- **Sybil-1.5 scores:** the authors' pipeline exactly as in the pilot (RAVE @ 20adeb8, pillar-finetune @ 47506d5, seeds 0-2, backbone revision b9dfd833); score = **mean of the 3 seeds' logits** (authors' `ensemble.py`); 1-year = year-1 logit, 6-year = year-6 logit. Run through the hooked wrapper, whose logits equal the authors' command exactly (pilot run 062: max |diff| 0.0 over 3 x 136).

## 2. Primary contrasts (estimation; participant bootstrap 2,000 draws, seed 0; two-sided 95% intervals)
| ID | Population | Contrast |
|---|---|---|
| E1 | baseline screens (year 0), <= 2.5 mm | AUROC for y1: Sybil-1.5 minus F1 |
| E2 | all screens, <= 2.5 mm | AUROC for y1: Sybil-1.5 minus F1 (participant-clustered) |
| E3 | baseline screens, <= 2.5 mm, y6 defined | AUROC for y6: Sybil-1.5 (year-6 logit) minus F6 |

**Reading rules (fixed now):** "Sybil-1.5 better than the form" only if the 95% interval's lower bound > 0; "the form better" only if the upper bound < 0; otherwise "no clear difference" with the interval. No non-inferiority claim (no margin was fixed). Holm-adjusted bootstrap p-values (two-sided) for E1-E3 are reported next to the intervals. E1 is the fair single-scan comparison (the radiologist saw a prior scan on years 1-2).

## 3. Pre-stated secondaries (descriptive; never "confirmed")
1. **Added value (as L2 X1 M3/M4):** a logistic combination of F1 + Sybil-1.5 cross-fitted with 10 participant folds (seed 0) on the primary population; AUROC of the combination minus F1 (bootstrap interval) and the 1-df likelihood-ratio test of Sybil-1.5 given F1 (in-sample). Same with F6 on baseline screens.
2. **Sybil-1.5 vs Sybil v1** on the same exams (E1-E3 populations): AUROC differences; this decomposes the authors' reported +0.03 (thick-slice exclusion, spacing, model).
3. **Preprocessing flags:** series whose RAVE z spacing differs from the slice-position spacing by > 0.01 mm, or whose position spacing is 0, are counted and listed; E1-E3 repeated without them (sensitivity). Number of test series with duplicate positions (160 expected) and how many RAVE mishandled.
4. **Thick-slice audit:** the 385 exams > 2.5 mm: number of y1/y6 cancers; AUROC of Sybil-1.5, Sybil v1 and the form on them.
5. **H7 analogue:** the frozen H7 regression (Δ year-1 logit between consecutive screens = a + b x Δstretched + c x ΔF1, participant bootstrap) with Sybil-1.5's logit, next to Sybil v1's frozen b = +0.311; and the same on pairs without a GE scanner.
6. **Six-year output:** max |year-6 minus year-1 logit| over all exams; between-seed SD of the 1-year logit.
7. Calibration is not assessed (the form is a logistic model fitted on NLST, Sybil-1.5's survival output is not calibrated here).

## 4. Inner layers saved for later work (no analysis here)
- For every scored exam and seed: the pooling layer's 1,152-d `hidden` vector (input of the survival head).
- For every exam, seed 0 only: from the backbone map (3 Atlas scales x 384 on a 32 x 32 x 64 grid): 512 finest-scale tokens at fixed pseudo-random positions (seeded by the series UID) with their grid positions, all 1,024 middle-scale tokens and all 16 coarsest-scale tokens (fp16). The selection uses no outcome.
- The RVE volumes stay on the cloud volume so that tokens of chosen regions (for example nodules) can be extracted later without new preprocessing.

## 5. Run (cloud; `cloud/s15_modal.py`)
- Test list split by participant (hash of the pid) into halves **A** (account armanfo) and **B** (account forghanishayan); the list has no outcome column. On each account: smoke (P1 check on that account), preparation (download + RAVE, 3 series in parallel per container), hooked scoring in chunks (seeds 0-2). Task budget `sybil15_test` (expected $20-25 in total; guard before every launch).
- **Stop rules:** P1 fails on an account; errors > 2% of an account's series; a seed without one row per series of its chunk; non-finite logits; the guard refuses.

## 6. Outputs
`results/s15/test/`: per-exam scores (seeds, ensemble, flags), `test_summary.json` (sections 2-3), report. Committed before interpretation.

## 7. Amendment A1 (1 Dec 2026, before any Sybil-1.5 test score exists; AI Studio reviews, Extra High: statistics chat and cloud-code chat)
- **Primary:** E1 (baseline screens, single scan, y1) is the **sole primary**; its reading uses its 95% interval. E2 and E3 become **key secondaries** with the same reading words; E2's words name the asymmetry ("the form (prior scans on years 1-2) ..."). E3 is a **complete-case** binary AUROC (baseline screens with y6 defined). 10,000 participant-bootstrap draws for E1-E3; two-sided bootstrap p with the +1 correction; no Holm (one primary).
- **Added value:** participant folds stratified by the participant's outcome; the interval of AUROC(combination) - AUROC(form) is stated as conditional on the fixed out-of-fold scores, without a p-value; the test of Sybil-1.5 given the form is a participant-clustered (sandwich) Wald test on all screens and the 1-df likelihood-ratio test on baseline screens (one exam per participant); a baseline y1 version is added.
- **Sybil v1:** reported both as mean member logit and as Sybil's calibrated s1/s6.
- **H7 analogue:** <= 2.5 mm exams; stretched = 0 < spacing/thickness <= 0.65 for both models on the same pairs; pairs with a missing ratio or (for the non-GE set) a missing maker are left out; b also in units of each model's SD.
- **Coverage and flags:** the >= 98% scored rule is checked per half (A, B); unscored exams and their cancers are reported; geometry flags are merged before unscored exams are dropped; the form's AUROC on all vs scored exams is reported.
- **Thick audit:** totals and baseline y6 AUROC added. **Six-year output:** ensemble and per-seed maxima of |year 6 - year 1|.
- **Cloud run:** both Hugging Face revisions pinned (Sybil-1.5 8822380c, backbone b9dfd833; refused otherwise); scoring offline with a private module cache per container; tokens written locally and copied after seed 0; token positions seeded by the series UID; shape and finiteness checks; one lock across all volume writes and commits in parallel preparation, atomic `prep.json`; chunks fixed by the list (not by what is prepared), a seed is skipped only if done for exactly the same keys; per-seed time capped by the time left in a 70-minute function.
- **A1, addition (same evening, still before any test score): inner-layer token layout, measured.** The two full maps saved by pilot run 062 were checked for exact equality: the 1152 x 32 x 32 x 64 map holds the finest scale (channels 0-383) on a **32 x 32 x 32** grid stored twice along the last axis, the middle scale (384-767) on **16 x 8 x 8**, and the coarsest (768-1151) on **4 x 2 x 2**. Section 4's tokens are taken on these grids: 512 finest tokens at UID-seeded positions out of 32,768, all 1,024 middle and all 16 coarsest tokens (earlier equal steps would have repeated some middle tokens and missed others). The job checks this layout on its first scan and stops if it does not hold. The smoke on each test account now runs the exact test path once on 2 scans of its own list (hooked wrapper offline, private module cache, tokens) and must match the authors' logits within 1e-4, with the right token shapes, before any paid chunk. Preparation stops starting new series after <= 35 min (pilot: <= 36 s per series; 45-min limit).
