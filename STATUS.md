**4 Dec 2026: LIDC test DONE (imgsae/exploratory/lung_s15/results/s15/lidc/LIDC_REPORT.md; about $3.74): at a reader-given point, Sybil-1.5 tokens hold much of the readers' ratings (far more than Sybil v1) and the size; beyond simple point measures the pre-registered gain is met only for ill-defined margin (+0.056, 3/3 seeds); nothing beyond the readers' outline measures; not yet automatic (finder finds nodules >= 20 mm reliably, small ones not). Next (needs the lead): A3 note, SAE, automatic-finder step.**

**3 Dec 2026 (late): B1 DONE (corrected Sybil-1.5 test rerun; TEST_PLAN.md section 8; results imgsae/exploratory/lung_s15/results/s15/test_b1/; about $15.4): lossless input clipped to the video range. Sybil-1.5 all-screen AUROC 0.946 (= authors' 0.945; step 2 0.878). E1 (sole primary, baseline, single scan): Sybil-1.5 0.958 vs form 0.925, +0.033 (-0.019 to +0.092): no clear difference. E2 all screens 0.946 vs 0.946. Sybil-1.5 better than Sybil v1 (E2 +0.030, +0.003 to +0.059); adds to the form (combination +0.034). Saved for SAE / automatic form: per scan 1,536 positions (finder top 1,024 + 512 random) x final + early-layer tokens, middle/coarse at 3 stages, HU maps; all 3 seeds; on the volumes (armanfo test_A, shforghani2002 test_B; about 117 GB; not downloaded). S1 orientation and S2 duplicates: same reading. AI Studio findings check done (caveats adopted). Report: imgsae/exploratory/lung_s15/results/s15/test_b1/B1_REPORT.md. Cost about $16.7. Next (needs the lead): A3 note, LIDC automatic-form test, SAE.**

**3 Dec 2026: FINE-MAP PILOT DONE (report imgsae/exploratory/lung_s15/results/s15/fine/FINE_REPORT.md; $0.81; dev only): Sybil-1.5's fine positions hold strong tumour information (AUROC 0.777 -> 0.952 over density/position/surroundings); a dev-trained finder on them puts its top position on the tumour in 85% of held-out scans (simple finders 14%, 0%); branch-1 attention does not point at the tumour in the real image (32.5% = chance). Post hoc: the authors' code re-orders the risk head's map (drops half of the fine positions) and their tumour-box/side training loss treats it as a plain grid; in that frame the attention follows the tumour (66%; side 94% vs 44%) -> very likely mis-registered supervision. Next (lead's go): B1 with the finder's top 256 + random 512 + all middle/coarse; A3 note to the authors (HU squeeze + position re-ordering).**

**3 Dec 2026: SYBIL-1.5 GAP EXPLAINED (A2, dev pilot, $1.07): the public tool's default video export (our ffmpeg) squeezes CT intensities (air about -771 HU); with lossless LZ4 input Sybil-1.5's dev AUROC rises 0.890 -> 0.948 (v1 0.984). Orientation (11% of scans stored bottom-to-top) mattered little here. The step 2 Sybil-1.5 test numbers used the squeezed input: a corrected test rerun (LZ4 primary, orientation sensitivity; dated amendment first) awaits the lead's OK (about $13-15). AI Studio: conditional GO with 4 free pre-flight checks. GitHub note to the authors (A3) still needs the lead's OK.**

**3 Dec 2026: STEP 3 DONE (report imgsae/exploratory/lung_p3/results/P3_REPORT.md): at LIDC nodules, a linear reader finds nothing meaningful in Sybil v1's tokens beyond simple size/density/position/outline measures (all 5 findings 'not shown'; best gain +0.010; ceiling for 4); tokens alone beat a generic video network. $4.86. Next (needs the lead's go): step 4 zone ablation (plan R2), or SAE (gated).**

**(history) 2 Dec 2026: STEP 3 RUNNING (lead: "go step 3"): does Sybil v1 encode the radiologists' findings at LIDC-IDRI nodules beyond size/density/position, a Kinetics r3d_18 and its own score? Plan imgsae/exploratory/lung_p3/STEP3_PLAN.md frozen 71cc3a2 after AI Studio reviews; smoke 074 passed (logits = X5 exactly); full run round 1 = run 075 (forghanishayan). Next: further rounds until all 883 series are done (--step count), download p3/feat, run p3_probes.py (about 45 min), commit output before reading, report. Task budget p3_lidc_probes $10.**

# Imaging SAE — status and handover

**Updated:** 2026-11-23 · **Phase:** Lung L2 **test done** (N4 to N6), exploratory X1, X3, X4, X5, X7, X8, X9, X10 done; **O2 plan frozen** (`docs/O2_PLAN.md`), runs from 1 December. First freeze: `c593005`. S3 is complete: all 7,336 dev exams + 998 z-fix + 500 kernel-pair series, 0 failures, S3 gate passed. · **Machine:** ASUS Vivobook Pro 16X (M7600QE), RTX 3050 Ti 4 GB (CUDA; held at 210 MHz by a faulty board power sensor, constant 752.67 W reading, diagnosed 7 Nov; not fixable in software. **Correction, 22 Nov:** this line said "a power setting")

**2 Dec 2026: STEP 2 DONE (report imgsae/exploratory/lung_s15/results/s15/test/TEST_REPORT.md): E1 no clear difference (Sybil-1.5 0.892 vs form 0.925, -0.033, -0.094 to +0.021); E2 the form (with prior scans) better; Sybil-1.5 adds a little (strong test, small AUROC gain); not better than Sybil v1 here; no positive slice-spacing shift (b -0.06 vs v1 +0.29). $13.48. Hidden vectors (all) and tokens (seed 0, on the two test accounts' volumes) saved for step 3 / SAE. Next: report to the lead; step 3 needs the lead's go.**

**1 Dec 2026 (night): STEP 2 RUNNING (history): Sybil-1.5 vs the frozen form on the NLST test split (`imgsae/exploratory/lung_s15/TEST_PLAN.md`, frozen `b64f679`, amendment A1 `9eeae2f` + addition `2ef21ef`, all before any test score).** Both AI Studio reviews (Extra High) "No blockers". Token layout measured on the pilot maps (finest 32x32x32, middle 16x8x8, coarsest 4x2x2) and fixed. Runs: smoke A (armanfo, run 063, $0.22) PASSED (P1 exact; test path = authors' logits, diff 0.0; tokens and hidden OK); smoke B (forghanishayan, run 064, $0.23) PASSED (same checks); prep DONE on both (A 3,322/3,325, B 3,389/3,390; 4 RAVE failures of one kind, a stray slice ~32 cm away; $7.28 for prep); scoring running (A run 071, B run 072; 4 L4 chunks each). The money guard correctly refused prep B once while the finished smoke container was still shutting down (nothing launched). Next: prep rounds until all series are prepared (`--step count`), then `--step score_test --nchunk 4 --backbone-rev b9dfd833a947744382d4f1bd73b5dd72fcb58b34` per account, collect, download `hooked/`, run `s15_test_analysis.py`, report. Task budget `sybil15_test` $30.

**1 Dec 2026 (evening): STEP 1 DONE: Sybil-1.5 pilot on 100 dev exams ($1.33 of $3; report `imgsae/exploratory/lung_s15/results/s15/pilot/PILOT_REPORT.md`).** Authors' check reproduced exactly; Sybil-1.5's preprocessing takes the true slice spacing and its score barely moves when an overlapping series is thinned (vs Sybil v1's -0.38); dev AUROC 0.89 vs v1 0.98 (exploratory warning); new: series with duplicate slice positions (2.5% of test) can be destroyed by its preprocessing (one became 2 slices); HU limited-range squeeze reproduces the authors' example; the 6 yearly outputs are one number; test split projected at $20-25. Next: step 2 plan (Sybil-1.5 vs the frozen form on the test split), committed and reviewed before any test scan; agy rationed (lead), AI Studio is the main reviewer.

**1 Dec 2026 (later): plan round 2 APPROVED by the lead; O2 PARKED (`docs/O2_PLAN.md` section 11; task budget $0); project cap $125; task `sybil15_pilot` $3; Modal secret `hf-read` on all three accounts. Working rule: brief before each step, Neon Extra High check of code and findings (agy for files), report after each step. Now: step 0 (free).**

**1 Dec 2026: DO NOT LAUNCH O2. The plan is being revised.** The lead questioned O2 (5,109 scans, 29 cancers, re-tests spacing only), asked to check Sybil-1.5 first (access granted), and wants the form as the core plus a look one layer deeper. Proposed new order (Neon A + B agree): park O2; free step 0; Sybil-1.5 dev pilot; Sybil-1.5 vs frozen form on the test split (plan first); LIDC layer3/layer4 probes; NLST dev zone ablation; NLST501 4-reader comparison. Read `docs/DECEMBER_PLAN_R2_2026-12-01.md`, then `docs/DECEMBER_BRIEFING_2026-12-01.md`. Waiting for the lead's decisions (section 5 of the plan file).

**December: start here (a new chat).** (Superseded on 1 Dec by the block above.) Work paused on 23 Nov; everything is committed and pushed (last result commit `5f9f0cb`).
1. Read this file, then `docs/O2_PLAN.md` sections 7 and 9 (amendment A1, item 4 = the launch steps).
2. From 1 December: check usage on all three Modal accounts first (`budget.py status --profile P --no-log`, December near $0); then the three smokes and the identity gate `o2_identity_smoke.py` (must print PASS); then `imgsae/exploratory/lung_l2/cloud/run_o2.cmd` (started by hand). Order: `o2_analysis.py` output committed before `--add-u3` and `o2_form.py`.
3. Early December: outreach to 3 groups (the lead sends the emails; partner kit v1.0 ready, MIT).
4. Optional, not planned, not started: Neon's CPU test that varies the thickness of the padding slab on purpose (free, about 1–2 h; would make Supplementary Figure S1 experimental). Needs a plan committed first and the lead's yes.
5. Ask Neon (read-only, `antigravity-cli-reviewer` memory) at each step, as the lead asked.

**Now (2026-11-23, later): TASK 2 (X11) DONE — AXIS 0 IS A PADDING AXIS. ALL SIX FIGURES DRAWN. NEXT: O2 FROM 1 DECEMBER (AS FROZEN), OUTREACH EARLY DECEMBER.**
- **X11 (exploratory, dev only, no outcome; `RESULTS_L2.md` 3j; output `ff52d5b`, committed before it was read):** shared axis 0 reads whether Sybil's 200-slice box holds a thick slab of Sybil's own padding (0 after normalisation, about −600 HU), through max pooling. It does not read the anatomical stretch. Evidence:
  - air padding keeps 14.6% of the z-fix shift;
  - mirrored anatomy removes 97%;
  - the stretch at equal filling gives 2%;
  - every second slice through **unmodified Sybil** reproduces the z-fix (1.003×);
  - on contiguous scans, air instead of Sybil's padding raises the 1-year logit by 0.245.
  - The test-confirmed results stand; the frozen name "z-geometry" is kept only when H6 is quoted.
  - Free follow-up check (`0c497f0`; finer post hoc bins `a9e0e83`): axis 0 against the padded slices in the box follows one curve, whatever the reason the slab is thin (groups agree within about 0.1 SD in 8-slice bins). 80% of ordinary contiguous NLST scans sit on the flat part; 1.5% have ≤ 48 padded slices. 18% of moderately overlapping dev scans sit on the steep part.
  - **Neon's second check (of my write-up)** found mixed measures and weights, an unsupported "three groups agree", missing limits and Figure 4 layout problems. All fixed (log 23 Nov).
- **Neon's review of X11** (`imgsae_data/gemini_review/gemini_x11_result.txt`): no bug that could create the pattern. It found three errors in my draft reading, all fixed in the text and Figure 4:
  - a logit compared on different exams;
  - "all four makers" said of the logit;
  - "air padding might fix Sybil" (the exam-level scatter stays).
- **Decisions:** no air-padding arm in O2 (29 one-year cancers cannot test discrimination; it would break the frozen hash table). The test split is not used again.
- **Figures:** Figure 4 complete: (a) test; (b) stretch dose; (c) padding variants, main rows then controls. The padding curve is Supplementary Figure S1. Figure 3: H6 title without "z-geometry". Gallery: `D:\Shayan\imgsae_data\figures\ALL_FIGURES.html` (F5).

**Earlier (2026-11-23): TASKS 1, 3, 4, 6 DONE; TASK 5 FIGURES 1, 2, 3, 5, 6 DRAWN (FIGURE 4 WAITS FOR X11); X11 RESUMED AFTER A LAPTOP SHUTDOWN. PARTNER KIT LICENCE: MIT (THE LEAD, 23 NOV).**
- **Laptop shutdown (23 Nov, about 05:11 local):** every finished step was already committed and pushed; only the X11 CPU scoring stopped, at 99 of 111 exams (each finished exam was saved, so nothing is lost); resumed 23 Nov (it skips finished exams).
- **Neon's reports** (cited in the log as `gemini_review/...`) were only in a temporary session folder; copied to `D:\Shayan\imgsae_data\gemini_review\` (outside git).
- **Task 4 (partner kit v1.0, `partner_kit/`):** Neon checked it four times; last verdict "ready to send once the licence is chosen". **Licence: MIT** (the lead: "MIT ok"), with the research-use statement. Self-test PASS. Outreach to 3 groups in early December (the lead sends).
- **Task 5 (figures, `imgsae/exploratory/lung_l2/results/figures/`; Figure 1 holds CT pixels and is in `D:\Shayan\imgsae_data\figures\`):** Neon's review of the drawn figures found Figure 1 drawn 2x too tall (fixed). Figure 3 not yet reviewed by Neon.
- **Task 6:** 6 references corrected after primary-source checks; guideline quotes verified word for word; TRIPOD+AI and CLAIM 2024 maps with gaps (`docs/CHECKLISTS_TRIPOD_AI_CLAIM.md`).

**Earlier (2026-11-22, evening): THE LEAD'S GO "YES DO ALL" — PAPER LED BY THE SLICE-SPACING MECHANISM; TASKS 1 TO 6 UNTIL DECEMBER, EACH WITH A GEMINI NEON ASSESSMENT.**
- **Task 1 done: O2 re-frozen (amendment A1, `5a08b67`, before any O2 scan is scored).** Two independent re-checks (`docs/REVIEW_O2.md`, Neon) found genuine bugs (an outcome-based row filter in the "outcome-free" analysis; no billing reconcile for `o2_unseen`) and an O2-H7x group that is mostly GE; fixed: H7x on pairs with no GE scan, outcome-free form table, stop rules and NaN guards, fallbacks, launch file `cloud/run_o2.cmd`, identity gate `o2_identity_smoke.py`, U3 safety, pre-stated secondaries (alarm changes by Lung-RADS category and nodule size; shuffle-controlled attention; nodules back in Sybil's box; axis-0 decomposition of every H7 stratum) and reporting order. Neon reviewed the amendment twice (found and I fixed three bugs of mine before the commit). Dev dry runs: the five unchanged family statistics identical.
- **Task 2 running (X11, plan `2a624b5`, CPU overnight):** stretch vs padding value vs padding amount vs reflect vs every-second-slice, and synthetic stretch 1.25–2.5× on four makers; 111 dev exams; outcome-free. Neon's point: axis 0 correlates +0.98 with "lung cut at the box edge" and +0.93 with the number of real slices, so X11 decides whether the mechanism is anatomical stretch or box filling.
- **Task 3 done (X12, metadata only; `RESULTS_L2.md` 3i):** strong overlap (ratio ≤ 0.65) in about 4–6% of public modern chest CT studies (NLST 9%); moderate overlap (0.65–0.85) in 12–19%; clustered by site; 3–5% of modern studies hold both an overlapping and a contiguous series. Neon found and I fixed coding errors in the first run's filters. Framing: a site-protocol- and series-selection-dependent failure mode, not a large fixed share of modern CT.
- **Journal (Neon, honest):** after December most realistic *Radiology: AI* or *European Radiology*; *npj Digital Medicine* a reach; *Lancet Digital Health* / *Radiology* need an outside modern cohort; preprint on medRxiv after O2 with same-day disclosure to Sybil's developers; a thoracic-radiologist co-author is the largest achievable boost.

**Earlier (2026-11-22, later): X10 DONE (PORTABLE 14-ITEM FORM, FROZEN FOR PARTNERS). OUTREACH: FIRST EMAILS IN EARLY DECEMBER TO 3 GROUPS (THE LEAD SENDS; NO DRAFTS NOW). THE LEAD HAS NO OWN HOSPITAL DATA (THE PROTOCOL DRAFT IS NOT USED).**
- **X10 (exploratory; `RESULTS_L2.md` 3h; plan `39f3f7a`, test output `c474463`; frozen file `results/x10/x10_portable_form_params.json`, SHA-256 `106da977…`):** fitted on train only. Test AUROC 1 year: P 0.914, Sybil 0.914 (no difference detected, ±0.04; full form 0.947; the 29 dropped items add +0.034 [+0.011, +0.060]); 6 years: P 0.735 vs Sybil 0.724 (19 items dropped). **Correction (22 Nov, Neon review):** "R" cuts match the radiologists' false-alarm share, not their sensitivity; part of Sybil's "fewer false alarms" comes from its score steps; P + call at 6 years has an NLST-only sign flip (not for partners); a coding sheet must go with the frozen file. At Lung-RADS ≥ 3's false alarms, 1 year: P 73, Sybil 69, Lung-RADS 68 of 86. Sybil adds +0.017 [−0.015, +0.048] to P.
- **GPU (22 Nov):** fault still present; even if fixed, one Sybil member needs 5.7 GB (card 4 GB), so no fast local GPU run; TF32 off gives cloud-equal results. Decision on O2 (CPU now or cloud 1 Dec) still open.

**Earlier (2026-11-22): TWO INDEPENDENT REVIEWS OF X8 (A FRESH CLAUDE AGENT; GEMINI 4 NEON VIA THE ANTIGRAVITY CLI, READ-ONLY); X9 DONE (CORRECTED RULES + MEASURES BEYOND AUROC).**
- **Reviews:** every number sent to the lead matches the files; Brock coefficients, Lung-RADS size cuts, commit order and frozen hashes are right. Errors found: Brock's −99 filler inside fitted models; Lung-RADS categories 1 and 2 pooled; 4X on the top nodule only; growth "unable to determine" coded stable; wording too strong in four places (6-year win over Brock; "harm replicates"; why the form wins; "adds nothing"). Log 22 Nov; corrections at the top of `RESULTS_L2.md` 3f.
- **X9 (exploratory, post hoc; `RESULTS_L2.md` 3g; plan `96453cc`, test output `4076a40`):** corrected rules change 17 test exams. 1 year: Sybil 0.914, Lung-RADS 0.879, Brock 0.905 (0.914 with a dev-fitted no-nodule level), form 0.947. 6 years: Sybil 0.724, Lung-RADS 0.639, Brock 0.658 / 0.705, form 0.742: Sybil beats Lung-RADS, not clearly Brock. Sybil adds to Lung-RADS +0.050 (1 year) and +0.064 (6 years). **At the same false alarms (about 10% of cancer-free exams), 1 year: form 77 of 86 cancers, Sybil 69, Lung-RADS 68.** At the radiologists' sensitivity Sybil raises about 20 fewer false alarms per 1,000 (52 fewer on baseline screens). PPV 3% to 14% and NPV > 99.6% for every score (1.3% prevalence). AUPRC 1 year: form 0.419, Sybil 0.320, Lung-RADS 0.160.
- **Local scoring, corrections:** the GPU limit is the hardware fault (above); pooled differs by 4.0e-5 (the S6 array rule was 1e-6, so a local O2 amendment needs its own tolerance); U3 adds about 65 GB; "$20 to 23 saved" means free Modal credits.

**Earlier (2026-11-21): X8 DONE (SYBIL AGAINST PUBLISHED RULES WE DID NOT FIT). O2 STILL WAITS (CLOUD FROM 1 DECEMBER, OR LOCAL IF THE LEAD AGREES).**
- **X8 (exploratory, post hoc; `RESULTS_L2.md` 3f; plan `06a8eef`, test output `c02538c`):** Lung-RADS and Brock rebuilt from the NLST records (no fitting; dev positive rates match Pinsky 2015). Test, 1 year: Sybil 0.914, Lung-RADS 0.880, Brock 0.906, form 0.947. 6 years: Sybil 0.724, Lung-RADS 0.638, Brock 0.658, form 0.742. Sybil adds to Lung-RADS (+0.061 at 1 year, +0.076 at 6 years, dev-fitted). So the form message is: Sybil adds nothing beyond the full record combined by a model fitted on NLST; it is not worse than the published rules, and better at 6 years. Harm: Sybil's dev cut matched to Lung-RADS's sensitivity catches 47 of 86 test cancers (Lung-RADS 68); at Lung-RADS's false-alarm level Sybil catches 69.
- **Local scoring check for O2 (21 Nov):** download from the IDC bucket to this PC 3.1 MB/s (one dev series); O2 U1 + U2 (577 GB) would take about 2 days of download. A local copy of the cloud software is installed in `D:\sybil_env` (outside the repository). CPU: 57 s per scan, scores equal to the cloud (logits within 3e-6); laptop GPU 126 s (4 GB too small, power cap). O2 on the CPU: about 6 to 7 days. Needs the lead's OK and a logged plan amendment first.

**Earlier (2026-11-20, evening): THE LEAD SAID "DO ALL". TEXT FIXED, X7 DONE, BUDGET SET, O2 PLAN FROZEN. NEXT: O2 RUNS FROM 1 DECEMBER.**
- Outside review read and checked: `docs/REVIEW_PLAN_CHOICE.md`, `docs/INDEPENDENT_AUDIT_R2.md`, `docs/LITERATURE_AND_PAPER_STRATEGY_R3.md` (literature: two claims too strong, all 40 references need an online check before citing). My five text errors corrected (H2 −0.366; dev denominator 924; L1 primaries A1/A2; NMF; the work-up sentence).
- **X7 (exploratory, post hoc; `RESULTS_L2.md` 3e):** the form result holds where the radiologist's record did not lead to the diagnosis (50 cancers not after a positive screen: Sybil 0.573, form 0.620), after IPCW, with calibrated decision curves and clustered intervals. **Sybil's dev-chosen cut catches 61 of 86 test cancers (radiologists 81; the form's dev cut 82 with 216 vs 364 false alarms per 1,000).** The z-fix moves attention toward the nodule (+9.8 points); every z-fix exam and 99.9% of ordinary scans are padded, so cropping does not explain the drop.
- **Money:** project cap $96 (was $72); task `o2_unseen` $24; project limits `armanfo` $39, `forghanishayan` $32. November month almost used up, so O2 waits for the December credits.
- **O2 (frozen, `docs/O2_PLAN.md`):** 4,298 stretched candidates + 811 partner scans of people Sybil never used; Holm over six (H1, H2, H3, H6, H7, H7 outside GE); form check descriptive. Recommended first: fresh-session re-check `docs/PROMPT_REVIEW_O2.md`.

**Earlier (2026-11-20): OUTSIDE REVIEW OF THE PLAN CHOICE REQUESTED.** Prompt: `docs/PROMPT_REVIEW_PLAN_CHOICE.md` (fresh AI session or a human reviewer; the reviewer writes `docs/REVIEW_PLAN_CHOICE.md`).
- **X3 (19 Nov, exploratory):** age, sex and smoking do not change the conclusion; like for like (Sybil + demographics vs findings + demographics) Sybil is never better (1 year −0.023 [−0.060, +0.010]). `RESULTS_L2.md` 3c.
- **X4 (20 Nov, code audit):** Sybil is the only checked open lung AI tool that takes z from the slice thickness (grt123, DSB 2nd place, MONAI, ITK, pylidc are correct). `lung_l2/results/x4_code_audit.md`.
- **X5 (20 Nov, exploratory external replication on LIDC-IDRI, 7 centres, 197 stretched scans):** H1 0.650, H2 −0.177 (weaker; GE-driven), H6 +0.395, axis-0 shift −2.76 SD (NLST −2.73). Cost $1.45 as billed. `RESULTS_L2.md` 3d.
- **Options under review:** O1 paper now; O2 December study on the NLST participants Sybil never used (z-fix replication on 4,295 exams, a false-alarm measure, H7 on 823 changed pairs incl. 74 without GE; a small "form" test possible but weak: 29 to 34 cancers); O3 LIDC "form-like" test (needs TCIA access); O4 telling Sybil's authors; O5 preprint first; O6 one paper or two.
- **Money:** project $67.81 of $72 ($4.19 left); task `lung_l2_audit` $42.42 of $45. O2 needs the lead's OK to raise the cap (about $18 to $21; $25 to $29 with the "form" sample).
- Not possible: DLCS (declined, US data rule); TCIA website (blocked from this PC, not worked around); reader study (no radiologists).

**Earlier (2026-11-18, morning UTC; Opus 5.5, unattended overnight on the lead's go): TEST DONE. 5 OF 6 FROZEN HYPOTHESES CONFIRMED ON TEST; H3 FAILED.**
- Results: `imgsae/exploratory/lung_l2/RESULTS_L2.md`; frozen output `lung_l2/results/s6/s6_test.json`, run once, committed before reading (`1c93259`).
- H1 0.657 [0.620, 0.695] ✓; H2 −0.366 [−0.411, −0.320] ✓ (corrected 20 Nov from −0.367); **H3 0.045 [0.029, 0.063] ✗ (null 0.05)**; H4 0.018 [0.008, 0.030] ✓; H6 +0.407 [0.401, 0.411] ✓ (the shared z-geometry axis carries the whole z-fix drop: −0.366 → +0.040 with it off); H7 +0.311 [0.185, 0.435] ✓ (real follow-up; with axis 0 off −0.046; **121 of 134 changed pairs involve GE**).
- Secondary: dev flattered Sybil. On test, AUROC 1 year: Sybil 0.914 against the recorded-findings form 0.947; Sybil adds nothing to form + image measures (−0.004 [−0.029, +0.020]). No harm shown (9 stretched 1-year cancers; 7 of 9 caught by both runs).
- Extraction (N4): 7,215 rows + 759 z-fix variants on `armanfo` and `forghanishayan`, 0 errors; gate passed (G2b/G2c on 7,974 files; identity with L1 5,412 of 5,412 within 1e-4). Cost $19.27 after the billing reconcile (measured $17.63; allowed $22.30); task $40.97 of $45, project $66.36 of $72.
- **X1 (exploratory, 18 Nov, plan committed before running):** Sybil does not beat or add to the radiologists' structured findings, also without their final call (1 year: Sybil 0.914, findings only 0.938; 6 years: 0.724 vs 0.747; no net benefit); it does beat the call alone (+0.13 to +0.16) and nodule size; its dev rule-out cut lost 22 of 81 cancers on test. `RESULTS_L2.md` section 3b.
- Next (lead): read the results; choose the journal; clinical co-author; optional outside dataset (N9a). Next (agent): figures, manuscript draft, checklists (N7, N8).

**Earlier (2026-11-17, late evening): N2 AND N3 DONE. The lead's OK for the freeze `c3578c3` and for S6 is in the log. Next: N4, the test extraction (cloud, about $19 to $21).**
- N2 (commit `29096f9`, a fresh Opus 5.5 session that did not do step R): **approve with changes.** 39 of 39 hashes match; all dev reruns byte-identical; H1 to H4 equal the first freeze; H6 and H7 equal step R. Note: `docs/REVIEW_S5_L2.md`, last section.
- N3 (lead, 17 Nov): "OK for the freeze c3578c3 and for S6, with the six hypotheses H1, H2, H3, H4, H6, H7 (Holm over six; H7 “partly seen”; H5 and H5′ secondary), and OK for the four run rules as log rules (no new freeze)."
- **Four run rules bind S6** (full text: `docs/EXECUTION_LOG.md`, entry "step N3 done"): (1) NaN guard: no missing input values before the analysis, else stop and ask; a non-finite estimate or p = "not evaluated"; (2) the frozen analysis first and committed, the attention script after; (3) input checks before and after N5 (hash table untouched since `c3578c3`, form hash `b4cba3aa…`, ℓ̄_1 rebuild ≤ 5e-3); (4) fixed wording for H6 and H7.
- Test data still not opened. No cloud command. No money spent. N4 starts only on the lead's separate go (it spends money).

**Earlier (2026-11-17, evening; executor Opus 5.5): SECOND FREEZE DONE, commit `c3578c3`. STOPPED for the re-check (N2) and the lead's OK (N3).**
- Step F: all step R scripts behind H6 and H7 rerun on dev: **0 differences**; code read as an outsider: no error (one edge case of H7: 8 exams with a recorded ratio of 0 count as stretched; dev b +0.246 as coded, +0.227 if not; frozen as a secondary number); the 11 shared axes frozen in `imgsae/exploratory/lung_l2/results/s5/frozen_axes_pooled.npz`.
- H5′ reproduced (−0.0566) but **failed its random-choice test** (59.7% of random sets of 6 families pass). The lead chose: H5′ to the secondary list.
- **Family: six hypotheses, H1, H2, H3, H4, H6, H7 (Holm over six).** H7 labelled "partly seen". Dev as if test: H1 to H4 identical to the first freeze; H6 +0.408 and H7 +0.246 equal step R. Harm estimates and the attention check pre-stated as secondary. S6 run plan on `armanfo` (smoke, T1, T4; about $8.1 with reserve) and `forghanishayan` (identity, T2, T3; about $13.2).
- Test-list script `s6_manifest_test.py` written and checked on dev only (byte-identical to `manifest_dev.csv`); not run on test.
- **Next:** N2, a fresh session that did not do step R, with `docs/PROMPT_REVIEW_S5b.md`; then N3, the lead's "OK for the freeze `c3578c3` and for S6". Test split closed; no cloud command; no money spent.

**Latest (2026-11-17, night):** money decision: the lead frees all accounts; `forghanishayan` added to the ledger (project limit $20), `armanfo` limit raised to $27. The test run (S6) can run in November (about 21 to 24 Nov) after the new freeze (Opus), the fresh re-check and the lead's OK.

**Latest (2026-11-17, evening):** step R2 done (dev only, free): real repeated screening shows the slice-spacing effect without any intervention (score jump +0.25 when a person's yearly scan changes reconstruction, beyond the form; gone with the z-geometry axis switched off; candidate H7). No harm signal through false alarms or misses (harm not testable: about 12 stretched 1-year cancers in test). 3 of 5 members: only weak extra technical axes. The Opus prompt `docs/HANDOVER_PROMPT_L2_N1.md` now holds H6 and H7 as defaults (seven hypotheses).

**Latest (2026-11-17):** step R done by the reviewer session on the lead's instruction (dev only, free): the SAE is not rescued and layer `h` holds only about 3 shared directions, but layer `pooled` has 11 axes shared by all five members; the z-geometry axis is proven by intervention (z-fix moves it 2.74 SD) and carries the whole average z-fix drop of the score (-0.326 -> +0.08 when switched off, AUROC unchanged). Report: `imgsae/exploratory/lung_l2/RESULTS_R_dev.md`. Candidate hypothesis H6 passes gate 9.8 and the random-choice test. **Next:** the executor (Opus 5.5 xhigh) with `docs/HANDOVER_PROMPT_L2_N1.md` (check step R, freeze the axes, new freeze N1, then stop). The lead chooses six hypotheses (recommended) or five when pasting. A few slow SAE runs of step R were still running when this was written; they cannot change the result.

**Latest (2026-11-16, evening):** the S5 review is done: `docs/REVIEW_S5_L2.md`, verdict **approve with changes** (H1 to H4 approved; H5 not approved as frozen; proposal H5′). The whole project in simple words and the step-by-step plan from here are in **`docs/PROJECT_GUIDE.md`** (read its parts 7 to 9 before any work). **N0 done (lead, 16 Nov): H5 → H5′, new freeze OK, S6 in December OK.** **Next: the executor (Opus 5.5, xhigh) with `docs/HANDOVER_PROMPT_L2_N1.md`: step NF (more feature work on dev, amendment A6, free, until 26 Nov) and step N1 (the new freeze), then stop for the re-check and the lead's OK.** The test split is still closed.

**Now (2026-11-16, execution of `docs/PLAN_L2_NEXT_v1.md` by Opus 5.5):**
- Step 0 and P1 to P3 done. P1: the guard knows two accounts (per-account caps, $17 limit for this project on `armanfo`, atomic ledger, no-log status, app check). P2: smoke and identity on `armanfo` equal to the main account (max difference 0.0). P3: D2, D3, D4 on `armanfo` (one Modal preemption stopped the first driver by its 80-minute rule; restarted; no data lost); merged into `imgsae_data/lung_l2_vol/l2` (no overwrite); `results/s3_checks_all.json`.
- P4a done: S4 code fixed at commit `a536192` before any full-dev run (synthetic test 50/50; a pandas-3 bug that dropped scanner maker and model was found and fixed).
- P4b done: `imgsae/exploratory/lung_l2/RESULTS_S4_dev.md`. Check P1 passed; raw units is the only valid arm (the SAE fails V1 and V3); z-fix moves Sybil's score clearly, the kernel hardly; U1a and U3 fail gate 9.8; gate 9.8 holds → S5. K = 128 check finished (dev only): raw units again the only valid arm (the SAE fails V1 and V4 there).
- **P5 done, STOPPED for the lead's OK:** `imgsae/exploratory/lung_l2/HYPOTHESES_L2.md` (5 hypotheses: H1 to H3 z-fix, H4 kernel flag robustness, H5 technical-named features; Holm), frozen files `lung_l2/results/s5/`, frozen analysis `lung_l2/s6_frozen_analysis.py` (dev as if test reproduces S4 exactly). Final freeze commit `c593005`. Next: the external reviewer (`docs/REVIEWER_BRIEF_L2.md`), then the lead's OK, then P6 (test, December, main account).
- Money (billing reconciled): task `lung_l2_audit` $21.70 of $45; project $47.09 of $72; `armanfo` this project $14.03 of $17.00 (month $15.69 of $29.50); `shforghani2002` $28.17 of $29.00. S3 total $19.75 of $22.00. No open run. No cloud volume deleted.
- Next: the external reviewer's note → the lead's OK on `HYPOTHESES_L2.md` → P6 (test, December, `shforghani2002`). Test data stay closed.

**Next (2026-11-15):** plan `docs/PLAN_L2_NEXT_v1.md` is reviewed by Fable 5.2: approve with edits (`docs/REVIEW_PLAN_L2_NEXT_v1.md`, 15 edits, 3 questions for the lead with defaults). It waits for the lead's OK; then a fresh Opus 5.5 session executes P1 to P5 with the prompt `docs/HANDOVER_PROMPT_L2_EXEC.md` (version 2; pasting it gives the OK). The lead decided to use account `armanfo` (cap $29.50) for S3 D2 to D4 now, under proposed amendment A4.

**Progress report for the lead (2026-11-15):** `docs/PROGRESS_REPORT_L2_2026-11-15.md` (steps, findings so far, money, why we wait, plan, decisions needed). The December task `imgsae_l2_dec` is not created yet (checked 2026-11-15).

**Now (2026-11-15):** spend task $7.67 of $45 (Modal billing reconciled; preemption restarts are billed); month $28.17 of $29. December driver ready (`imgsae/exploratory/lung_l2/cloud/run_dec.cmd`); its scheduled task is created by the lead with `schedule_dec.ps1` (the permission system blocked me from creating unattended future spending). Next: D2 + D3 + D4 (≈ $14.5) from 1 December, then S4 on the PC.

**Now (2026-11-13, S2):** protocol approved; S1 dev manifest done (7,336 exams); pilot of 300 dev series done ($1.96 spent of $45; month $22.54 of $29). All recomputation and determinism checks passed. G2e (air HU check) and G2f (z-stretch check) failed as written; diagnosis in `docs/EXECUTION_LOG.md` and `imgsae/exploratory/lung_l2/results/s2_diagnose.json`. The z-stretch is real and cuts the lungs in 26 of 27 series at 2× stretch; correcting it moves Sybil's logit by about half the between-exam spread. Next: the lead's decision on the two checks, then D1 in November as the monthly budget allows.

**Now (2026-11-13, S0 done): protocol `docs/LUNG_L2_PROTOCOL.md` written; stopped for the lead's OK (Part A).**
- Series rule for dev exams built from metadata only: reproduces the split file's test series in 98.7% of exams (gate 90% passed); dev 7,336 exams.
- New technical point: Sybil places slices at the slice thickness, not the true spacing; 44% of series are stretched along z (up to 2×). Added as a cheap `zfix` sub-study, to be confirmed in the pilot.
- Literature: *Auditing Sybil* (synthetic nodules, LUNA25) and Simon 2025 (kernel pairs, AUROC only) overlap partly; nobody has decomposed Sybil against real outcomes, the form and technical factors. No second screening dataset is fully open (Duke DLCS restricted; P-ELCAP by request).
- Budget: `project_cap_usd` 72 and task `lung_l2_audit` $45 added (approved); month usage $21.07 of $29. Nothing spent in S0.
- Next after the lead's OK: S1 dev manifest, S2 pilot (≈ $1.2), S3 dev extraction (≈ $20), S4 analysis.

**Before (2026-11-13): restart proposed as a feature-level audit of Sybil ("Lung L2").** Plan: `docs/PLAN_SYBIL_AUDIT_v1.md`. Hand-over prompt for the executing session: `docs/HANDOVER_PROMPT_SYBIL_AUDIT.md`.
- **Lead's direction (2026-11-13):** no two-cancer paper. In this project, open the model: why it is right, why it is wrong, and whether its features can be used.
- **Next step:** S0 of the plan (free): read the competing audit, write `docs/LUNG_L2_PROTOCOL.md`, stop for the lead's OK. Nothing is approved to spend until the lead gives the budget.
- **Why Sybil:** same accuracy as the radiologist's form, but the form explains only 15% to 19% of Sybil's score; the score is stable within a person (r = 0.61 one year apart); the two make mostly different false alarms. Exploratory numbers, in `imgsae/exploratory/lung_l1/posthoc/`.
- **Rule from now on:** no test activation and no new outcome analysis of the existing test scores before the hypotheses are frozen.
- **Budget facts (before the S0 change):** the guard's all-time project check had $3.61 left ($25.39 of $29 used). Modal's monthly usage on account `shforghani2002` was $21.12. No open runs.

**Before (2026-11-12): lung re-checked at no cost, then the paired test L1.** Results in `imgsae/exploratory/lung_l0/RESULTS_L0.md` and `imgsae/exploratory/lung_l1/RESULTS_L1.md`.
- **Sybil's split is published** (branch `train` of its repository), so lung was not blocked as the feasibility scan said.
- **No gap over the doctor in lung (L0, unpaired).** On Sybil's test participants, a logistic regression on the NLST radiologists' recorded findings scores 0.93 for cancer within one year and 0.75 within six years. Sybil's published figures are 0.93 and 0.75.
- **Clean lung test data:** Sybil's test split only (2,347 participants, 154 with cancer). The 11,432 CT-arm participants outside Sybil's splits hold 34 cancers.
- **Lung L1 done (paired test, approved by the lead with a $15 cap, run by a lower-cost agent).**
  - Scored: all 2,279 baseline series and 3,133 of 4,436 follow-up series of Sybil's test split. All gates passed.
  - One year, baseline: Sybil 0.927, recorded findings 0.929, difference −0.003 [−0.063, +0.058].
  - Six years, baseline: Sybil 0.724, recorded findings 0.745, difference −0.021 [−0.073, +0.034].
  - Verdict by the fixed rules: no evidence that Sybil carries information beyond the recorded findings. The findings add to Sybil at 2 and 6 years. A small gain from Sybil at one year is not excluded (+0.026, lower bound −0.004).
- **Spend:** lung L1 $12.53 of its $15 cap. The L1 volume is deleted.
**Before (2026-11-11): PAUSED by the lead's decision.** The plain-language summary is `docs/PAUSE_NOTE_2026-11-11.md`.
- **The lead's own cancer model** (SegResNet, trained on PI-CAI folds 0-2) on held-out folds 3 + 4, 357 biopsied PI-RADS ≥ 3 men:
  - +0.022 AUROC over PI-RADS + PSAD + age (p 0.0002);
  - +0.021 after the lesion's ADC, DWI and size;
  - unstable between folds.
  - On UCLA (the lead's earlier work) such PI-CAI models fall to about 0.66, below radiologists.
  - Too small to justify training a model for SAE discovery.
- **Feasibility scan** (`docs/FEASIBILITY_SCAN_breast_lung.md`):
  - lung (Sybil/NLST) blocked: unpublished training split; weak beyond-nodule signal;
  - breast (Mirai/EMBED) is the best fit, pending whether the lead's institution can sign the EMBED data agreement.
- **Kept:** all code (tested); the verified PI-CAI copy with its sealed half unopened; the 555 sealed CT scans unused.
- **Spend:** Modal total $12.86 (CT 7.74, MRI 5.12). No open runs.

**Before (2026-11-10):** **Prostate MRI M1 gate FAILED; stopped per the protocol.** Results in
`imgsae/mri/RESULTS_M1.md`.
- **Gate (nested CV):** Δ vs the intensity reference R = −0.022 [−0.038, −0.007] (needed ≥ +0.03); Δ vs the untrained network
  −0.005 (needed ≥ +0.05). Same on verified studies.
- **AUROC by arm:** R 0.912; MRI-CORE B 0.909; untrained 0.894; SAM 0.879–0.894; ProFound 0.882.
- **Post hoc checks:**
  - the mapping is correct (no bug);
  - MRI-CORE A with strong regularisation is +0.014 over R;
  - R + MRI-CORE is +0.013 over R + untrained.
  - So MRI-CORE has a small extra signal (about 0.01), under half the margin.
- **Patient level, biopsy cohort:** 0.66 for both MRI-CORE and R, below PI-RADS alone (0.72).
- **Recommendation:** stop the frozen-encoder SAE line (no M2). Optional next step, a no-cost laptop feasibility check of the hard
  clinical question (csPCa within PI-RADS ≥ 3); it needs a new protocol.
- **MRI Modal spend:** $5.12 (fetch 0.37, prep 0.30, encode 4.45 of the 5.00 cap). No run is open.

**Earlier: M0 DONE** (results `imgsae/mri/RESULTS_M0.md`).
- **Data:** split 738/738 patients; fetch MD5-checked (26.9 GB); dev prep 754/754; 1 study excluded by the label-blind QC (11050_1001070,
  README-documented faulty gland mask); 753 dev studies used, 212 positive.
- **Decisions:**
  - ADC units ok;
  - **token size 4 mm**;
  - **outline difference material** (RUMC Pooch25/resampled volume ratio 0.60): cross-centre token results are annotation-dependent,
    and the clinical claim rests on patient-level M3.
- **Encoders, all usable after the fixes:**
  - MRI-CORE runs as its trained DINOv2 ViT-B/16 (the repo loader would use a random neck and drop the position embedding);
  - ProFound-alpha is the ConvNeXt variant (stage 0, 4 mm);
  - SAM via the official loader; untrained null.
- M0 spend $1.10; the user approved M1 after reviewing M0.

**Earlier (2026-11-10):** CT confirmation STOPPED by the user's decision (goal = a clinical finding, not a methods result).
- **Plan revision 2 (2026-11-10)**, after the colleague review (`docs/REVIEW_PLAN_PROSTATE_MRI_v1.md`, R1–R6, all facts recomputed:
  `docs/RESPONSE_REVIEW_PLAN_PROSTATE_MRI_v1.md`).
  - Primary clinical population is now the biopsy cohort (verified, PI-RADS ≥ 3: 884 studies, 467 without csPCa).
  - Equal-capacity scores against intensity and texture controls; PSAD recomputed for every study; token size by a lesion-recall rule;
    within-centre results.
  - **Revision 3 (2026-11-10): encoders changed.** The user asked why a natural-image model, and Meta rejected the DINOv3 request.
    - ProFound (prostate MRI; saw PI-CAI images, no labels; disclosure + external test) and MRI-CORE (Duke MRI only) are the main
      candidates; SAM ViT-B is the comparison.
    - Two-level leak rule; common token grid; gland-only storage. No Hugging Face token needed.
    - Also adopts the colleague's second review (`docs/REVIEW2_PLAN_PROSTATE_MRI_v1.md`; reply `docs/RESPONSE_REVIEW2_PLAN_PROSTATE_MRI_v1.md`):
      - Q1: the outline source (Pooch25 / resampled) is tied to centre, so the sources are compared within RUMC, with a per-source
        token-size rule and a materiality rule;
      - Q2: zone enters R; gland and zone QC uses the agreement of two AI masks, label-blind.
  - **Revision 4 (2026-11-10)** adopts the third review (`docs/REVIEW3_PLAN_PROSTATE_MRI_v1.md`; reply
    `docs/RESPONSE_REVIEW3_PLAN_PROSTATE_MRI_v1.md`):
    - T1: rule S prefers an unexposed encoder (ProFound only if ≥ 0.02 better with CI > 0);
    - T2: one intensity rule (fixed ADC window; per-study percentiles for T2W and HBV; per-slice min–max as sensitivity only);
    - T3: nested cross-validation for the M1 gate.
    - Still waiting for the user's OK and the M0–M1 budget ($6.60).
  - Waiting for the user's OK on revision 3 and the M0–M1 budget.
- **Plan:** `docs/PLAN_PROSTATE_MRI_v1.md` (DRAFT; branch `prostate-mri-plan`). Stages:
  - M0 setup: fresh PI-CAI download, split, QC;
  - M1 "does the model know cancer?" gate;
  - M2 features; M3 clinical value; M4 readers; M5 sealed confirmation.
- Budgets asked for M0–M1: $6.60 in caps (expected about $4): mri_fetch $0.80, mri_prep $0.80, mri_m1_encode $5.00.
- **PI-CAI data:** fresh download from Zenodo + `picai_labels` (user's rule: any doubt → fresh). The Modal volume `picai-dataset-vol` (another
  project) is NOT used: it holds processed images (t2_norm, adc_norm, no HBV, ai_heatmap). It was inspected read-only, by file names only.
- **CT:** the 555 TotalSegmentator scans stay sealed. They have no tumour masks, only a scan-level "tumor" tag (136 of 555, mixed sites).
  CT protocol revision 2 is archived unregistered on branch `protocol-v2-review`. Stage 1a is kept as method evidence.

**State in one line (history):** Phase 1 DONE (verdict **NO-GO**, memo `docs/DECISION_MEMO_P1.md`). Exploratory checks done (`imgsae/exploratory/p1_checks/README.md`): NO-GO stands.
**Stage 1a (2026-11-10):** DONE, gate G1 PASSED, both post-G1 fixes done. Protocol `docs/STAGE1A_PROTOCOL.md` (colleague review of plan v2, adopted with amendments; G1 fixed before running). Results `imgsae/exploratory/v2_ct/RESULTS_S1A.md`.
- G1-cal pass: the supervised reference (oracle) covers 21.7 of 32 concepts at C(0.7).
- G1-main pass: SAE consensus beats the best equally tuned baseline (k-means / ICA) by +0.22 / +0.30 / +0.24 (mean +0.25); it reaches 86–94% of the oracle.
  **Correction (colleague review, 2026-11-10):** this is inflated. The consensus (~400 features) escapes the 425-feature subsampling.
  Like for like (single SAE vs best single baseline), the gain is +0.090 / +0.122 / +0.100 (mean +0.104), and G1 still passes.
- Flags: the physics-feature SAE comes close on organ concepts; no SAE advantage on vertebral level at k = 1.
- **Post-G1 checks done (2026-11-10, user: "do the two fixes"; sensitivity only, G1 stands; RESULTS_S1A.md checks 1–2, EXECUTION_LOG):**
  - Physics-feature SAE consensus 0.35 / 0.34 / 0.35; CT-FM consensus beats it by +0.18 / +0.25 / +0.19 (≥ 0.05 in every rep).
  - Nonnegative DL (deviation M7): 0.063 / 0.046 / 0.038, still far below k-means / ICA; G1-main unchanged. A label-free check shows the
    two halves' dictionaries agree but the OMP codes don't: the instability is in the coding step.
- Open: Q1 (keep "beyond physics" in the gates / headline?) and the freeze decision. Code `imgsae/exploratory/v2_ct/`; Modal task v2s1a_sae $6.06 of $7.
- **CT confirmation protocol, revision 2 (2026-11-10): ARCHIVED, stopped by the user before registration** (branch `protocol-v2-review`):
  `docs/SAE_PROTOCOL_v2.md` (DRAFT, not registered, nothing run). It adopts the colleague's review `docs/REVIEW_PROTOCOL_v2.md` with
  refinements; the reply is `docs/RESPONSE_REVIEW_PROTOCOL_v2.md`.
  - Family {H2, H3, H1}, m = 3: H2 single SAE vs best single baseline (dev +0.104); H3 consensus non-inferior at all features + R1;
    H1 0.5 < theta < 0.75. H2b and H5 descriptive (D1, D2 decided).
  - Open in its §0: D3 (CPU baselines on the laptop), D4 (20 perturbed scans), D5 (Modal budgets: caps $22.00, expected ~$15.7; the
    ledger's all-time $29 check leaves ~$5.5), D6 (null SAE), D7 (Zenodo), D8 (dev-only consensus check for k-means and ICA).
  - Then: engineering E1–E6, dev checks C1–C6, freeze, register, run once (step 3).
- Earlier: Phase 1b Stage A DONE (`imgsae/exploratory/p1b_sanity/RESULTS.md`); plan v2 review packet `docs/SAE_v2_REVIEW_PACKET.md` (PR #1).

## Check progress
```
cd D:\Shayan\imgsae
powershell -File scripts\run_phase1.ps1 -Status        # running? last log lines, GPU state
Get-Content logs\p1_encode_dev.log -Tail 5            # per-scan encode progress (n/150)
```
Finished when `logs\phase1.log` ends with `PHASE1 DONE` (memo: `docs\DECISION_MEMO_P1.md`) or a `STOP ...` line.
If the laptop crashes or restarts: run `powershell -File scripts\run_phase1.ps1` again; it resumes (finished scans and steps are kept).
Keep the charger in and the lid open while it runs.

## Where things are
| What | Path |
|---|---|
| Plan (final, unchanged) | `docs/IMAGING_SAE_LEAN_v1.md` |
| Protocol draft (Phase 2 registration) | `docs/PROTOCOL_lean_DRAFT.md` |
| Deviation / execution log (all changes, decisions, measurements) | `docs/EXECUTION_LOG.md` |
| How to run Phase 1 | `imgsae/RUNBOOK.md` |
| Code | `imgsae/` (venv `imgsae/.venv`, versions `imgsae/requirements-lock.txt`) |
| Data: 150 dev scans, verified | `imgsae_data/totalseg/` |
| Phase 1 results | `imgsae/data/p1/`, memo `docs/DECISION_MEMO_P1.md` |
| Mac-era logs | `imgsae/logs/mac_m5/` |
| Mac leftovers, safe to delete | `_trash/` |

## Phase 1 checklist (day plan D1–D7)
- [x] Plan, code, Mac logs reviewed; folders organised; subject lists verified (SHA256)
- [x] Code ported MPS → CUDA; analysis logic untouched
- [x] Environment: Python 3.11, torch 2.10 + CUDA 12.6; NVIDIA driver 621.14
- [x] D1 data: 150/150 dev scans, 17,700 files, CRC-verified
- [x] D1 unit tests 16/16; smoke test SMOKE OK
- [x] D1 equivalence test — skipped by user decision (Mac pass 10/10), logged
- [x] D2 gate E — PASS on 5 scans at 1.0 mm (tiles 192/48): ≤ 198 s/scan, 3.4 GB, parity 1.000, seam ≥ 0.991; projected 13.8 h → 1.0 mm
- [x] D2–D3 encode 150 scans + null encoder — done 2026-11-08 01:53 (~9.8 h)
- [x] D3 assemble, probes — **gate S FAIL** (32 gated ≥ 15 ok; 0 beyond-HU < 3)
- [x] D5–D6 perturbation re-encodes (20 scans × 3) — done
- [x] D4–D5 SAEs + baselines (J = 3), ladder, θ — done (151 min)
- [x] D7 decision memo — **NO-GO**

## Known issues
1. GPU power-sensor hardware fault (reads 752.67 W constantly) → GPU held at 210 MHz. Costs time only; results verified correct (GPU = CPU, cosine 1.000).
   Needs ASUS repair; not needed for Phase 1. Health check: `imgsae\.venv\Scripts\python imgsae\scripts\gpu_check.py`.
2. Laptop logged an unexpected shutdown (2026-11-06) and a GPU reset (2026-11-07). The run is resumable if it happens again.
3. `sae-groundtruth` not on this machine; re-run `tests\test_equivalence.py` if it is ever copied to `D:\Shayan\sae-groundtruth\`.
4. Exploratory post-hoc checks (chimera rule, position, esophagus): `imgsae/exploratory/p1_checks/README.md`. They do not change the verdict.
