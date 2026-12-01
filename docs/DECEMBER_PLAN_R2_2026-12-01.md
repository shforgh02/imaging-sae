# December plan, round 2 (1 Dec 2026): after the lead's challenge

Nothing was launched and nothing was spent. This file records the lead's challenge, the facts checked today, the discussion with Gemini 4 Neon (two personas, two rounds, Extra High), and the plan that came out of it. It replaces the step order of `DECEMBER_BRIEFING_2026-12-01.md` Part 5. It does not change any frozen result.

## 0. The lead's words
"so we are running near 11000 scan with only 30 cancer? to just see if the change in that z slice is there still or not? dont you think before that we should at least check the new version? if the new version is fix the whole bug problem of spcainf is bulshit? the new version just fix it! i dont think the intersing part of our project is spacing, its form i think. also now can we rerun, cant we run some cancer and some normal (cheep) and this time save a past layer and test sae there? we see in the 1500 feature layer the was only 11 axis right? and only one ponint cancer or not, but how we go another layer deep? see can it show the rad finding? talk and reaon with gemnini, find best effienct way!" Later: "in ai studio use xhgih not high!"

## 1. Short answer
| Lead's point | Answer |
|---|---|
| O2 = 11,000 scans for 30 cancers | O2 scores 5,109 scans (4,298 stretched + 811 partners) of the 11,226-person pool; 29 one-year cancers. It mainly re-tests the spacing effect. **Agree: park O2** (both Neon personas say drop it). |
| Check the new version first | **Agree.** Sybil-1.5 pilot first ($1-3), then Sybil-1.5 against the frozen form on the NLST test split with a plan committed first ($10-30). |
| If 1.5 fixes the bug, spacing is worthless | **Partly agree.** Spacing stops being the headline. It stays as one section: Sybil v1 is the public, widely used model (external studies run it); the 1.5 repository still ships the old loader; and 1.5 must be tested, not assumed. |
| The form is the interesting part | **Agree.** The form becomes the core. New: a free 4-radiologist comparator on Sybil's own test split (LIDC-annot-NLST501, section 2). |
| Save an earlier layer, test an SAE | **Yes to the earlier layer, not an SAE first.** Save Sybil's layer3/layer4 maps; test with linear probes against strict baselines whether Sybil encodes the radiologists' findings. An SAE only behind a gate (both personas: probably cut). |
| "1,536 layer: 11 axes, one cancer dial" | Correct in substance: 11 shared axes in `pooled` (mostly technical, axis 0 = padding); in `h`, 56 replicated unit families, 34 named "nodule findings", all tracking one risk dial. The deeper map (512 x 25 x 16 x 16) was never saved. |

## 2. Facts checked today
| Fact | How checked |
|---|---|
| O2 = 4,298 + 811 = 5,109 scans, 29 one-year cancers | `docs/O2_PLAN.md` |
| Sybil v1 map before pooling: 512 x 25 x 16 x 16 per member; our job saves only `pooled` (1,536), `h` (512), hazards, logits, attention | `docs/LUNG_L2_PROTOCOL.md` line 31 and 80; `cloud/l2_sybil_modal.py` lines 108-176 |
| Sybil v1 encoder = `torchvision.models.video.r3d_18(pretrained=True)` (Kinetics-400 start) | `sybil/models/sybil.py` line 15 (installed package) |
| Known factors explain 31% of Sybil's 1-year logit on dev (CV R² 0.307) | `RESULTS_S4_dev.md` |
| Sybil-1.5 on Hugging Face: 3 checkpoints (`seed0`, `seed1`, `seed2`, `epoch=2.ckpt`, 968 MB each, pickle), plus `rve-example`; 2.91 GB; licence ECL-2.0; the card does not say how seeds are combined; NLST 1-year AUROC 0.945 (Sybil 0.915), C-index 0.775 (0.745) | Model page and file list, read in Chrome (the lead has access) |
| "Auditing Sybil" (Sobieski et al., arXiv 2602.02560, ICML 2026): diffusion-bridge nodule removal/insertion; Sybil acts like a linear model with pairwise interactions over nodules; lower sensitivity near the pleura (cause only guessed); spurious artefacts (goitre, metal). Not covered: internal layers, radiologist findings, structured form, spacing bug, Sybil-1.5 | arXiv v2 HTML (read by a fetch agent) |
| **LIDC-annot-NLST501** (DOI 10.7937/y2dx-e334, Median Technologies, CC BY 4.0, Aug 2026): 501 NLST scans, each read by 4 of 20 radiologists; 6,505 most suspicious lesions with malignancy likelihood, 3D masks and LIDC-style features. In IDC: 4 SEG per patient (one per reader). The ratings are **not** inside the SEG (segments are "finding_id N"); they are on the TCIA page, which this PC cannot reach. | Local IDC index v25 (`analysis_results_index`); one SEG downloaded and read (reader r01, time point 0, plus a TotalSegmentator lung mask) |
| NLST501 and Sybil's split: test 413 patients (64 lung cancers), dev 14, train 74. 404 annotated test scans are in our scored test list (363 baseline, 22 year 1, 19 year 2); 60 with a cancer diagnosed within 1 year after that scan. **Sybil v1 scores for these 404 already exist.** | IDC index + our manifests + NLST prsn |
| `nlst_sybil` (Sybil's own tumour boxes, 581 cancer patients) and `nlstseg` (expert 3D tumour masks + radiomics, 601 cancer patients): in our dev/test lists 124/125 and 82/82 annotated studies; TotalSegmentator masks for 26,194 NLST patients | IDC index + manifests |
| LIDC-IDRI ratings are in IDC as DICOM SR (6,859 "evaluations", 875 patients) | IDC index |

**Error of mine, corrected:** my first web search did not find LIDC-annot-NLST501 and I first took it for a Neon invention. The local IDC index shows it exists. Neon was right.

## 3. Neon discussion (Gemini 4 Neon, AI Studio, Google Search + URL context)
- **Personas (system prompts):** A = interpretability scientist + thoracic radiologist; B = deputy editor of a top clinical AI journal + biostatistician.
- **Round 1 (Extra High):** both got the same 7.7 kB brief (no names, no account names). My own view was written first (`scratchpad neon/MY_OPINION_ROUND2.md`).
- **Round 2:** I checked their claims (section 2) and sent the facts back. At Extra High both replies stopped after 10 minutes ("Model isn't available right now"); one retry at High was made, then the lead asked for Extra High only; the High reply was not used. Round 2 was split (A: R1 + R3; B: R2 + R4) and both answered at Extra High.
- **Chats (lead's AI Studio):** A "Audit of Sybil Lung Model" https://aistudio.google.com/prompts/10mnZZOiU9SA6By7tw71yYraUPKkHYWUA ; B "Independent Audit of Sybil Model" https://aistudio.google.com/prompts/1W3VQiy2rEGt0IGjiUqXaXvafa_4947rd

**Where all three agree (A, B, me):**
1. Park O2. It re-tests a confirmed deterministic effect on cancer-depleted people (Sybil's makers took almost all NLST cancers).
2. Sybil-1.5 first: a dev pilot (does it run, cost per scan, seed rule, spacing robustness, 320 mm RAVE crop), then a test run under a committed plan.
3. Fair form comparison: baseline (T0, single scan) co-primary; ladder of comparators (Lung-RADS, Brock if fields exist, findings-only, portable 14-item, full form); matched <= 2.5 mm cohort plus an audit of the 385 dropped thick exams; 1-df added-value test; years 2-6 and screen-negative subgroups; participant-clustered intervals; decompose Sybil-1.5's +0.030 (thick-slice exclusion, spacing fix, better features).
4. "One layer deeper": probes, not an SAE first. Train probes on LIDC-IDRI only (875 patients, ratings in IDC SR); strict baselines kept separate: (A) size/volume/HU/position/pleura distance and the Kinetics-400 r3d_18 control (Sybil's own starting weights), (B) Sybil's scalar logit. Pass bar fixed before (B: ΔAUROC ≥ +0.05 over all baselines, ≥ 4 of 5 members). Gradient-sign check (does calcification push risk down?).
5. Zone ablation inside the network at layer4 (no pixel inpainting: Auditing Sybil did that): zones tumour (+1-token ring), other lung, body outside lung, Sybil's padding slab; TotalSegmentator lung masks; nlstseg/nlst_sybil tumour masks; designed on dev, one-shot check on test; Shapley over the 4 zones (A) because max pooling is not additive.
6. $0 first: residual audit of the "69%" on saved dev outputs (inter-member noise, negative-tail jitter, a non-linear model of known factors, residual cancer AUROC).
7. Leakage: never use Sybil train patients' boxes/masks (Sybil v1 trained with these boxes); nlst_sybil/nlstseg are cancer-only, so not for probes.

**Disagreements and my view:**
| Point | A | B | My view |
|---|---|---|---|
| SAE | keep behind a gate (expect to cut) | cut even gated | Not in December. Revisit only if the residual audit and zone ablation show a cancer-predictive signal in background lung. |
| Link our padding axis to their pleural bias | do not: ours is z padding, theirs is in-plane near the chest wall | not raised | Agree with A: test it, do not claim it. |
| NLST501 role | external test of LIDC-trained probes; masks for zone ablation | complementary comparator to the form (not a replacement); incomplete-design MRMC (4 of 20 readers): iMRMC U-statistics or a two-way bootstrap; T0-only sensitivity; no PPV/NPV/calibration (14.9% prevalence) | Agree with both. |
| Getting the NLST501 ratings | not raised | "fetch the TCIA table from a cloud machine" | **Not without the lead's decision.** The reason TCIA is blocked from this PC is unknown. If it is deliberate (the lead's location under the 2025 US data rules), a cloud machine would get around an access control. Safer: ask TCIA's help desk or the dataset authors, or ask IDC to add the table. |

## 4. Plan (proposed; each paid step needs the lead's go and a committed plan first)
| Step | What | Cost | What it decides |
|---|---|---|---|
| 0 | Free, on the PC: log "O2 parked" (before any O2 scan is scored); the 9 text fixes from the morning; residual audit plan, then run on dev; lists for NLST501, nlst_sybil, nlstseg, LIDC SR ratings (small downloads from IDC); NLST501 checks (T0/T1/T2 x cancer, are the controls random or nodule-rich); write and commit the Sybil-1.5 plans | $0 | Whether the "69%" is noise or signal; the fair comparison is fixed before any new score |
| 1 | Sybil-1.5 pilot on about 100 dev scans (3 seeds, RAVE once per scan): runs? $ per scan? seed rule (mean probability; mean logit as a check); full series vs every second slice on stretched scans; GE year-to-year pairs; 320 mm crop | $1-3 | Does 1.5 have the bug? What the test run costs |
| 2 | Sybil-1.5 on the NLST test split (<= 2.5 mm), plan committed first: against Sybil v1 and the frozen forms | $10-30 | **The main result:** does the newest model beat or add to the radiologist's record? |
| 3 | Sybil v1 (z-fixed) + Kinetics r3d_18 on LIDC-IDRI (875), saving layer3/layer4 nodule tokens and 20 lung tokens per scan (5 members, fp16); probes vs strict baselines | $4-6 | **The lead's question:** does Sybil encode the radiologists' findings beyond size and density? |
| 4 | Sybil v1 on about 300 dev scans (dev cancers with nlst_sybil/nlstseg + controls), full layer4 saved; zone ablation on the PC; one-shot test check | $2-3 | Which part of the scan Sybil's score comes from (tumour, lung, outside lung, padding) |
| 5 | NLST501 reader comparison (Sybil v1 now; Sybil-1.5 after step 2) against 4 independent radiologists, if the ratings can be obtained legitimately | $0 | A single-scan "AI vs radiologists" result on Sybil's own test split |
| Later | Radiologist co-author (review discordant cases), preprint, partner outreach | $0 | |
Total about $17-42. **Cut:** O2 (parked), SAE (gated, December no), pixel inpainting, any use of Sybil train patients' boxes, any re-fit of the form on test.

## 5. What the lead needs to decide or do
1. Park O2 (logged before any O2 scan is scored)? Default: yes.
2. Approve the step order above. Default: yes; I start step 0 (free).
3. Raise the project cap from $96 (left $28.19) to about $125. Default: yes.
4. Hugging Face read token for Sybil-1.5: the lead creates it and stores it as a Modal secret in their own terminal (not pasted in chat); exact commands given in chat.
5. NLST501 ratings: may I ask TCIA's help desk / the dataset authors (the lead sends the email), or does the lead have another legitimate way to open the TCIA page? No cloud workaround without the lead's decision.
