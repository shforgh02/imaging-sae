# December briefing (1 Dec 2026): where we are, the lead's four questions, and the discussion with Neon

- **Written:** 2026-12-01, before any December run. Nothing was launched and nothing was spent. Modal usage checked read-only: all three accounts $0.00 this month; project $67.81 of $96 used ($28.19 left); task `o2_unseen` $0.00 of $24.
- **The lead's words (1 Dec):** "now is december and our modal are reset, but before starting anything, first tell me exactly what we were doing, which step, what we show so far, what we want to do next … do we show form is non inferior in other dataset? can we show it? which dataset? 2) Add Pillar-0 / Sybil-1.5 … a ai told me this, what exactly mean? 3) how else can we make this project most high impact possible and max ceiling. 4) open chrome, use my ai studio, use neon xhigh and check and verify all steps of project with it … then discuss with each other and give me final coverage answer."

## Part 1. The whole story, step by step

| # | When | What we wanted | What we did | What happened | What it shows |
|---|---|---|---|---|---|
| 1 | 6–11 Nov | Open imaging AIs with an SAE and use the "ideas" to find cancer better | CT organs, then other data | No usable signal; paused | Start with a model that beats a plain baseline |
| 2 | 12 Nov | Is Sybil better than the radiologist's notes? (L1, paid $12.53, on Sybil's own NLST test split) | Sybil against "the form" (a model of everything the NLST radiologist recorded, fitted on Sybil's train people only) | 1 year 0.927 vs 0.929; 6 years 0.724 vs 0.745 | No sign that Sybil adds beyond the radiologist's record |
| 3 | 13–17 Nov | Open Sybil on dev (homework data) | SAE, NMF, shared axes of the five members | SAE failed; Sybil is close to one risk dial; 11 shared axes, mostly technical. Found the slice-spacing bug (Sybil uses slice thickness as spacing; overlapping scans are stretched up to 2×) | A real error in Sybil's code, and one inner direction (axis 0) that reacts to it |
| 4 | 17 Nov | Lock the predictions before the exam | Freeze `c3578c3`: six hypotheses, hashes, a fresh re-check, the lead's OK | — | The test is honest (one look only) |
| 5 | 18 Nov | The exam (test split, opened once; $19.27) | Frozen analysis | 5 of 6 confirmed: H1 0.657, H2 −0.366, H4 0.018, H6 +0.407, H7 +0.311; H3 failed (4.5% < 5%). Sybil 0.914 vs form 0.947 at 1 year | The bug moves Sybil's score; axis 0 carries all of it; real yearly screens jump when the reconstruction changes (mostly GE) |
| 6 | 18–23 Nov | Extra checks (all labelled exploratory) | X1–X12 | Form still ≥ Sybil without the radiologist's call; Sybil beats Lung-RADS, near Brock; LIDC replication (7 centres) of the mechanism; other open lung tools compute z correctly; portable 14-item form frozen; 4–6% of modern CT studies strongly overlapping; X11: axis 0 reads Sybil's own padding slab | A clear, checkable mechanism; a portable form ready for partners |
| 7 | 20–22 Nov | Plan the December study | O2 frozen (`docs/O2_PLAN.md`, amendment A1): the same tests on 11,226 NLST people Sybil never used | Not run yet (waits for December credits) | — |
| 8 | 22–23 Nov | Prepare partners | Partner kit v1.0 (MIT), outreach to 3 groups planned | No email sent yet | — |

**Where we are today:** step 7 is next. O2 is frozen and ready to launch (smokes, identity gate, then `run_o2.cmd`). Outreach (step 8) is next to it.

## Part 2. "Is the form non-inferior to Sybil outside NLST?"

**Answer: no, not shown. And not even inside NLST in the formal sense.**
- Every form-vs-Sybil number is NLST (L1, L2 test, X1–X10, and the planned O2c).
- We never ran a formal non-inferiority test (a margin fixed in advance). We showed "no evidence that Sybil adds" and "no large gap".
- Fair reading (Reviewer 2, checked in `RESULTS_L2.md` 3b, 3h): on **baseline** screens (one scan, a fair fight) Sybil and the full form tie: 0.927 vs 0.927, difference 0.000 [−0.055, +0.053] (41 cancers); the portable 14-item form is 0.909. The form's 1-year lead (0.947 vs 0.914) comes from **follow-up** screens, where the form sees the earlier scan and Sybil does not, and 83 of 86 cancers came after a positive screen (work-up bias).

**Can it be shown?** Only with outside data that hold CT (or Sybil scores) + the radiologist's nodule findings + confirmed cancers. Needed size (both Neon chats, calibrated on our own NLST intervals; I checked the formula): margin 0.03 at 1 year → about 330 cancers (80% power), 440 (90%); margin 0.05 at 6 years → about 260 cancers. No public dataset open to us is that large.

| Data | Country | Cancers | Findings recorded | Access for us | Verdict |
|---|---|---|---|---|---|
| PanCan + IELCAP-Toronto (Chest 2026, Phellan Aro, Hung; PMC13470853, opened) | Canada | 159 + 197 = 356 | in that paper: nodule presence and mean diameter only; the original PanCan records hold more (PanCan built the Brock model) | collaboration (partner kit) | best single partner; enough for 1-year margin 0.03 |
| SNU Hospital Gangnam (Radiology 2025, Lee, Kim; PMC12405708, opened) | Korea | 92 in 6 years | baseline, size and type; full form not known | collaboration | good second partner; too small alone |
| SNU Bundang (Chest 2026, PMID 42140481) | Korea | 257 in 6 years (Neon) | baseline | collaboration | **I could not open it**; Neon says verified |
| P-ELCAP open dataset (Zenodo 10.5281/zenodo.15120062) | Spain | 67 (case-control) | segmentations, size, smoking; Lung-RADS not stated | GitHub says "institutional agreement"; preprint says tick box; **unresolved** | outside European check of the slice-spacing effect; too small for non-inferiority |
| LUCQUE (arXiv 2611.12817, Nov 2026) | Canada (Québec) | **not stated** | Lung-RADS characteristics, segmentations | model-to-data (code runs on their platform) | worth one email to ask about outcomes |
| LNDb | Portugal | none | nodules | open | no outcomes; geometry only |
| LUNA25 | NLST + hidden EU test | — | nodule crops | public part is NLST | not usable |
| DLCS, NIH CDAS | USA | — | — | closed (2025 US rule) | — |
| O2c (our December run) | NLST leftovers | about 29 | full form | ours | ±0.10; "leftover" people with fewer nodules; descriptive only |

## Part 3. "Pillar-0 / Sybil-1.5 + flip-rate": what it means, and what we found

**In simple words.** Pillar-0 is a large new "foundation" model from Sybil's own authors (Nov 2025). Sybil-1.5 is Pillar-0 fine-tuned on NLST to do Sybil's job. The other AI suggested two things: (1) run Sybil-1.5 as a second model; (2) measure how often a person's alarm "flips" between yearly scans when the scanner's kernel or maker changes.

**Facts checked today:**
- Sybil-1.5 was tested on "the same NLST held-out test set used to evaluate Sybil (N=6,282)" (arXiv 2511.17803, verbatim). 1-year AUROC 0.945 vs Sybil 0.915. **That equals our form (0.947).** So a referee will ask: "is your Sybil v1 audit already out of date?"
- Licence ECL-2.0; weights gated on Hugging Face (free request). Needs FlashAttention-2, so an L4 GPU (not T4).
- **Free code audit (today):** the fine-tuning repository `YalaLab/pillar-finetune` still contains Sybil's old NLST loader with the same bug (`pillar/datasets/nlst.py` line 452: z spacing = slice thickness). But Sybil-1.5's config uses the class `RVECacheNLST`, which reads volumes pre-built by `YalaLab/rave` (SimpleITK: z spacing from slice positions; 1.25 mm; keeps the middle 256 slices = 320 mm) and refuses the old path. So Sybil-1.5 **most likely does not** have the bug; not proven (the cache build is not public). New possible weak point (Reviewer 2): the 320 mm crop can cut the top or bottom of tall chests.
- The same loader drops series thicker than 2.5 mm. 385 of our 6,715 test exams are thicker (mostly 3.2 mm): this explains most of the 6,715 vs 6,282 difference (6,330 left; 48 still to explain).
- Pillar-0's chest pretraining is 84% GE, 0.15% Philips (Neon quotes Table 5 of the paper; I have not opened it).
- Flip-rate: our scan lists already hold maker and kernel for every exam. Dev: 4,837 yearly pairs, 393 change kernel class, 204 change maker. Test: 4,353 pairs, 331 and 160. So it can be done **free on scores we already have**, no cloud.

## Part 4. The discussion with Gemini 4 Neon (AI Studio, thinking "Extra High", Google Search + URL context)

**How it was done.** A cleaned packet (brief + STATUS top + `RESULTS_L2.md` + `HYPOTHESES_L2.md` + `O2_PLAN.md` + `DATA_REQUEST_GUIDE.md` + partner kit README + literature check + `PROJECT_GUIDE.md` sections 5–13; names, account names and local paths removed; prostate lines removed) went to three parallel chats with different system prompts: (1) "editor-referee" (senior editor of a top clinical AI journal + methods referee); (2) "Reviewer 2" (sceptical biostatistician + thoracic radiologist); (3) "data-access scout". My own opinion was written before reading them (session scratch `MY_OPINION_BEFORE_NEON.md`). Then I checked their claims in our files and at the sources, and sent each chat my checks plus the other chat's opposite views. Saved chats (the lead's AI Studio): "Sybil Lung-Cancer Model Audit" (editor) and "Sybil Model Audit and Review" (Reviewer 2). **The scout chat was lost** when the browser tab froze; its dataset question was covered by the other two chats and by my own source checks.

**Errors Neon found in our records, checked by me (all text, no number of a frozen result changes):**

| # | Where | Problem | Checked |
|---|---|---|---|
| 1 | `RESULTS_L2.md` 3e item 7; STATUS 20 Nov | "The stretch moves Sybil's attention away from the nodule" is the box-geometry trap. Our own dev check (log, R3b, 17 Nov) showed the shuffle-controlled excess goes 0.115 → 0.068 under the z-fix. Never corrected. | true |
| 2 | `RESULTS_L2.md` 1 (H4) | p = 3e-8 comes from the bootstrap SD at 1.8%; exact binomial P(X ≤ 9 / 500, 0.05) = 1.7e-4. Verdict unchanged. | true (computed) |
| 3 | brief, guide | "test opened once": L1 (12 Nov) already compared Sybil and the form on 5,412 test scans; X1–X10 reused the test (post hoc). | true |
| 4 | `RESULTS_L2.md` 2.1 vs 2.3 | 0.914 (calibrated score) vs 0.9163 (mean logit) not labelled | true |
| 5 | header vs Sybil paper | 6,715 test exams vs 6,282: 385 exams have slices > 2.5 mm (Sybil's loader drops them); 48 still to explain | true (counted) |
| 6 | framing | 1-year form lead comes from follow-up screens; baseline is a tie | true |
| 7 | H3, H4 | also report among flagged exams: H4 9 of 64 (14%), H3 34 of 92 (37%) | true |
| 8 | `RESULTS_L2.md` 3h, 6; guide 5, 10 | stale sentences (dev numbers, "fewer false alarms at the same sensitivity") | true |
| 9 | O2 | the 11,226 leftover people have fewer positive screens, so O2-H3 will be lower for that reason; write this down before the run | reasonable; to compute outcome-free before launch |

**Where the chats disagreed, and where they ended:**

| Question | Editor (round 1) | Reviewer 2 (final) | My view |
|---|---|---|---|
| Sybil-1.5 on the NLST test split ($15–25) | skip unless a referee asks; only a $3–8 technical check | do it, in 3 gates: free code check → about $2–3 test (full series vs every second slice, 200–300 overlapping scans) → full paired test only if gate 2 passes and the lead raises the cap | agree with Reviewer 2: it is the only way to answer "is the audit out of date?" and to test the form message on the newest model |
| O2c (29 cancers) | keep, two sentences in the supplement | prefers to drop; accepts supplement-only with bias notes; never cite it as evidence | keep as frozen (the lead's wish, cheap), supplement only |
| Flip-rate | drop (confounded; already free) | no separate section; one free check that H7 is not caused by maker or kernel changes | agree: free H7 confounding check, nothing paid |
| Partner kit before the first email | unfitted Brock, link geometry ↔ compare, ≥ 50 cancers before cross-fitting | fallback forms (P-min, P-core), baseline-only handling, mean/longest diameter flag, ≥ 50-cancer gate, geometry link; drop Brock (circular on PanCan) | Reviewer 2's list (v1.0.1, free, plan first) |
| First email | Canada or Korea | Toronto group (PanCan + IELCAP-Toronto, 356 cancers, multi-round) after O2 results; Korea (SNUH Gangnam) one week later | agree |
| Tell the authors | yes, at preprint | yes, also that the old loader in `pillar-finetune` still has the bug | agree |

## Part 5. The final plan (my recommendation after the discussion)

| # | Step | Who | Cost | When | What it unlocks |
|---|---|---|---|---|---|
| 1 | Text fixes 1–8 above; outcome-free nodule table of the O2 people vs the test split; log the O2-H3 expectation | agent | $0 | 1–3 Dec | removes the errors a referee would find first |
| 2 | O2 as frozen (smokes, identity gate, `run_o2.cmd`); O2c in the supplement only | agent, after the lead's go | about $20–23 of the $24 task | 3–9 Dec | replication on 4,298 never-used scans; first non-GE follow-up test |
| 3 | Free H7 check: does a maker or kernel change explain the follow-up jump? (replaces the "flip-rate" idea) | agent | $0 | Dec | answers the other AI's suggestion without spending |
| 4 | Sybil-1.5 gate 1: the lead requests access on Hugging Face (gated; the lead's own account); agent finishes the code check | lead + agent | $0 | Dec | — |
| 5 | Sybil-1.5 gate 2: full series vs every second slice, 200–300 overlapping scans, plan committed first | agent | about $2–3 (L4) | Dec | shows whether the successor is free of the bug |
| 6 | Sybil-1.5 gate 3: paired with the frozen form on the NLST test split (≤ 2.5 mm subset and all), kernel pairs, by maker; plan committed before scoring | agent | about $15–25 (L4) | Dec–Jan | answers "is the audit out of date?"; tests the form message on the newest model |
| 7 | Partner kit v1.0.1 (fallback forms, baseline handling, diameter flag, ≥ 50-cancer gate, geometry link) | agent | $0 | Dec | makes the kit usable at real sites |
| 8 | Preprint + polite disclosure to Sybil's authors (Sybil v1 bug and the old loader in `pillar-finetune`) | lead + agent | $0 | after O2 | priority; a developer answer |
| 9 | First email: Toronto group; second: SNUH Gangnam; a clinical (radiologist) co-author | lead | $0 | mid-Dec onward | the only road to ≥ 330 outside cancers |
| 10 | P-ELCAP: the lead opens the Zenodo page and reads the terms; LUCQUE: ask whether outcomes exist | lead | $0 | Dec | a European outside check |

**Money:** project cap $96, used $67.81, left $28.19. O2 uses up to $24, so steps 5 and 6 need the cap raised to about $125 (the December credits cover it: $88 per month over three accounts).

**Realistic ceiling:** now + O2 → *Radiology: AI* / *European Radiology*. + Sybil-1.5 + a radiologist co-author + the developers' answer → *npj Digital Medicine* / *Radiology* (competitive). + partner results with ≥ 330 cancers → *The Lancet Digital Health* / *Radiology*.

**Dropped:** a paid flip-rate subset; the SAE on the spatial map; LNDb and LUNA25 for outcomes; US data.

**Note (added 1 Dec, later):** the editor chat's second-round reply (to my checks and Reviewer 2's views) failed twice in AI Studio ('Model isn't available right now'); it was not retried further. The editor's position in the Part 4 table is its first-round answer. Reviewer 2 answered three rounds.

