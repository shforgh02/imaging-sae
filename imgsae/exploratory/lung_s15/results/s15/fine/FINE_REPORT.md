# Fine-map pilot report: where does Sybil-1.5 look, and do its fine positions hold tumour information? (NLST dev only)

Date: 3 Dec 2026. Plan `imgsae/exploratory/lung_s15/FINE_PILOT_PLAN.md` (committed `bf218d5`, fixes after two AI Studio Extra High reviews `c4cfca6`, `e3b8a9c`, all before any map existed). Output committed before it was read: `eb188d6`. Exploratory, dev split only; nothing here is a claim about the test split. Cost $0.81 (smoke $0.20, prep $0.33, scoring $0.28) of the $3 task budget.

## 1. Result in one paragraph
Sybil-1.5's fine positions (about 10 x 10 x 5 mm each) carry strong tumour information: they separate tumour from matched dense spots far better than density, position and surroundings (AUROC 0.777 -> 0.952), and a simple finder trained on them puts its top position on the tumour in 85% of held-out scans (simple finders: 14% and 0%). Sybil-1.5's spatial attention (branch 1) does not point at the tumour in the real image (top-256 capture 32.5% = chance). Post hoc, we found why this is likely: the authors' code re-orders positions in the map given to the risk head (and drops half of the fine positions), while their training loss for the tumour boxes treats that map as a plain grid. In that plain-grid frame the attention does follow each patient's tumour (top-256 capture 66%, tumour side 94%); in the real image this is the wrong place. For B1 the pre-set rule chooses the finder, not attention.

## 2. What we wanted, did, found
| | |
|---|---|
| Wanted | The lead: "why not use for example 100 cases instead? to see if those fine positions actually have data or not, if so we find a way to store or use attention to find right nodule". |
| Did | 81 dev participants with the Sybil authors' tumour boxes (IDC `nlst_sybil`) + 40 dev controls; lossless input; seed 0; full native maps of all three scales saved in their true positions (traced with the authors' own functions); each box pushed through the same preprocessing (RAVE on a +1000/-1000 HU copy of the series). |
| Happened | 80/81 box scans prepared (1 excluded: the boxed tumour lies outside the part of the scan the preprocessing keeps); 120/120 maps; all checks passed (section 3). |

## 3. Checks
| Check | Result |
|---|---|
| C1 position trace (activ = traced native tokens) | exact (max difference 0.0) on all 120 scans |
| C2 perturbation (+800 HU on one native token's input) | input HU +800 exactly at the token, 0 elsewhere (4/4); most-changed fine token = the perturbed one 3/4, the 4th at rank 2 (0.983 of its depth neighbour; recorded before any map existed); local response (near/far 55-91) |
| C3 reproducibility | 40/40 control logits identical to the earlier lossless run |
| C4 masks | 78/80 mask/box volume 0.5-2 (2 without a ratio, see 5f); 10/10 overlays by eye: boxes on lung nodules/masses |
| Double dissociation (post hoc) | fine-channel maxima on the tumour: 12% in the true frame, 0% in the naive frame (rules out a mapping error on our side) |

## 4. Pre-specified results
**Q1 attention (branch 1, true frame), 80 box scans**
| Measure | Sybil-1.5 | Chance |
|---|---|---|
| Top-256 positions include the tumour | 32.5% | 32.2% (all positions), 49.5% (lung only) |
| Most-attended position on the tumour | 1.3% (1/80) | 0.2% |
| Share of attention on the tumour (median) | 0.41% | 0.12% (3.0x) |
| Branch 2 slice attention on tumour slices | 21% | 3.7% |
| Fine channels whose maximum lies on the tumour | 12% | 0.12% (about 100x) |
| Middle / coarse channels | 0.8% / 20% | 0.6% / 12.5% |

**Q2 information (tumour vs matched dense spots in the same scan; 3,134 vs 31,340 positions, 75 participants; 25 test folds)**
| Model | AUROC | Within-scan | Lung compartment | Average precision |
|---|---|---|---|---|
| H (density, position, surroundings) | 0.777 | 0.757 | 0.775 | 0.27 |
| H + fine tokens | **0.952** (+0.175; folds 5th-95th +0.13 to +0.24) | 0.965 | 0.958 | 0.82 |
| H + middle tokens | 0.838 (+0.06; crosses 0 in 5% of folds) | 0.861 | 0.850 | 0.49 |
| H + coarse tokens | 0.718 (-0.06) | 0.735 | 0.718 | 0.23 |
| Fine tokens alone | 0.946 | 0.962 | 0.953 | 0.81 |
Reading (pre-set +0.05 rule): fine holds tumour information beyond density, position and surroundings; middle marginal; coarse not shown. No ceiling (H 0.78); 0 padding positions sampled; 0 positives dropped.

**Q2c finder (linear probe on fine tokens, held-out participants)**: top-1 on the tumour 85% (chance 0.2%); top-128/256/512 include the tumour 100% (chance 25/41/60%).

**Storage for B1 (6,711 test scans)**: lung-region full fine maps about 160 GB; top-256 positions with all three scales about 4 GB.

**Pre-set B1 rule**: attention capture 32.5% (< 50%) and finder 100% (>= 80%) -> "finder".

## 5. Post hoc (not in the plan; descriptive; files `posthoc_*.json`)
a. **Simple finders, same folds**: H-only finder top-1 14% (small boxes 0%), densest spot in the lung 0%, Sybil fine tokens 85% (76% when the position must be at least half inside the box; small boxes 83%, large 88%; top-256 at coverage >= 0.5: 91%).
b. **Training split**: the authors' public training config (`configs/nlst_detr_atlas.yaml`) uses the Google split (= Sybil's split); our dev participants were used only to choose the checkpoint, not trained on. (Not verified from the checkpoint itself: the config says 50 epochs, the released file is epoch 2.)
c. **Attention frame test**: the authors' `SybilRegionAnnotationLoss` (`pillar/losses/object_prediction.py`) resizes the tumour box onto the risk head's map as a plain grid and splits its last axis in halves for the tumour side; in that map the positions are re-ordered. Measured in that naive frame vs the true frame:
| | Naive frame | True frame |
|---|---|---|
| Top-256 include the tumour (paired chance) | 66% (36%) | 33% (32%) |
| In-plane attention on the tumour, vs chance | 3x | 1.0x |
| Depth (slice) attention on tumour slices, vs chance | 2.9x | 4.2x |
| Attention's larger half = tumour side | 94% | 44% |
| Own tumour vs other patients' tumours (same map) | 2.4x | 1.3x |
| Fine-channel maxima on the tumour | 0% | 12% |
Reading: consistent with mis-registered box supervision: the attention follows each patient's tumour where the training loss placed it, which is not where the tumour is in the image; the max-pooling channels, which no box loss touches, localize the tumour in the true frame.
d. **Attention regions**: 66% of the attention weight lies in the lung region (48% of positions); air outside the body 6% (17%).
e. **Half of the fine positions never reach the risk head**: only even 1 cm depth slabs reach it; 3 of 80 tumours touch only the dropped slabs.
f. **Duplicate-position series**: the 2 scans without a mask ratio hold each slice position twice; the preprocessing stacks two copies of the chest in the volume (coronal check). About 2.5% of the test split has duplicate positions (step 1).

## 6. What it shows, and what it does not
- **Shows:** Sybil-1.5's fine positions hold tumour information that simple measures do not (dev, 80 cancers); a dev-trained linear finder on them locates the tumour in held-out scans; branch-1 attention cannot be used to choose positions; the authors' code has a position re-ordering that drops half of the fine positions before the risk head and, very likely, mis-registers their tumour-box and tumour-side supervision.
- **Does not show:** that the re-ordering lowers Sybil-1.5's accuracy (not tested; the model reaches the tumour through other branches); which branch drives the risk (no ablation); anything on the test split; that the finder works on small, early or benign nodules or on non-cancer scans (it was trained on latest-year cancers with loose boxes); other seeds (seed 0 only; the backbone is fine-tuned per seed).

## 7. Next
- **B1 (needs the lead's go):** save, per test scan, the 256 positions ranked highest by the seed-0 dev finder (all 65,536 native positions are scored, so no odd-slab pairing is needed), with their middle and coarse tokens, plus 512 random positions, plus all middle and coarse tokens (about 5-9 GB); real slices only; a cap per region so one large lesion cannot fill all 256; check the finder on the 40 dev controls first (free).
- **A3 (needs the lead's go):** a note to the authors now has two code issues: the default video export squeezes HU (A2), and the position re-ordering in `mmatlas.py` with its effect on `SybilRegionAnnotationLoss`.
