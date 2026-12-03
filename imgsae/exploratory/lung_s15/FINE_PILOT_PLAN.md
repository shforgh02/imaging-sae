# Fine-map pilot: does Sybil-1.5 look at the tumour, and do its fine positions hold tumour information? (NLST dev only)

Date: 3 Dec 2026. Lead: "go" (fine pilot, about $1-2, dev only), after asking: "why not use for example 100 cases instead? to see if those fine positions actually have data or not, if so we find a way to store or use attention to find right nodule". Written and committed before any map of this pilot exists. Exploratory, dev split only; the NLST test split is not touched. Its result decides what the corrected Sybil-1.5 test rerun (B1) saves; B1 needs its own go.

## 1. Why
Step 2 saved 512 random fine positions per test scan. They rarely hit a nodule (about 2% for a 1 cm nodule). Before B1 we want to know, on dev scans with the radiologists' tumour boxes: (Q1) does Sybil-1.5's own attention point at the tumour, so attention can choose which positions to save? (Q2) do the fine positions carry tumour information beyond simple density and position, and at which scale?

## 2. What the authors' code does (read before this plan; pillar-finetune `47506d5`, backbone YalaLab/Pillar0-ChestCT `b9dfd833`)
- Input: the RAVE volume (D x 256 x 256, 1.25 mm), depth padded with 0 (symmetric) to 256 (`pillar/datasets/csv_dataset.py`).
- Patch embedding `ChestCTEmbed3D`: strides (8, 8, 4) on (depth, rows, columns) -> native fine grid 32 x 32 x 64 = 65,536 tokens, each about 10 x 10 x 5 mm. Middle scale = 4 x 4 x 4 blocks (8 x 8 x 16 = 1,024 tokens, about 40 x 40 x 20 mm); coarse = 16 tokens (2 x 2 x 4).
- The map given to the risk head (`activ`, 1,152 x 32 x 32 x 64) is built in `pillar/models/backbones/mmatlas.py` with a layout (`prepare_multiscale_layout`) that names the axes (H, W, D) while the tensor is (D, H, W). Reading the code, the result is that the positions in `activ` are re-ordered (not a plain spatial grid), and only half of the fine tokens reach the risk head (the other half are dropped by the final nearest-neighbour resize). This is our reading of the code; it is checked exactly in this pilot (section 5, C1 and C2). Step 2's "fine 32 x 32 x 32" tokens are those kept positions.
- Consequence for this pilot: we save the tokens directly from the backbone's three scale outputs, in their true positions, and we trace every `activ` position back to its true position with the authors' own functions.

## 3. Scans (`s15_fine_list.py` -> `results/s15/fine_cloud.csv`, sha256 of the LF bytes in `fine_list_summary.json`)
- **Box group (81):** every dev participant with the Sybil authors' tumour boxes (IDC `nlst_sybil`, DICOM SR, one 2-D box per slice); one scan per participant = the boxed scan of the latest screening year. 125 annotation files parsed, 0 problems; screening year T0 36, T1 26, T2 19; box slices median 8 (2 to 57).
- **Control group (40):** the 40 non-cancer pilot scans (set B), lossless files already on the pilot volume (A2).
- Input: lossless LZ4 (the corrected input, A2), no orientation flip (as A2's V2), seed 0 only.

## 4. Cloud steps (account shforghani2002, task `s15_fine_pilot`, budget $3; `cloud/s15_modal.py`)
1. **fine_smoke (L4):** prepares the first 2 box scans; scores them, their perturbed copies and 1 control (section 5); checks C1-C3 below; nothing else is read.
2. **fine_prep (CPU, 4 shards):** per box scan: download, RAVE with the lossless exporter; the tumour box is pushed through the same preprocessing by running RAVE on a copy of the series whose pixels are +1000 HU inside the box and -1000 HU outside; mask = decoded value > 0. Recorded: mask voxels vs the box volume from the DICOM spacing, mean CT HU inside the mask, z order rule (A2), air check.
3. **fine_score (L4):** all prepared box scans + 40 controls, seed 0, the authors' command through the hooked wrapper (`HOOK_FULL`); in chunks, saved and committed per chunk. Per scan: native fine tokens (384 x 32 x 32 x 64, fp16, about 50 MB), middle (384 x 8 x 8 x 16), coarse (384 x 2 x 2 x 4), the pool's attention (image attention 1, volume attentions 1 and 2), the position of each channel's global maximum, the hidden vector, per-token input statistics (mean and SD of HU, fraction of lung-like voxels -950 to -500 HU, fraction > -300 HU), the volume depth; once per run the position maps (`activ` -> native).
4. Download maps, masks and logits to `imgsae_data/s15_fine/`; output committed before it is read.

## 5. Checks (must pass before Q1/Q2 are read)
- **C1 position trace:** for every scan and scale, `activ` equals the saved native tokens gathered through the traced positions (max |difference| = 0).
- **C2 perturbation (smoke):** +800 HU added to the input box of one native fine token (4 placements on 2 scans, including an odd depth slab and an odd column); the native token whose vector changes most must be exactly the expected one.
- **C3 reproducibility:** each control's seed-0 one-year logit equals A2's V2_lz4 seed-0 logit (|difference| <= 0.02).
- **C4 masks:** every box scan has a non-empty mask; mask volume / box volume within 0.5-2 for >= 90%; overlays (CT slice, box, attention) of 10 random box scans checked by eye; LZ4 air at -1024 HU.

## 6. Analyses (`s15_fine_analysis.py`, written and tested on synthetic maps before the real maps exist)
Native fine token coverage = fraction of the token's input voxels inside the mask (after the same depth padding). "Touches the box" = coverage > 0.
- **Q1 attention (box group):** attention weight of each `activ` position = volume attention 1 x image attention 1 (sums to 1), summed onto native tokens. Per scan: share of attention on tokens touching the box (coverage-weighted share also reported); chance = the same share for uniform attention over the kept positions; enrichment = share / chance; top-1 hit (most-attended token touches the box); top-K capture (K = 128, 256, 512 native tokens; any touches the box). Also: share of the 384 fine, 384 middle and 384 coarse channels whose global maximum lies on a token touching the box, against chance. Controls: attention peakedness (share in the top 1% of positions) box vs control, descriptive.
- **Q2 information (box group, participant-grouped 5-fold CV x 5 repeats):** positives = native fine tokens with coverage >= 0.5 (at most 100 per scan); negatives = tokens with coverage 0 inside the body (mean HU > -950) in the same scan, matched to the positives on mean-HU decile x lung-fraction bin (0 / below 0.5 / 0.5 or more), up to 10 per positive: dense spots with the same lung context (vessels, other nodules, pleura). Baseline H = the 4 input statistics + 3 positions (and their squares); models H+fine, H+middle, H+coarse (the token of that scale containing the position) and fine alone; L2 logistic regression, penalty chosen by inner participant-grouped 3-fold CV; AUROC per outer fold. Reading: a scale "holds tumour information beyond density and position" if its mean gain over H is >= +0.05; if H alone is >= 0.95 the result is flagged as a ceiling (as in step 3). (Changed before any real map existed: the self-test showed that density-only matching let position and lung context separate the groups, H about 0.95.)
- **Q2c nodule finder:** a probe on fine tokens (tumour vs all other body tokens, trained on the other folds' participants) ranks every token of a held-out scan; top-1 hit and top-K capture as in Q1, side by side with attention.
- **Storage:** fraction of native fine tokens with lung-like fraction >= 0.5, and the size of saving them for 6,711 test scans.

## 7. What the result means for B1 (fixed now)
| Result (box group) | B1 saves for every test scan |
|---|---|
| Attention top-256 capture >= 80% | the 256 most-attended native fine tokens (with their middle and coarse tokens) + 512 random |
| Attention top-256 capture < 50% | not attention; if the dev-trained finder's top-256 capture >= 80%, the finder's top 256; otherwise lung-only full fine maps if the storage number allows, else random only, and nodule work moves to known positions (LIDC, NLST501) |
| 50-80% | both numbers reported; the lead decides |
Every number is dev-only and exploratory (81 cancers); nothing here is a claim about the test split.

## 8. Tests done before any cloud run
- Position trace, offline (`scratchpad fine_test/test_trace.py`, not in the repository): the wrapper's `_id_maps` and `_full`, run on made-up features together with the authors' own windowing and layout functions (HF backbone code, from our volume's cache) and the authors' `activ` code (pillar `mmatlas.py`, run verbatim): C1 = 0 on all three scales; the saved native maps equal the made-up features exactly. It also shows what the risk head receives: 32,768 of 65,536 fine tokens, only native depth slabs 0, 2, ..., 30; each `activ` "slice" is one depth slab with a half of the rows (re-ordered positions).
- Analysis self-test (`s15_fine_analysis.py --selftest`): 24 synthetic box scans + 6 controls; a tumour direction planted in fine tokens only, attention planted on the tumour in half of the scans. Result: checks pass; attention top-256 capture within the expected 0.45-0.85 (planted half + chance); H 0.70, H+fine 0.90, fine alone 0.90, H+middle and H+coarse no gain; finder top-256 capture 1.0; 10 overlays written. PASS.

## 9. Cost and limits
Expected about $1 (prep about $0.5, scoring about $0.3, smoke about $0.15); budget $3. Limits: one seed; boxes are the Sybil authors' annotations (box, not outline; larger than the tumour); the latest boxed scan per participant (larger tumours); 81 cancers; attention is one view of "where the model looks"; linear probes only.
