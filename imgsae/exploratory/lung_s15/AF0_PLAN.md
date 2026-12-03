# AF0: can Sybil-1.5's features at the most suspicious spot predict the form's nodule items? (fine-map pilot scans, NLST dev only)

Date: 3 Dec 2026. Lead: "why you cant test our idea like automate form and etc on only these scan we have? This near 100 that run and save in pilot?" Free (local), exploratory feasibility check on the 120 dev scans whose full Sybil-1.5 maps the fine-map pilot saved (80 cancer scans with tumour boxes, 40 non-cancer controls). Written and committed before it is run. It does not test whether an automatic form predicts cancer (the 80 cancers were chosen by having a box: outcome-selected).

## Ground truth
The NLST radiologists' recorded findings of that screen (`nlst_780_ctab`), coded as the form does (`lung_l0/nlst_l0.py`): non-calcified nodules >= 4 mm (code 51); for the largest one: long diameter, attenuation (solid = code 1; non-solid = ground glass 2 or mixed 3; other codes left out), spiculated margin (code 1), poorly defined margin (code 3), upper lobe (codes 1, 4); per scan: any nodule >= 4 mm, number of nodules.

## The spot and the features
- **Spot:** the finder's top real-slice body position. Cancer scans: the finder from the participant-grouped fold that did not see the scan (same 5 folds as Q2c); controls: the finder fitted on all 80 cancer scans (`finder_v1.npz`; never saw a control).
- **H (simple measures at the spot, 13 values + squares):** mean HU, HU SD, lung-like fraction, soft-tissue fraction; mean HU and lung-like fraction of the 3 x 3 x 3 neighbourhood and of the 4 x 4 x 4 middle block; position (3); size of the connected dense region (tokens with mean HU > -500) that contains the spot; the finder score.
- **S (Sybil):** the 384-d native fine token at the spot.
- Models: H, S, H+S; L2 logistic (binary items) or ridge (diameter, number of nodules) with the penalty chosen by inner 3-fold CV; outer 5-fold x 5 repeats, one scan per participant.

## Items and populations
| Item | Population | Measure |
|---|---|---|
| Largest-nodule diameter | cancer scans with a recorded nodule | Spearman of out-of-fold prediction |
| Solid vs non-solid | same, attenuation coded 1/2/3 | AUROC |
| Spiculated | same, margin coded 1/2/3 | AUROC |
| Poorly defined margin | same | AUROC |
| Upper lobe | same, lobe coded 1-6 | AUROC |
| Any nodule >= 4 mm | all 120 scans | AUROC (also within controls if both classes >= 5) |
| Number of nodules | all 120 scans | Spearman |
Items with fewer than 8 scans in the smaller class are reported as "too few".

## Reading (fixed now; exploratory)
"Sybil adds information for this item" if the mean of H+S minus H is >= 0.05 (AUROC) or >= 0.10 (Spearman); "Sybil alone is usable" if S alone is >= 0.75 AUROC or >= 0.5 Spearman. Everything is dev-only, small (80 + 40), and selected (large last-year cancers); a positive reading justifies the full test (AF1 on B1's saved tokens), a negative one does not end the idea.
