"""A2 fidelity test (3 Dec 2026; dev pilot only, no test data): does the authors' orientation rule (slices superior -> inferior) or a
lossless LZ4 file bring Sybil-1.5's dev AUROC (set A: 30 one-year cancers vs set B: 40 non-cancers) from 0.890 toward Sybil v1's 0.984?
Built-in checks: V0 (video files, as in step 2) must reproduce the pilot's ensemble year-1 logits; scans not flipped must be identical
between V0 and V1 (and between V2 and V3).
usage (venv python, from D:\\Shayan): python -I imgsae/exploratory/lung_s15/s15_fidelity_analysis.py <copy dir with fid/score and fid/orient>
writes results/s15/pilot/fidelity_summary.json and fidelity_scores.csv
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

HERE = Path(__file__).resolve().parent
PILOT = HERE / "results" / "s15" / "pilot"
VARIANTS = ("V0_hevc", "V1_hevc_orient", "V2_lz4", "V3_lz4_orient", "V4_hevc_flip_all")
SEEDS = ("seed0", "seed1", "seed2")


def survival(f):
    t = pd.read_csv(f, dtype={"accession": str})
    return {a: np.array(str(s).strip("[]").split(), dtype=float) for a, s in zip(t.accession, t.survival)}


def main():
    c = Path(sys.argv[1]); out = {}
    P = pd.read_csv(PILOT / "pilot_scores.csv"); P = P[P.variant == "full"].set_index("key")
    O = {f.stem: json.loads(f.read_text()) for f in (c / "fid" / "orient").glob("*.json")}
    VARS = [v for v in VARIANTS + ("V5_lz4_clip",) if (c / "fid" / "score" / v / "seed2" / "test.csv").exists()]   # V5 = B1 dev check D1 (TEST_PLAN.md A2)
    rows = []
    for v in VARS:
        S = [survival(c / "fid" / "score" / v / s / "test.csv") for s in SEEDS]
        keys = sorted(set(S[0]) & set(S[1]) & set(S[2]))
        for k in keys: rows.append(dict(key=k, variant=v, l1=float(np.mean([S[i][k][0] for i in range(3)])), **{f"{s}_l1": float(S[i][k][0]) for i, s in enumerate(SEEDS)}))
    D = pd.DataFrame(rows).pivot(index="key", columns="variant", values="l1")
    D = D.join(P[["set", "y1", "maker", "ens_y1"]], how="left").join(pd.Series({k: O[k]["z_rule_flip"] for k in O}, name="flip")).join(
        pd.Series({k: O[k]["flip"] for k in O}, name="sitk_rule_flip"))                  # applied flip = the z rule (see fid_score)
    out["n_keys"] = int(len(D)); out["n_flip"] = int(D.flip.sum()); out["n_sitk_rule_flip"] = int(D.sitk_rule_flip.sum())
    out["flip_by_maker"] = {m: dict(n=int(len(g)), flipped=int(g.flip.sum())) for m, g in D.groupby(D.maker.fillna("?"))}
    out["check_V0_vs_pilot_max_abs_diff"] = float((D.V0_hevc - D.ens_y1).abs().max())
    nf = D[~D.flip.astype(bool)]
    out["check_unflipped_V0_eq_V1_max_abs_diff"] = float((nf.V0_hevc - nf.V1_hevc_orient).abs().max()) if len(nf) else None
    out["check_unflipped_V2_eq_V3_max_abs_diff"] = float((nf.V2_lz4 - nf.V3_lz4_orient).abs().max()) if len(nf) else None
    fl = D[D.flip.astype(bool)]
    out["flipped_mean_logit_change_V1_minus_V0"] = float((fl.V1_hevc_orient - fl.V0_hevc).mean()) if len(fl) else None
    out["check_flipped_changed_min_abs_V1_V0"] = float((fl.V1_hevc_orient - fl.V0_hevc).abs().min()) if len(fl) else None
    out["flip_all_mean_logit_change_V4_minus_V0"] = float((D.V4_hevc_flip_all - D.V0_hevc).mean())
    out["flipped_by_set"] = {s: int(g.flip.sum()) for s, g in D.groupby("set")}
    out["lz4_minus_video_mean_abs"] = float((D.V2_lz4 - D.V0_hevc).abs().mean())
    if "V5_lz4_clip" in D: out["clip_minus_raw_lz4_max_abs"] = float((D.V5_lz4_clip - D.V2_lz4).abs().max()); out["clip_minus_raw_lz4_mean_abs"] = float((D.V5_lz4_clip - D.V2_lz4).abs().mean())
    AB = D[D.set.isin(["A", "B"])]; y = (AB.set == "A").astype(int)
    out["auroc_A_vs_B"] = {v: float(roc_auc_score(y, AB[v])) for v in VARS}
    out["n_A"], out["n_B"] = int(y.sum()), int((1 - y).sum())
    out["A_or_B_flipped"] = dict(A=int(AB[AB.set == "A"].flip.sum()), B=int(AB[AB.set == "B"].flip.sum()))
    out["reference"] = dict(pilot_auroc_s15=0.890, pilot_auroc_v1=0.984)
    D.to_csv(PILOT / "fidelity_scores.csv", lineterminator="\n")
    (PILOT / "fidelity_summary.json").write_text(json.dumps(out, indent=1)); print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
