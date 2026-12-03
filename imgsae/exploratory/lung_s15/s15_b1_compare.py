"""B1 companion analysis (TEST_PLAN.md amendment A2, section 8 + addendum; written before any B1 test score exists). Reuses the frozen
bootstrap of s15_test_analysis.py (10,000 participant draws, seed 0).
(1) Pipeline-fidelity contrast (descriptive): paired AUROC(B1) - AUROC(step 2) on the exams scored by both runs (E1, E2, E3 populations),
    plus the exams (and cancers) scored by only one run.
(2) S1 orientation: B1 scores with the 3-seed mean logits of the depth-reversed rescoring substituted for the series flagged by the z rule;
    E1-E3 against the form.
(3) S2 duplicate slice positions: E1-E3 without exams with n_zero_steps > 0 (exams_test.csv) or dicom_spacing_min == 0 (B1 preparation).
usage (venv python -I, from D:\\Shayan):
  python -I imgsae/exploratory/lung_s15/s15_b1_compare.py <B1 copy dir (hooked/, flip/)>
reads results/s15/test/test_scores.csv (step 2) and results/s15/test_b1/test_scores.csv (B1, written by the frozen analysis);
writes results/s15/test_b1/b1_compare.json
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import s15_test_analysis as A  # noqa: E402  (frozen functions: boot_diff, survival, constants)

RES = HERE / "results" / "s15"


def contrasts(D, rng, s_l1="s15_l1", s_l6="s15_l6"):
    base = D[D.study_yr == 0]
    return dict(E1=A.boot_diff(base, "y1", s_l1, "F1", rng, A.B_PRIMARY), E2=A.boot_diff(D, "y1", s_l1, "F1", rng, A.B_PRIMARY),
                E3=A.boot_diff(base, "y6", s_l6, "F6", rng, A.B_PRIMARY))


def main():
    cdir = Path(sys.argv[1]); rng = np.random.default_rng(A.SEED)
    s2 = pd.read_csv(RES / "test" / "test_scores.csv", dtype={"pid": str}, low_memory=False)
    b1 = pd.read_csv(RES / "test_b1" / "test_scores.csv", dtype={"pid": str}, low_memory=False)
    keep = ["series_uid", "pid", "study_yr", "thickness", "y1", "y6", "F1", "F6", "n_zero_steps"]
    D = b1[keep + ["s15_l1", "s15_l6"]].merge(s2[["series_uid", "s15_l1", "s15_l6"]].rename(columns={"s15_l1": "s2_l1", "s15_l6": "s2_l6"}), on="series_uid", how="left", validate="one_to_one")
    D = D[D.thickness <= 2.5].copy(); out = dict(note="descriptive; TEST_PLAN.md section 8 (A2) + addendum")
    both = D.s15_l1.notna() & D.s2_l1.notna(); only_b1 = D.s15_l1.notna() & D.s2_l1.isna(); only_s2 = D.s15_l1.isna() & D.s2_l1.notna()
    out["coverage"] = dict(both=int(both.sum()), only_b1=int(only_b1.sum()), only_b1_y1_cancers=int(D[only_b1].y1.sum()),
                           only_step2=int(only_s2.sum()), only_step2_y1_cancers=int(D[only_s2].y1.sum()))
    C = D[both]; cb = C[C.study_yr == 0]
    out["b1_minus_step2"] = dict(E1=A.boot_diff(cb, "y1", "s15_l1", "s2_l1", rng, A.B_PRIMARY), E2=A.boot_diff(C, "y1", "s15_l1", "s2_l1", rng, A.B_PRIMARY),
                                 E3=A.boot_diff(cb, "y6", "s15_l6", "s2_l6", rng, A.B_PRIMARY))
    # S1 orientation
    prep = pd.DataFrame([r for f in sorted((cdir / "hooked").glob("*/prep_c*.json")) for r in json.loads(f.read_text())]).drop_duplicates("key", keep="last")
    prep["series_uid"] = prep.key.str.rsplit("__", n=1).str[0]
    flip = {}
    for s in A.SEEDS:
        for f in sorted((cdir / "flip").glob(f"*/{s}/test.csv")):
            for k, v in A.survival(f).items(): flip.setdefault(k, {})[s] = v
    fl = {k.rsplit("__", 1)[0]: np.mean([v[s] for s in A.SEEDS], axis=0) for k, v in flip.items() if len(v) == 3}
    flagged = set(prep.loc[prep.z_rule_flip.fillna(False).astype(bool), "series_uid"])          # review: NaN must not count as flagged
    S1 = D[D.s15_l1.notna()].copy(); S1["f_l1"] = [fl[u][0] if u in fl else l for u, l in zip(S1.series_uid, S1.s15_l1)]
    S1["f_l6"] = [fl[u][5] if u in fl else l for u, l in zip(S1.series_uid, S1.s15_l6)]
    prim = set(S1.series_uid)                                 # review: b1_flip rescored all flagged series, also those > 2.5 mm
    out["S1_orientation"] = dict(n_flagged_all_thickness=len(flagged), n_flagged_primary_scored=len(flagged & prim), n_rescored_all=len(fl),
                                 rescored_equals_flagged_all=bool(set(fl) == flagged), rescored_equals_flagged_primary=bool((set(fl) & prim) == (flagged & prim)),
                                 contrasts=contrasts(S1, rng, "f_l1", "f_l6"))
    # S2 duplicate positions
    dup_prep = set(prep.loc[prep.dicom_spacing_min.fillna(1) == 0, "series_uid"])
    S2 = D[D.s15_l1.notna()].copy(); dup = (S2.n_zero_steps.fillna(0) > 0) | S2.series_uid.isin(dup_prep)
    out["S2_without_duplicate_positions"] = dict(n_excluded=int(dup.sum()), y1_cancers_excluded=int(S2[dup].y1.sum()), contrasts=contrasts(S2[~dup], rng))
    (RES / "test_b1").mkdir(parents=True, exist_ok=True); (RES / "test_b1" / "b1_compare.json").write_text(json.dumps(out, indent=1, default=str)); print("done")


if __name__ == "__main__":
    main()
