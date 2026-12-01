"""Sybil-1.5 on the NLST test split (TEST_PLAN.md sections 2-3). Written and committed before any Sybil-1.5 test score exists.
usage (venv python, from D:\\Shayan):
  python -I imgsae/exploratory/lung_s15/s15_test_analysis.py <copy dir> <L2 test dir>
<copy dir>: holds hooked/test_A/... and hooked/test_B/... (`modal volume get imgsae-s15 hooked <copy dir>` on each account).
<L2 test dir>: D:\\Shayan\\imgsae_data\\lung_l2\\test (exams_test.csv with y1, y6, F1, F6, pid, study_yr, thickness, ratio, n_zero_steps;
arrays_test_main.npz with Sybil v1 logit = (n, 5 members, 6 years)).
Writes results/s15/test/test_scores.csv and test_summary.json.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import chi2
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

HERE = Path(__file__).resolve().parent
RES = HERE / "results" / "s15"
SEEDS = ("seed0", "seed1", "seed2")
B, SEED = 2000, 0


def survival(test_csv):
    t = pd.read_csv(test_csv, dtype={"accession": str})
    assert t.accession.is_unique
    return {a: np.array(str(s).strip("[]").split(), dtype=float) for a, s in zip(t.accession, t.survival)}


def load_s15(cdir):
    """per key: 6 logits per seed (all chunks); prep records."""
    L, P = {s: {} for s in SEEDS}, []
    for lst in ("test_A", "test_B"):
        for s in SEEDS:
            for f in sorted((cdir / "hooked" / lst / s).glob("c*/test.csv")):
                d = survival(f); assert not set(d) & set(L[s]), f"key scored twice ({f})"; L[s].update(d)
        for f in sorted((cdir / "hooked" / lst).glob("prep_c*.json")): P += json.loads(f.read_text())
    ks = [set(L[s]) for s in SEEDS]; assert ks[0] == ks[1] == ks[2], "seeds scored different series"
    keys = sorted(ks[0]); A = np.stack([np.stack([L[s][k] for k in keys]) for s in SEEDS])   # (3, n, 6)
    assert A.shape[2] == 6 and np.isfinite(A).all()
    S = pd.DataFrame(dict(series_uid=[k.rsplit("__", 1)[0] for k in keys], s15_l1=A[:, :, 0].mean(0), s15_l6=A[:, :, 5].mean(0),
                          s15_seed_sd_l1=A[:, :, 0].std(0, ddof=1), s15_max_y6_minus_y1=np.abs(A[:, :, 5] - A[:, :, 0]).max(0)))
    for i, s in enumerate(SEEDS): S[f"{s}_l1"] = A[i, :, 0]
    P = pd.DataFrame(P).drop_duplicates("key")
    P["rave_z"] = P.rave_original_spacing.map(lambda v: float(v[2]) if isinstance(v, list) and len(v) == 3 else np.nan)
    P["flag_geometry"] = (P.dicom_spacing_pos.fillna(0) <= 0) | ((P.rave_z - P.dicom_spacing_pos).abs() > 0.01) | P.rave_z.isna()
    P["series_uid"] = P.key.str.rsplit("__", n=1).str[0]
    return S.merge(P[["series_uid", "rave_z", "dicom_spacing_pos", "flag_geometry", "instance_monotonic"]], on="series_uid", how="left", validate="one_to_one")


def auc(y, s):
    return float(roc_auc_score(y, s)) if len(set(y)) == 2 else np.nan


def boot_diff(D, y, a, b, rng):
    """participant bootstrap of AUROC(a) - AUROC(b) on rows of D (resample participants, keep all their rows)."""
    D = D[D[y].notna()]; pids = D.pid.unique(); g = {p: ix for p, ix in D.groupby("pid").indices.items()}
    yv, av, bv = D[y].to_numpy(), D[a].to_numpy(), D[b].to_numpy(); out = []
    for _ in range(B):
        ix = np.concatenate([g[p] for p in rng.choice(pids, len(pids), replace=True)])
        if len(set(yv[ix])) == 2: out.append(roc_auc_score(yv[ix], av[ix]) - roc_auc_score(yv[ix], bv[ix]))
    out = np.array(out); est = auc(yv, av) - auc(yv, bv)
    p = float(min(1.0, 2 * min((out <= 0).mean(), (out >= 0).mean())))
    return dict(n=int(len(D)), cancers=int(D[y].sum()), auc_a=auc(yv, av), auc_b=auc(yv, bv), diff=float(est),
                ci=[float(np.percentile(out, 2.5)), float(np.percentile(out, 97.5))], p_boot=p, valid_draws=int(len(out)))


def added_value(D, y, f, s, rng):
    """X1 M3/M4: logistic f + s cross-fitted with 10 participant folds (seed 0); AUROC(combination) - AUROC(f) with a bootstrap
    interval over participants; 1-df likelihood-ratio test of s given f (in-sample)."""
    D = D[D[y].notna()].copy(); pids = np.array(sorted(D.pid.unique())); r = np.random.default_rng(SEED); r.shuffle(pids)
    fold = {p: i % 10 for i, p in enumerate(pids)}; D["fold"] = D.pid.map(fold); D["oof"] = np.nan
    for k in range(10):
        tr, te = D.fold != k, D.fold == k
        m = LogisticRegression(C=1e6, max_iter=1000).fit(D.loc[tr, [f, s]], D.loc[tr, y]); D.loc[te, "oof"] = m.decision_function(D.loc[te, [f, s]])
    res = boot_diff(D, y, "oof", f, rng)
    m0 = LogisticRegression(C=1e6, max_iter=1000).fit(D[[f]], D[y]); m1 = LogisticRegression(C=1e6, max_iter=1000).fit(D[[f, s]], D[y])
    def ll(m, X):
        p = np.clip(m.predict_proba(X)[:, 1], 1e-12, 1 - 1e-12); yy = D[y].to_numpy(); return float(np.sum(yy * np.log(p) + (1 - yy) * np.log(1 - p)))
    lr = 2 * (ll(m1, D[[f, s]]) - ll(m0, D[[f]]))
    res.update(lr_stat=lr, lr_p=float(chi2.sf(lr, 1)), coef_s=float(m1.coef_[0][1])); return res


def h7(Dall, col, rng, only_non_ge=False):
    """frozen H7 form: Δcol between consecutive screens of a participant = a + b x Δstretched + c x ΔF1 (OLS); participant bootstrap."""
    D = Dall.sort_values(["pid", "study_yr"]); rows = []
    for pid, g in D.groupby("pid"):
        g = g.set_index("study_yr")
        for t in (0, 1):
            if t in g.index and t + 1 in g.index:
                a, b = g.loc[t], g.loc[t + 1]
                if only_non_ge and ("GE" in str(a.maker).upper() or "GE" in str(b.maker).upper()): continue
                rows.append(dict(pid=pid, d=b[col] - a[col], ds=float(b.stretched) - float(a.stretched), dF=b.F1 - a.F1))
    R = pd.DataFrame(rows)
    if len(R) < 30 or R.ds.abs().sum() < 30: return dict(n_pairs=int(len(R)), n_changed=int((R.ds != 0).sum()) if len(R) else 0, note="not evaluated (< 30)")
    def fit(X): M = np.column_stack([np.ones(len(X)), X.ds, X.dF]); return np.linalg.lstsq(M, X.d.to_numpy(), rcond=None)[0][1]
    pids = R.pid.unique(); g = {p: ix for p, ix in R.groupby("pid").indices.items()}; bs = []
    for _ in range(B):
        ix = np.concatenate([g[p] for p in rng.choice(pids, len(pids), replace=True)]); X = R.iloc[ix]
        if (X.ds != 0).sum() >= 2: bs.append(fit(X))
    return dict(n_pairs=int(len(R)), n_changed=int((R.ds != 0).sum()), b=float(fit(R)), ci=[float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))])


def main():
    cdir, tdir = Path(sys.argv[1]), Path(sys.argv[2]); rng = np.random.default_rng(SEED)
    E = pd.read_csv(tdir / "exams_test.csv", low_memory=False, dtype={"pid": str})
    assert len(E) == 6715 and E.series_uid.is_unique
    z = np.load(tdir / "arrays_test_main.npz", allow_pickle=True)
    v1 = pd.DataFrame(dict(series_uid=z["series_uid"].astype(str), v1_l1=z["logit"][:, :, 0].mean(1), v1_l6=z["logit"][:, :, 5].mean(1)))
    mk = pd.concat([pd.read_csv(RES / f"test_{h}_cloud.csv", usecols=["series_uid", "maker"]) for h in ("A", "B")])
    S = load_s15(cdir)
    D = E[["series_uid", "pid", "study_yr", "thickness", "ratio", "n_zero_steps", "y1", "y6", "F1", "F6"]].merge(v1, on="series_uid", how="left", validate="one_to_one")
    D = D.merge(mk, on="series_uid", how="left", validate="one_to_one").merge(S, on="series_uid", how="left", validate="one_to_one")
    D["stretched"] = (D.ratio > 0) & (D.ratio <= 0.65)
    out = dict(n_exams=len(D), n_scored=int(D.s15_l1.notna().sum()), n_le_2p5=int((D.thickness <= 2.5).sum()),
               n_le_2p5_scored=int(((D.thickness <= 2.5) & D.s15_l1.notna()).sum()))
    P = D[(D.thickness <= 2.5)]
    assert P.s15_l1.notna().mean() >= 0.98, "STOP RULE: more than 2% of the primary population has no Sybil-1.5 score"
    P = P[P.s15_l1.notna()]; base = P[P.study_yr == 0]
    prim = dict(E1=boot_diff(base, "y1", "s15_l1", "F1", rng), E2=boot_diff(P, "y1", "s15_l1", "F1", rng), E3=boot_diff(base, "y6", "s15_l6", "F6", rng))
    ps = sorted(prim, key=lambda k: prim[k]["p_boot"]); m = len(ps); run = 0.0
    for i, k in enumerate(ps): run = max(run, min(1.0, (m - i) * prim[k]["p_boot"])); prim[k]["p_holm"] = run
    for k, r in prim.items():
        r["reading"] = "Sybil-1.5 better than the form" if r["ci"][0] > 0 else ("the form better" if r["ci"][1] < 0 else "no clear difference")
    out["primary"] = prim
    out["added_value"] = dict(y1_all=added_value(P, "y1", "F1", "s15_l1", rng), y6_baseline=added_value(base, "y6", "F6", "s15_l6", rng))
    out["vs_sybil_v1"] = dict(E1=boot_diff(base, "y1", "s15_l1", "v1_l1", rng), E2=boot_diff(P, "y1", "s15_l1", "v1_l1", rng),
                              E3=boot_diff(base, "y6", "s15_l6", "v1_l6", rng))
    fl = P.flag_geometry.fillna(True).astype(bool); Pn = P[~fl]; bn = Pn[Pn.study_yr == 0]
    out["flags"] = dict(n_flagged=int(fl.sum()), n_dup_positions=int((P.n_zero_steps > 0).sum()), flagged_with_dup=int((fl & (P.n_zero_steps > 0)).sum()),
                        flagged_uids=P.loc[fl, "series_uid"].tolist()[:200],
                        sensitivity_without_flagged=dict(E1=boot_diff(bn, "y1", "s15_l1", "F1", rng), E2=boot_diff(Pn, "y1", "s15_l1", "F1", rng),
                                                         E3=boot_diff(bn, "y6", "s15_l6", "F6", rng)))
    T = D[(D.thickness > 2.5) & D.s15_l1.notna()]
    out["thick_audit"] = dict(n=int(len(T)), y1_cancers=int(T.y1.sum()), y6_cancers_baseline=int(T[T.study_yr == 0].y6.sum()),
                              auroc_y1=dict(s15=auc(T.dropna(subset=["y1"]).y1, T.dropna(subset=["y1"]).s15_l1), v1=auc(T.dropna(subset=["y1"]).y1, T.dropna(subset=["y1"]).v1_l1),
                                            form=auc(T.dropna(subset=["y1"]).y1, T.dropna(subset=["y1"]).F1)))
    Ds = D[D.s15_l1.notna()]
    out["h7_analogue"] = dict(s15_all=h7(Ds, "s15_l1", rng), v1_all_same_pairs=h7(Ds, "v1_l1", rng),
                              s15_non_ge=h7(Ds, "s15_l1", rng, True), v1_non_ge_same_pairs=h7(Ds, "v1_l1", rng, True),
                              note="stretched = 0 < spacing/thickness <= 0.65 (O2 rule); frozen test H7 counted ratio 0 as stretched")
    out["six_year"] = dict(max_abs_y6_minus_y1=float(Ds.s15_max_y6_minus_y1.max()), mean_between_seed_sd_l1=float(Ds.s15_seed_sd_l1.mean()))
    (RES / "test").mkdir(parents=True, exist_ok=True)
    D.to_csv(RES / "test" / "test_scores.csv", index=False, lineterminator="\n")
    (RES / "test" / "test_summary.json").write_text(json.dumps(out, indent=1, default=str)); print(json.dumps(out, indent=1, default=str)[:6000])


if __name__ == "__main__":
    main()
