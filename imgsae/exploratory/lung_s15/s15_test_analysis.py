"""Sybil-1.5 on the NLST test split (TEST_PLAN.md sections 2-3). Written and committed before any Sybil-1.5 test score exists.
usage (venv python, from D:\\Shayan):
  python -I imgsae/exploratory/lung_s15/s15_test_analysis.py <copy dir> <L2 test dir>
<copy dir>: holds hooked/test_A/... and hooked/test_B/... (`modal volume get imgsae-s15 hooked <copy dir>` on each account).
<L2 test dir>: D:\\Shayan\\imgsae_data\\lung_l2\\test (exams_test.csv with y1, y6, F1, F6, pid, study_yr, thickness, ratio, n_zero_steps;
arrays_test_main.npz with Sybil v1 logit = (n, 5 members, 6 years)).
Writes results/s15/test/test_scores.csv and test_summary.json (or to an optional third argument, the output folder: TEST_PLAN.md A2 / B1).
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import chi2, norm
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

HERE = Path(__file__).resolve().parent
RES = HERE / "results" / "s15"
SEEDS = ("seed0", "seed1", "seed2")
B, B_PRIMARY, SEED = 2000, 10000, 0   # amendment A1: 10,000 draws for E1-E3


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
                          s15_seed_sd_l1=A[:, :, 0].std(0, ddof=1), s15_ens_abs_y6_minus_y1=np.abs(A[:, :, 5].mean(0) - A[:, :, 0].mean(0)),
                          s15_seedmax_abs_y6_minus_y1=np.abs(A[:, :, 5] - A[:, :, 0]).max(0)))
    for i, s in enumerate(SEEDS): S[f"{s}_l1"] = A[i, :, 0]; S[f"{s}_l6"] = A[i, :, 5]
    P = pd.DataFrame(P).drop_duplicates("key", keep="last")
    P["rave_z"] = P.rave_original_spacing.map(lambda v: float(v[2]) if isinstance(v, list) and len(v) == 3 else np.nan)
    P["flag_geometry"] = (P.dicom_spacing_pos.fillna(0) <= 0) | ((P.rave_z - P.dicom_spacing_pos).abs() > 0.01) | P.rave_z.isna()
    P["series_uid"] = P.key.str.rsplit("__", n=1).str[0]
    return S, P[["series_uid", "rave_z", "dicom_spacing_pos", "flag_geometry", "instance_monotonic"]]


def auc(y, s):
    return float(roc_auc_score(y, s)) if len(set(y)) == 2 else np.nan


def boot_diff(D, y, a, b, rng, n_boot=B):
    """participant bootstrap of AUROC(a) - AUROC(b) on rows of D (resample participants, keep all their rows)."""
    D = D[D[y].notna()]; pids = D.pid.unique(); g = {p: ix for p, ix in D.groupby("pid").indices.items()}
    yv, av, bv = D[y].to_numpy(), D[a].to_numpy(), D[b].to_numpy(); out = []
    for _ in range(n_boot):
        ix = np.concatenate([g[p] for p in rng.choice(pids, len(pids), replace=True)])
        if len(set(yv[ix])) == 2: out.append(roc_auc_score(yv[ix], av[ix]) - roc_auc_score(yv[ix], bv[ix]))
    out = np.array(out); est = auc(yv, av) - auc(yv, bv)
    p = float(min(1.0, 2 * (min((out <= 0).sum(), (out >= 0).sum()) + 1) / (len(out) + 1)))   # A1: +1 correction
    return dict(n=int(len(D)), cancers=int(D[y].sum()), auc_a=auc(yv, av), auc_b=auc(yv, bv), diff=float(est),
                ci=[float(np.percentile(out, 2.5)), float(np.percentile(out, 97.5))], p_boot=p, valid_draws=int(len(out)))


def _logit_fit(X, y):
    m = LogisticRegression(C=1e6, max_iter=2000).fit(X, y); return m


def cluster_wald(D, y, cols, test_col, cluster="pid"):
    """logistic regression y ~ cols with a participant-clustered (sandwich) covariance; Wald z and p for test_col (A1: exams of one
    participant are not independent)."""
    X = np.column_stack([np.ones(len(D))] + [D[c].to_numpy(float) for c in cols]); yy = D[y].to_numpy(float)
    m = _logit_fit(X[:, 1:], yy); beta = np.r_[m.intercept_, m.coef_[0]]
    p = 1 / (1 + np.exp(-X @ beta)); H = (X * (p * (1 - p))[:, None]).T @ X; Hi = np.linalg.inv(H)
    sc = X * (yy - p)[:, None]; G = pd.DataFrame(sc).groupby(D[cluster].to_numpy()).sum().to_numpy(); ng = len(G)
    V = Hi @ (G.T @ G) @ Hi * ng / (ng - 1); j = 1 + cols.index(test_col); z = beta[j] / np.sqrt(V[j, j])
    return dict(coef=float(beta[j]), se_cluster=float(np.sqrt(V[j, j])), z=float(z), p=float(2 * norm.sf(abs(z))), n_clusters=int(ng))


def added_value(D, y, f, s, rng, clustered):
    """X1 M3 with A1 fixes: logistic f + s cross-fitted with 10 participant folds stratified by the participant's outcome (seed 0);
    AUROC(combination) - AUROC(f) with a participant-bootstrap interval CONDITIONAL on the fixed out-of-fold scores (no p-value for this
    nested contrast). Test of s given f: clustered Wald (all screens) or the 1-df likelihood-ratio test (one exam per participant)."""
    D = D[D[y].notna()].copy(); py = D.groupby("pid")[y].max(); r = np.random.default_rng(SEED); fold = {}
    for lab in (0, 1):
        ps = np.array(sorted(py[py == lab].index)); r.shuffle(ps)
        for i, pp in enumerate(ps): fold[pp] = i % 10
    D["fold"] = D.pid.map(fold); D["oof"] = np.nan
    for k in range(10):
        tr, te = D.fold != k, D.fold == k
        m = _logit_fit(D.loc[tr, [f, s]], D.loc[tr, y]); D.loc[te, "oof"] = m.decision_function(D.loc[te, [f, s]])
    res = boot_diff(D, y, "oof", f, rng); res.pop("p_boot", None); res["note"] = "interval conditional on fixed out-of-fold scores"
    if clustered:
        res["wald_clustered"] = cluster_wald(D, y, [f, s], s)
    else:
        m0, m1 = _logit_fit(D[[f]], D[y]), _logit_fit(D[[f, s]], D[y])
        def ll(m, X):
            pp = np.clip(m.predict_proba(X)[:, 1], 1e-12, 1 - 1e-12); yy = D[y].to_numpy(); return float(np.sum(yy * np.log(pp) + (1 - yy) * np.log(1 - pp)))
        lr = 2 * (ll(m1, D[[f, s]]) - ll(m0, D[[f]])); res.update(lr_stat=lr, lr_p=float(chi2.sf(lr, 1)), coef_s=float(m1.coef_[0][1]))
    return res


def h7(Dall, col, rng, only_non_ge=False, sd_ref=None):
    """frozen H7 form (A1: <= 2.5 mm, both scans with a ratio; stretched = 0 < ratio <= 0.65 for both models; non-GE needs a known maker):
    Δcol between consecutive screens = a + b x Δstretched + c x ΔF1 (OLS); participant bootstrap; b also in units of the model's SD."""
    D = Dall[Dall.ratio.notna()].sort_values(["pid", "study_yr"])
    assert not D.duplicated(["pid", "study_yr"]).any(), "two exams of one participant in one year"
    rows = []
    for pid, g in D.groupby("pid"):
        g = g.set_index("study_yr")
        for t in (0, 1):
            if t in g.index and t + 1 in g.index:
                a, b = g.loc[t], g.loc[t + 1]
                if only_non_ge and (pd.isna(a.maker) or pd.isna(b.maker) or "GE" in str(a.maker).upper() or "GE" in str(b.maker).upper()): continue
                rows.append(dict(pid=pid, d=b[col] - a[col], ds=float(b.stretched) - float(a.stretched), dF=b.F1 - a.F1))
    R = pd.DataFrame(rows)
    if len(R) < 30 or (R.ds != 0).sum() < 30: return dict(n_pairs=int(len(R)), n_changed=int((R.ds != 0).sum()) if len(R) else 0, note="not evaluated (< 30)")
    def fit(X): M = np.column_stack([np.ones(len(X)), X.ds, X.dF]); return np.linalg.lstsq(M, X.d.to_numpy(), rcond=None)[0][1]
    pids = R.pid.unique(); g = {p: ix for p, ix in R.groupby("pid").indices.items()}; bs = []
    for _ in range(B):
        ix = np.concatenate([g[p] for p in rng.choice(pids, len(pids), replace=True)]); X = R.iloc[ix]
        if (X.ds != 0).sum() >= 2: bs.append(fit(X))
    b = float(fit(R)); out = dict(n_pairs=int(len(R)), n_changed=int((R.ds != 0).sum()), b=b, ci=[float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))])
    if sd_ref: out.update(b_per_sd=b / sd_ref, ci_per_sd=[c / sd_ref for c in out["ci"]], sd_ref=sd_ref)
    return out


def main():
    cdir, tdir = Path(sys.argv[1]), Path(sys.argv[2]); rng = np.random.default_rng(SEED)
    outd = Path(sys.argv[3]) if len(sys.argv) > 3 else RES / "test"   # TEST_PLAN.md A2 (B1): optional output folder; default unchanged
    E = pd.read_csv(tdir / "exams_test.csv", low_memory=False, dtype={"pid": str})
    assert len(E) == 6715 and E.series_uid.is_unique and not E.duplicated(["pid", "study_yr"]).any()
    z = np.load(tdir / "arrays_test_main.npz", allow_pickle=True)
    v1 = pd.DataFrame(dict(series_uid=z["series_uid"].astype(str), v1_l1=z["logit"][:, :, 0].mean(1), v1_l6=z["logit"][:, :, 5].mean(1)))
    mk = pd.concat([pd.read_csv(RES / f"test_{h}_cloud.csv", usecols=["series_uid", "maker"]).assign(half=h) for h in ("A", "B")])
    S, PR = load_s15(cdir)
    assert set(S.series_uid) <= set(E.series_uid), "scored series outside the test exams"
    D = E[["series_uid", "pid", "study_yr", "thickness", "ratio", "n_zero_steps", "y1", "y6", "F1", "F6", "s1", "s6"]].merge(v1, on="series_uid", how="left", validate="one_to_one")
    D = D.merge(mk, on="series_uid", how="left", validate="one_to_one").merge(PR, on="series_uid", how="left", validate="one_to_one")
    D = D.merge(S, on="series_uid", how="left", validate="one_to_one")
    assert D[["v1_l1", "v1_l6", "s1", "s6", "F1", "F6"]].notna().all().all() and D.half.notna().all()
    D["stretched"] = (D.ratio > 0) & (D.ratio <= 0.65)
    D["flag_geometry"] = D.flag_geometry.astype("boolean")
    le = D.thickness <= 2.5
    out = dict(n_exams=len(D), n_scored=int(D.s15_l1.notna().sum()), n_le_2p5=int(le.sum()), n_le_2p5_scored=int((le & D.s15_l1.notna()).sum()))
    # stop rule per half (A1) and what is missing
    out["coverage"] = {h: dict(n=int((le & (D.half == h)).sum()), scored=int((le & (D.half == h) & D.s15_l1.notna()).sum())) for h in ("A", "B")}
    out["coverage_all_series"] = {h: dict(n=int((D.half == h).sum()), scored=int(((D.half == h) & D.s15_l1.notna()).sum())) for h in ("A", "B")}
    for nm in ("coverage", "coverage_all_series"):
        for h, c in out[nm].items():
            assert c["scored"] >= 0.98 * c["n"], f"STOP RULE ({nm}): half {h}: {c['scored']} of {c['n']} scored"
    U = D[le & D.s15_l1.isna()]
    out["unscored"] = dict(n=int(len(U)), y1_cancers=int(U.y1.sum()), n_baseline=int((U.study_yr == 0).sum()), y1_cancers_baseline=int(U[U.study_yr == 0].y1.sum()),
                           y6_cancers_baseline=int(U[U.study_yr == 0].y6.sum()), with_prep_record=int(U.rave_z.notna().sum()), uids=U.series_uid.tolist())
    Pall = D[le]; P = Pall[Pall.s15_l1.notna()]; base = P[P.study_yr == 0]
    def _fa(X, y, f): X = X.dropna(subset=[y]); return auc(X[y], X[f])
    ball = Pall[Pall.study_yr == 0]
    out["form_on_all_vs_scored"] = dict(all_screens_y1=dict(all=_fa(Pall, "y1", "F1"), scored=_fa(P, "y1", "F1")),
                                        baseline_y1=dict(all=_fa(ball, "y1", "F1"), scored=_fa(base, "y1", "F1")),
                                        baseline_y6=dict(all=_fa(ball, "y6", "F6"), scored=_fa(base, "y6", "F6")))
    # E1 (sole primary), E2 and E3 (key secondaries)
    E1 = boot_diff(base, "y1", "s15_l1", "F1", rng, B_PRIMARY)
    E1["reading"] = "Sybil-1.5 better than the form" if E1["ci"][0] > 0 else ("the form better" if E1["ci"][1] < 0 else "no clear difference")
    E2 = boot_diff(P, "y1", "s15_l1", "F1", rng, B_PRIMARY)
    E2["reading"] = ("the form (prior scans on years 1-2) better than single-scan Sybil-1.5" if E2["ci"][1] < 0 else
                     ("single-scan Sybil-1.5 better than the form (prior scans on years 1-2)" if E2["ci"][0] > 0 else "no clear difference"))
    E3 = boot_diff(base, "y6", "s15_l6", "F6", rng, B_PRIMARY); E3["note"] = "complete-case binary AUROC (baseline screens with y6 defined)"
    E3["reading"] = "Sybil-1.5 better than the form" if E3["ci"][0] > 0 else ("the form better" if E3["ci"][1] < 0 else "no clear difference")
    out["primary_E1"] = E1; out["key_secondary"] = dict(E2=E2, E3=E3)
    out["added_value"] = dict(y1_baseline=added_value(base, "y1", "F1", "s15_l1", rng, clustered=False),
                              y1_all=added_value(P, "y1", "F1", "s15_l1", rng, clustered=True),
                              y6_baseline=added_value(base, "y6", "F6", "s15_l6", rng, clustered=False))
    out["vs_sybil_v1"] = dict(E1_raw=boot_diff(base, "y1", "s15_l1", "v1_l1", rng), E1_calibrated=boot_diff(base, "y1", "s15_l1", "s1", rng),
                              E2_raw=boot_diff(P, "y1", "s15_l1", "v1_l1", rng), E2_calibrated=boot_diff(P, "y1", "s15_l1", "s1", rng),
                              E3_raw=boot_diff(base, "y6", "s15_l6", "v1_l6", rng), E3_calibrated=boot_diff(base, "y6", "s15_l6", "s6", rng))
    fl = P.flag_geometry.fillna(True).astype(bool); Pn = P[~fl]; bn = Pn[Pn.study_yr == 0]
    out["flags"] = dict(n_flagged=int(fl.sum()), n_flagged_all_incl_unscored=int(Pall.flag_geometry.fillna(True).astype(bool).sum()),
                        n_dup_positions_all=int((Pall.n_zero_steps > 0).sum()), n_dup_positions_scored=int((P.n_zero_steps > 0).sum()),
                        flagged_with_dup_scored=int((fl & (P.n_zero_steps > 0)).sum()),
                        n_instance_not_monotonic_all=int((Pall.instance_monotonic == False).sum()), n_instance_not_monotonic_scored=int((P.instance_monotonic == False).sum()),  # noqa: E712
                        flagged_uids=P.loc[fl, "series_uid"].tolist(),
                        sensitivity_without_flagged=dict(E1=boot_diff(bn, "y1", "s15_l1", "F1", rng), E2=boot_diff(Pn, "y1", "s15_l1", "F1", rng),
                                                         E3=boot_diff(bn, "y6", "s15_l6", "F6", rng)))
    Tall = D[D.thickness > 2.5]; T = Tall[Tall.s15_l1.notna()]; T1 = T.dropna(subset=["y1"]); T6 = T[(T.study_yr == 0)].dropna(subset=["y6"])
    out["thick_audit"] = dict(n_total=int(len(Tall)), n_scored=int(len(T)), y1_cancers=int(T1.y1.sum()), y6_cancers_baseline=int(T6.y6.sum()),
                              auroc_y1=dict(s15=auc(T1.y1, T1.s15_l1), v1=auc(T1.y1, T1.v1_l1), form=auc(T1.y1, T1.F1)),
                              auroc_y6_baseline=dict(s15=auc(T6.y6, T6.s15_l6), v1=auc(T6.y6, T6.v1_l6), form=auc(T6.y6, T6.F6)))
    sd15, sdv1 = float(P.s15_l1.std(ddof=1)), float(P.v1_l1.std(ddof=1))
    out["h7_analogue"] = dict(s15_all=h7(P, "s15_l1", rng, sd_ref=sd15), v1_all_same_pairs=h7(P, "v1_l1", rng, sd_ref=sdv1),
                              s15_non_ge=h7(P, "s15_l1", rng, True, sd_ref=sd15), v1_non_ge_same_pairs=h7(P, "v1_l1", rng, True, sd_ref=sdv1),
                              note="<= 2.5 mm; stretched = 0 < spacing/thickness <= 0.65 for both models (the frozen test H7 counted ratio 0 as stretched, b = +0.311)")
    Sc = D[D.s15_l1.notna()]                                # all scored exams (any thickness), plan 3.6
    out["six_year"] = dict(n=int(len(Sc)), max_ens_abs_y6_minus_y1=float(Sc.s15_ens_abs_y6_minus_y1.max()), max_seed_abs_y6_minus_y1=float(Sc.s15_seedmax_abs_y6_minus_y1.max()),
                           mean_between_seed_sd_l1=float(Sc.s15_seed_sd_l1.mean()))
    outd.mkdir(parents=True, exist_ok=True)
    D.to_csv(outd / "test_scores.csv", index=False, lineterminator="\n")
    (outd / "test_summary.json").write_text(json.dumps(out, indent=1, default=str)); print(json.dumps(out, indent=1, default=str)[:6000])


if __name__ == "__main__":
    main()