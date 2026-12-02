"""Step 3 analysis (STEP3_PLAN.md, after the AI Studio plan review of 2 Dec): do Sybil v1's inner tokens at a LIDC-IDRI nodule encode the
radiologists' findings beyond size/density/position/acquisition (H, as smooth curves), a generic network of the same architecture
(K = r3d_18, Kinetics-400) and Sybil's own scan score (L = 6 yearly logits)? Written and committed before any cloud feature exists.
Ratings come from the local SR table only.
Probe (same for every arm): L2 logistic regression on [s_H x standardised spline(H), standardised blocks]; (C, s_H) tuned by an inner
3-fold patient-grouped CV inside every training fold. AUROC is computed within each test fold and averaged over folds and repeats.
usage (venv python, from D:\\Shayan, OMP/MKL/OPENBLAS threads 4):
  python -I imgsae/exploratory/lung_p3/p3_probes.py <cloud copy dir with feat/> <annotations.csv> <out dir>
writes <out>/p3_probe_summary.json and <out>/p3_nodules.csv.
"""
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy.stats import spearmanr
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.preprocessing import SplineTransformer, StandardScaler
from threadpoolctl import threadpool_limits

N_REP, N_REP_SEC, N_FOLD, N_INNER, B, SEED, N_JOBS = 5, 2, 5, 3, 2000, 0, 4
C_GRID, HS_GRID, A_GRID = (1e-4, 1e-3, 1e-2, 1e-1, 1.0, 10.0, 100.0), (1.0, 10.0, 30.0), (0.1, 1.0, 10.0, 100.0, 1e3, 1e4)
MARGIN, MIN_MEMBERS, CI = 0.05, 4, 99.0          # 99% intervals: 5 targets
H_SPLINE = ["log_vol", "diam", "log_area", "hu_mean", "hu_std", "hu_p10", "hu_p90", "hu_p95", "hu_p99", "hu_max", "rel_z_from_top", "dist_lung_boundary_mm"]
H_LINEAR = ["true_spacing", "pixel_spacing"]
H_COLS = H_SPLINE + H_LINEAR
RATINGS = ("subtlety", "calcification", "sphericity", "margin", "lobular", "spiculation", "texture", "malignancy")
PRIMARY_RATING = {"malignancy": "malignancy", "spiculation": "spiculation", "subsolid": "texture", "calcification": "calcification", "ill_defined_margin": "margin"}
TARGETS = {"malignancy": (lambda m: m.malignancy > 3, lambda m: m.malignancy < 3),
           "spiculation": (lambda m: m.spiculation >= 2, lambda m: m.spiculation < 1.5),
           "subsolid": (lambda m: m.texture <= 3, lambda m: m.texture >= 4.5),
           "calcification": (lambda m: m.calcification > 0.5, lambda m: m.calcification == 0),
           "ill_defined_margin": (lambda m: m.margin <= 3, lambda m: m.margin >= 4)}


def _k(s):
    m = re.match(r"(\d) out of 5", str(s)); return float(m.group(1)) if m else np.nan


MAP = {"calcification": lambda s: 0.0 if s == "Absent" else 1.0,
       "sphericity": lambda s: {"linear": 1.0, "ovoid": 3.0, "round": 5.0}.get(s, _k(s)),
       "margin": lambda s: {"Indistinct margin": 1.0, "Circumscribed margin": 5.0}.get(s, _k(s)),
       "texture": lambda s: {"non-solid pulmonary nodule": 1.0, "part-solid pulmonary nodule": 3.0, "solid pulmonary nodule": 5.0}.get(s, _k(s))}


# ------------------------------------------------------------------ data
def labels(ann_csv):
    A = pd.read_csv(ann_csv, low_memory=False).drop_duplicates("sr_series_uid")
    for c in RATINGS: A[c] = A[f"{c}_meaning"].map(MAP.get(c, _k))
    assert A[list(RATINGS)].notna().all().all(), "unmapped rating"
    assert (A.vol_mm3 > 0).all() and (A.area_mm2 > 0).all() and (A.diam_mm > 0).all(), "non-positive pylidc measure"
    g = A.groupby(["ct_series_uid", "tracking_id"])
    L = g[list(RATINGS)].mean().join(g.size().rename("n_ann")).join(g.vol_mm3.mean().rename("vol")).join(g.diam_mm.mean().rename("diam"))
    L = L.join(g.area_mm2.mean().rename("area")).join(g.patient_id.first().rename("patient_id_sr"))
    L["log_vol"], L["log_area"] = np.log(L.vol), np.log(L.area)
    return L.reset_index()


def features(cdir):
    rows, T = [], {}
    for jf in sorted((cdir / "feat").glob("*.json")):
        j = json.loads(jf.read_text()); z = np.load(jf.with_suffix(".npz")); uid = j["series_uid"]; geo = j["geo"]
        nr = [int(x) for x in z["nodule_rows"]]; lg = z["logit"].mean(0)            # ensemble mean of each yearly logit (6)
        for i, f in enumerate(j["nodules"]):
            r = dict(ct_series_uid=uid, patient_id=j["patient_id"], tracking_id=f["tracking_id"], has_tokens=i in nr,
                     true_spacing=geo["true_spacing"], pixel_spacing=geo["pixel_spacing"][0], excluded=f.get("excluded"), error=f.get("error"),
                     **{f"L{y}": float(lg[y]) for y in range(6)},
                     **{k: f.get(k) for k in ("hu_mean", "hu_std", "hu_p10", "hu_p90", "hu_p95", "hu_p99", "hu_max", "rel_z_from_top", "dist_lung_boundary_mm", "kept_frac")})
            rows.append(r)
            if i in nr:
                q = nr.index(i)
                T[(uid, f["tracking_id"])] = {k: z[k][:, q] if z[k].ndim == 3 else z[k][q] for k in ("s_l4", "s_l3", "s_l4c", "s_l3c", "k_l4", "k_l3", "k_l4c", "k_l3c")}
    return pd.DataFrame(rows), T


# ------------------------------------------------------------------ probe
def _design(H, blocks, tr, te, hs):
    """spline(H continuous, quantile knots fitted on tr) + linear H columns (acquisition; in the conditional probe also the other 4
    ratings), standardised and multiplied by hs; each block standardised on tr."""
    A, Cc = [], []
    if H is not None:                                                      # H = None: tokens alone
        sp = SplineTransformer(n_knots=4, degree=3, knots="quantile", include_bias=False).fit(H[tr][:, :len(H_SPLINE)])
        a = np.hstack([sp.transform(H[tr][:, :len(H_SPLINE)]), H[tr][:, len(H_SPLINE):]]); c = np.hstack([sp.transform(H[te][:, :len(H_SPLINE)]), H[te][:, len(H_SPLINE):]])
        s = StandardScaler().fit(a); A.append(s.transform(a) * hs); Cc.append(s.transform(c) * hs)
    for X in blocks:
        s = StandardScaler().fit(X[tr]); A.append(s.transform(X[tr])); Cc.append(s.transform(X[te]))
    return np.hstack(A), np.hstack(Cc)


def _model(ordinal, p):
    return Ridge(alpha=p) if ordinal else LogisticRegression(C=p, max_iter=5000)


def _score(model, c, ordinal):
    return model.predict(c) if ordinal else model.decision_function(c)


def _metric(y, s, ordinal):
    if ordinal: return float(spearmanr(s, y)[0])
    return float(roc_auc_score(y, s)) if len(set(y)) == 2 else np.nan


def _splits(y, groups, n, seed, ordinal):
    if not ordinal: return list(StratifiedGroupKFold(n, shuffle=True, random_state=seed).split(np.zeros(len(y)), y, groups))
    u = np.unique(groups); rng = np.random.default_rng(seed); f = dict(zip(rng.permutation(u), np.arange(len(u)) % n))
    fold = np.array([f[g] for g in groups]); return [(np.where(fold != k)[0], np.where(fold == k)[0]) for k in range(n)]


def _fit_fold(H, blocks, y, groups, tr, te, ordinal):
    """tune (penalty, s_H) by inner patient-grouped CV on tr, refit on tr, score te."""
    grid = [(p, hs) for p in (A_GRID if ordinal else C_GRID) for hs in (HS_GRID if (blocks and H is not None) else (1.0,))]
    inner = _splits(y[tr], groups[tr], N_INNER, SEED, ordinal); best, bs = None, -np.inf
    for p, hs in grid:
        v = []
        for itr, ite in inner:
            a, c = _design(H, blocks, tr[itr], tr[ite], hs); m = _model(ordinal, p).fit(a, y[tr[itr]]); v.append(_metric(y[tr[ite]], _score(m, c, ordinal), ordinal))
        sc = np.nanmean(v)
        if sc > bs: best, bs = (p, hs), sc
    a, c = _design(H, blocks, tr, te, best[1]); m = _model(ordinal, best[0]).fit(a, y[tr])
    return _score(m, c, ordinal), best


def run_arm(H, blocks, y, groups, n_rep, ordinal=False):
    """returns per (repeat, fold): test indices, scores, metric, chosen parameters."""
    jobs = [(rep, k, tr, te) for rep in range(n_rep) for k, (tr, te) in enumerate(_splits(y, groups, N_FOLD, rep, ordinal))]

    def one(rep, k, tr, te):
        with threadpool_limits(1):
            s, p = _fit_fold(H, blocks, y, groups, tr, te, ordinal)
        return dict(rep=rep, fold=k, te=te, s=s, m=_metric(y[te], s, ordinal), p=p)
    return Parallel(n_jobs=N_JOBS)(delayed(one)(*j) for j in jobs)


def _wauc(ss, sorted_pos, Wt):
    """weighted AUROC for many weight vectors at once: rows of Wt are draws, columns are test rows sorted by score ss (ascending);
    tied scores count 1/2 (as roc_auc_score)."""
    st = np.r_[0, np.where(np.diff(ss) != 0)[0] + 1]
    wp = np.add.reduceat(Wt * sorted_pos, st, axis=1); wn = np.add.reduceat(Wt * ~sorted_pos, st, axis=1); below = np.cumsum(wn, axis=1) - wn
    with np.errstate(invalid="ignore", divide="ignore"): return (wp * (below + 0.5 * wn)).sum(1) / (wp.sum(1) * wn.sum(1))


def boot_rule(y, groups, R, members, base, rng):
    """patient bootstrap of the fold-averaged AUROC with fixed out-of-fold scores (conditional); for each member, the difference to the
    best baseline is taken per draw."""
    u, gi = np.unique(groups, return_inverse=True); cnt = np.stack([np.bincount(rng.integers(0, len(u), len(u)), minlength=len(u)) for _ in range(B)])
    W = cnt[:, gi].astype(float)                                       # (B, n rows)
    A = {}
    for arm, res in R.items():
        per = []
        for f in res:
            o = np.argsort(f["s"], kind="mergesort"); te = f["te"][o]; per.append(_wauc(f["s"][o], y[te].astype(bool), W[:, te]))
        A[arm] = np.nanmean(np.stack(per), axis=0)
    bmax = np.max(np.stack([A[b] for b in base]), axis=0); lo, hi = (100 - CI) / 2, 100 - (100 - CI) / 2
    return {m: [float(np.nanpercentile(A[m] - bmax, lo)), float(np.nanpercentile(A[m] - bmax, hi))] for m in members}, \
           {f"{m} - {b}": [float(np.nanpercentile(A[m] - A[b], lo)), float(np.nanpercentile(A[m] - A[b], hi))] for m in members for b in base}


def _mean_metric(res): return float(np.nanmean([f["m"] for f in res]))


def _blk(T, keys, k, m=None):
    if m == "mean": return np.stack([T[q][k].mean(0) for q in keys])
    return np.stack([T[q][k][m] if m is not None else T[q][k] for q in keys])


def run_target(M, T, name, y, rng, n_rep=N_REP, members=True, extra=None):
    g = M.patient_id.to_numpy(); keys = list(zip(M.ct_series_uid, M.tracking_id)); H = M[H_COLS].to_numpy(float)
    Lb = M[[f"L{i}" for i in range(6)]].to_numpy(float); ex = []
    if extra is not None: H = np.hstack([H, extra])                         # conditional probe: other ratings as linear H columns (same s_H)
    arms = {"H": ex, "H+K": ex + [_blk(T, keys, "k_l4")], "H+L": ex + [Lb]}
    sarms = [f"H+S{m}" for m in range(5)] if members else ["H+Smean"]
    for a in sarms: arms[a] = ex + [_blk(T, keys, "s_l4", int(a[3:]) if a[3:].isdigit() else "mean")]
    R = {a: run_arm(H, b, y, g, n_rep) for a, b in arms.items()}; A = {a: _mean_metric(r) for a, r in R.items()}
    base = ["H", "H+K", "H+L"]; ci_max, ci_pairs = boot_rule(y, g, R, sarms, base, rng); best = max(base, key=lambda a: A[a])
    mem = []
    for a in sarms:
        d = A[a] - max(A[b] for b in base)
        mem.append(dict(arm=a, auc=A[a], diff_vs_best=d, ci99_vs_best_per_draw=ci_max[a], relative_error_reduction=d / (1 - A[best]) if A[best] < 1 else None,
                        fold_diff_sd=float(np.nanstd([f1["m"] - max(f2["m"] for f2 in [R[b][i] for b in base]) for i, f1 in enumerate(R[a])])),
                        passes=bool(d >= MARGIN and ci_max[a][0] > 0)))
    n_pass = sum(x["passes"] for x in mem)
    res = dict(n=len(M), positives=int(y.sum()), patients=int(len(set(g))), auroc_fold_mean=A, best_baseline=best, ceiling_flag=bool(A[best] > 0.90),
               members=mem, n_members_pass=n_pass, ci99_pairs=ci_pairs, chosen_params={a: [list(map(float, f["p"])) for f in r] for a, r in R.items()},
               reading=("encoded beyond the baselines" if n_pass >= MIN_MEMBERS else "not shown") if members else "descriptive")
    oofs = {}
    for a, r in R.items():
        s = np.zeros(len(y)); c = np.zeros(len(y))
        for f in r: s[f["te"]] += f["s"]; c[f["te"]] += 1
        oofs[f"oof_{a}"] = s / np.maximum(c, 1)
    return res, M.assign(target=name, y=y, **oofs)


def run_secondary_arms(M, T, y, n_rep, ordinal=False):
    """descriptive: tokens alone, layer3, highest-weight token; Sybil as the mean token over members."""
    g = M.patient_id.to_numpy(); keys = list(zip(M.ct_series_uid, M.tracking_id)); H = M[H_COLS].to_numpy(float)
    arms = {"K_alone": (None, [_blk(T, keys, "k_l4")]), "S_alone": (None, [_blk(T, keys, "s_l4", "mean")]),
            "H+K_layer3": (H, [_blk(T, keys, "k_l3")]), "H+S_layer3": (H, [_blk(T, keys, "s_l3", "mean")]),
            "H+K_top_token": (H, [_blk(T, keys, "k_l4c")]), "H+S_top_token": (H, [_blk(T, keys, "s_l4c", "mean")])}
    return {a: _mean_metric(run_arm(h, b, y, g, n_rep, ordinal)) for a, (h, b) in arms.items()}


def main():
    cdir, ann, out = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3]); out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(SEED)
    L = labels(ann); F, T = features(cdir)
    D = L.merge(F, on=["ct_series_uid", "tracking_id"], how="left", validate="one_to_one")
    ok = D.patient_id.notna(); assert (D.patient_id[ok].astype(str) == D.patient_id_sr[ok].astype(str)).all(), "patient id mismatch"
    summ = dict(n_nodule_groups=len(D), n_series_in_labels=int(D.ct_series_uid.nunique()),
                n_series_without_features=int(D[~ok].ct_series_uid.nunique()), n_nodules_without_features=int((~ok).sum()),
                n_with_tokens=int((D.has_tokens == True).sum()), n_excluded_kept_frac=int(D.excluded.map(lambda v: isinstance(v, str) and len(v) > 0).sum()),   # noqa: E712
                n_nodule_error=int(D.error.notna().sum()))
    P = D[(D.n_ann >= 3) & (D.n_ann <= 4) & (D.has_tokens == True)]                      # noqa: E712
    fin = np.isfinite(P[H_COLS].to_numpy(float)).all(1); summ["primary_missing_H"] = int((~fin).sum()); P = P[fin].reset_index(drop=True)
    summ["primary_nodules"] = len(P); summ["primary_patients"] = int(P.patient_id.nunique())
    res, outs = {}, []
    for name, (pos, neg) in TARGETS.items():
        M = P[pos(P) | neg(P)].reset_index(drop=True); y = pos(M).to_numpy().astype(int)
        r, Mo = run_target(M, T, name, y, rng); res[name] = r; outs.append(Mo); print(name, r["auroc_fold_mean"], r["n_members_pass"], flush=True)
    summ["primary"] = res
    sec = {}
    for name, (pos, neg) in TARGETS.items():                                            # descriptive arms, N_REP_SEC repeats
        M = P[pos(P) | neg(P)].reset_index(drop=True); y = pos(M).to_numpy().astype(int)
        s = run_secondary_arms(M, T, y, N_REP_SEC)
        others = [PRIMARY_RATING[t] for t in TARGETS if t != name]                       # conditional: the other 4 ratings as covariates
        rc, _ = run_target(M, T, name, y, rng, n_rep=N_REP_SEC, members=False, extra=M[others].to_numpy(float))
        s["conditional_on_other_4_ratings"] = dict(auroc=rc["auroc_fold_mean"], diff_vs_best=rc["members"][0]["diff_vs_best"], ci99=rc["members"][0]["ci99_vs_best_per_draw"])
        sec[name] = s; print("secondary", name, flush=True)
    summ["secondary_by_target"] = sec
    g = P.patient_id.to_numpy(); keys = list(zip(P.ct_series_uid, P.tracking_id)); H = P[H_COLS].to_numpy(float)
    Lb = P[[f"L{i}" for i in range(6)]].to_numpy(float); ordr = {}
    for c in RATINGS:                                                                     # full sample, no middle cases left out
        y = P[c].to_numpy(float)
        ordr[c] = {a: _mean_metric(run_arm(H, b, y, g, N_REP_SEC, ordinal=True)) for a, b in
                   (("H", []), ("H+K", [_blk(T, keys, "k_l4")]), ("H+L", [Lb]), ("H+Smean", [_blk(T, keys, "s_l4", "mean")]))}
        print("ordinal", c, ordr[c], flush=True)
    summ["secondary_ordinal_spearman_all_3_4"] = ordr
    Sc = P.groupby("ct_series_uid").agg(maxmal=("malignancy", "max"), logit=("L0", "first")); Sc = Sc[(Sc.maxmal > 3) | (Sc.maxmal < 3)]
    summ["secondary_scan_logit_vs_max_malignancy_3_4"] = dict(n_scans=len(Sc), positives=int((Sc.maxmal > 3).sum()), auroc=_metric((Sc.maxmal > 3).astype(int).to_numpy(), Sc.logit.to_numpy(), False))
    Q = D[(D.n_ann <= 2) & (D.has_tokens == True)]; Q = Q[np.isfinite(Q[H_COLS].to_numpy(float)).all(1)].reset_index(drop=True)   # noqa: E712
    lo = {}
    for name, (pos, neg) in TARGETS.items():
        M = Q[pos(Q) | neg(Q)].reset_index(drop=True)
        if pos(M).sum() >= 30 and neg(M).sum() >= 30:
            r, _ = run_target(M, T, name, pos(M).to_numpy().astype(int), rng, n_rep=N_REP_SEC, members=False)
            lo[name] = dict(n=r["n"], positives=r["positives"], auroc=r["auroc_fold_mean"], diff_vs_best=r["members"][0]["diff_vs_best"])
        else: lo[name] = dict(n=int(len(M)), positives=int(pos(M).sum()), note="not evaluated (< 30 per class)")
    summ["secondary_1_2_annotations"] = lo
    pd.concat(outs).to_csv(out / "p3_nodules.csv", index=False, lineterminator="\n")
    (out / "p3_probe_summary.json").write_text(json.dumps(summ, indent=1, default=float)); print(json.dumps(summ, indent=1, default=float)[:4000])


if __name__ == "__main__":
    main()
