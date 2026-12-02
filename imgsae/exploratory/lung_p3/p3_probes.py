"""Step 3 analysis (STEP3_PLAN.md): do Sybil v1's inner tokens at a LIDC-IDRI nodule encode the radiologists' findings beyond size,
density and position (H), a generic network of the same architecture (K = r3d_18, Kinetics-400) and Sybil's own scan score (L)?
Written and committed before any cloud feature exists. Ratings come from the local SR table only.
usage (venv python, from D:\\Shayan, 4 BLAS threads):
  python -I imgsae/exploratory/lung_p3/p3_probes.py <cloud copy dir with feat/> <annotations.csv> <out dir>
writes <out>/p3_probe_summary.json and <out>/p3_nodules.csv (labels, H, out-of-fold scores).
"""
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold, StratifiedGroupKFold
from sklearn.preprocessing import StandardScaler

N_REP, N_FOLD, N_PC, C_LR, B, SEED = 10, 5, 32, 1.0, 2000, 0
MARGIN, MIN_MEMBERS = 0.05, 4
H_COLS = ["log_vol", "diam", "hu_mean", "hu_std", "hu_p10", "hu_p90", "rel_z_from_top", "dist_lung_boundary_mm"]
RATINGS = ("subtlety", "calcification", "sphericity", "margin", "lobular", "spiculation", "texture", "malignancy")
# primary targets (STEP3_PLAN.md section 5): positive rule, negative rule on the reader mean; nodules between are left out
TARGETS = {"malignancy": (lambda m: m.malignancy > 3, lambda m: m.malignancy < 3),
           "spiculation": (lambda m: m.spiculation >= 2, lambda m: m.spiculation < 1.5),
           "subsolid": (lambda m: m.texture <= 3, lambda m: m.texture >= 4.5),
           "calcification": (lambda m: m.calcification > 0.5, lambda m: m.calcification == 0),
           "ill_defined_margin": (lambda m: m.margin <= 3, lambda m: m.margin >= 4)}
SECONDARY_ORDINAL = ("lobular", "sphericity", "subtlety")


def _k(s):
    m = re.match(r"(\d) out of 5", str(s)); return float(m.group(1)) if m else np.nan


MAP = {"calcification": lambda s: 0.0 if s == "Absent" else 1.0,
       "sphericity": lambda s: {"linear": 1.0, "ovoid": 3.0, "round": 5.0}.get(s, _k(s)),
       "margin": lambda s: {"Indistinct margin": 1.0, "Circumscribed margin": 5.0}.get(s, _k(s)),
       "texture": lambda s: {"non-solid pulmonary nodule": 1.0, "part-solid pulmonary nodule": 3.0, "solid pulmonary nodule": 5.0}.get(s, _k(s))}


def labels(ann_csv):
    A = pd.read_csv(ann_csv, low_memory=False).drop_duplicates("sr_series_uid")
    for c in RATINGS: A[c] = A[f"{c}_meaning"].map(MAP.get(c, _k))
    assert A[list(RATINGS)].notna().all().all(), "unmapped rating"
    g = A.groupby(["ct_series_uid", "tracking_id"])
    L = g[list(RATINGS)].mean().join(g.size().rename("n_ann")).join(g.vol_mm3.mean().rename("vol")).join(g.diam_mm.mean().rename("diam"))
    L["log_vol"] = np.log(L.vol); return L.reset_index()


def features(cdir):
    rows, T = [], {}
    for jf in sorted((cdir / "feat").glob("*.json")):
        j = json.loads(jf.read_text()); z = np.load(jf.with_suffix(".npz")); uid = j["series_uid"]
        nr = list(z["nodule_rows"]); logit1 = float(z["logit"][:, 0].mean())
        for i, f in enumerate(j["nodules"]):
            r = dict(ct_series_uid=uid, patient_id=j["patient_id"], tracking_id=f["tracking_id"], sybil_logit1=logit1, has_tokens=i in nr,
                     **{k: f.get(k) for k in ("hu_mean", "hu_std", "hu_p10", "hu_p90", "rel_z_from_top", "dist_lung_boundary_mm", "kept_frac", "excluded", "error")})
            rows.append(r)
            if i in nr:
                q = nr.index(i)
                T[(uid, f["tracking_id"])] = {k: z[k][:, q] if z[k].ndim == 3 else z[k][q] for k in ("s_l4", "s_l3", "s_l4c", "s_l3c", "k_l4", "k_l3", "k_l4c", "k_l3c")}
    return pd.DataFrame(rows), T


def _fit_predict(Xs, y, tr, te, ordinal=False):
    """Xs: list of blocks (H is block 0, unreduced; any further block is standardised + PCA(N_PC) fitted on tr)."""
    parts_tr, parts_te = [], []
    for b, X in enumerate(Xs):
        sc = StandardScaler().fit(X[tr]); a, c = sc.transform(X[tr]), sc.transform(X[te])
        if b > 0 and X.shape[1] > N_PC:
            p = PCA(N_PC, random_state=SEED).fit(a); a, c = p.transform(a), p.transform(c)
            s2 = StandardScaler().fit(a); a, c = s2.transform(a), s2.transform(c)
        parts_tr.append(a); parts_te.append(c)
    a, c = np.hstack(parts_tr), np.hstack(parts_te)
    if ordinal: return Ridge(alpha=1.0).fit(a, y[tr]).predict(c)
    return LogisticRegression(C=C_LR, max_iter=5000).fit(a, y[tr]).decision_function(c)


def oof(Xs, y, groups, ordinal=False):
    """out-of-fold scores averaged over N_REP repeats of N_FOLD patient-grouped folds (stratified by y for binary targets)."""
    acc = np.zeros(len(y));
    for rep in range(N_REP):
        if ordinal:
            u = np.unique(groups); rng = np.random.default_rng(rep); perm = dict(zip(u, rng.permutation(len(u))))
            splits = GroupKFold(N_FOLD).split(Xs[0], y, [perm[g] for g in groups])
        else:
            splits = StratifiedGroupKFold(N_FOLD, shuffle=True, random_state=rep).split(Xs[0], y, groups)
        for tr, te in splits: acc[te] += _fit_predict(Xs, y, tr, te, ordinal)
    return acc / N_REP


def auc(y, s): return float(roc_auc_score(y, s))


def boot(y, groups, scores, pairs, rng):
    """patient bootstrap of AUROC differences on fixed out-of-fold scores (conditional; no p-value)."""
    u = np.unique(groups); ix = {g: np.where(groups == g)[0] for g in u}; out = {p: [] for p in pairs}
    for _ in range(B):
        s = np.concatenate([ix[g] for g in rng.choice(u, len(u), replace=True)])
        if len(set(y[s])) < 2: continue
        a = {k: roc_auc_score(y[s], v[s]) for k, v in scores.items()}
        for p in pairs: out[p].append(a[p[0]] - a[p[1]])
    return {f"{p[0]} - {p[1]}": [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))] for p, v in out.items()}


def run_target(D, T, name, pos, neg, rng):
    M = D[pos(D) | neg(D)].reset_index(drop=True); y = pos(M).to_numpy().astype(int); g = M.patient_id.to_numpy()
    keys = list(zip(M.ct_series_uid, M.tracking_id)); H = M[H_COLS].to_numpy(float)
    blk = lambda k, m=None: np.stack([T[q][k][m] if m is not None else T[q][k] for q in keys])
    arms = {"H": [H], "H+K": [H, blk("k_l4")], "H+L": [H, M[["sybil_logit1"]].to_numpy(float)]}
    for m in range(5): arms[f"H+S{m}"] = [H, blk("s_l4", m)]
    S = {a: oof(X, y, g) for a, X in arms.items()}; A = {a: auc(y, s) for a, s in S.items()}
    base = ["H", "H+K", "H+L"]; best = max(base, key=lambda a: A[a])
    pairs = [(f"H+S{m}", b) for m in range(5) for b in base]
    ci = boot(y, g, S, pairs, rng)
    mem = []
    for m in range(5):
        d = A[f"H+S{m}"] - A[best]; lo = ci[f"H+S{m} - {best}"][0]
        mem.append(dict(member=m, auc=A[f"H+S{m}"], diff_vs_best=d, ci_vs_best=ci[f"H+S{m} - {best}"], passes=bool(d >= MARGIN and lo > 0)))
    n_pass = sum(x["passes"] for x in mem)
    res = dict(n=len(M), positives=int(y.sum()), patients=int(len(set(g))), auroc=A, best_baseline=best, members=mem, n_members_pass=n_pass,
               reading=("encoded beyond the baselines" if n_pass >= MIN_MEMBERS else "not shown"), ci_all_pairs=ci)
    # secondary (descriptive): tokens alone, layer3, centroid tokens, other PCA sizes
    sec = {}
    sec["K_alone"] = auc(y, oof([np.zeros((len(y), 1)), blk("k_l4")], y, g))
    sec["S_alone"] = [auc(y, oof([np.zeros((len(y), 1)), blk("s_l4", m)], y, g)) for m in range(5)]
    sec["layer3"] = dict(H_K3=auc(y, oof([H, blk("k_l3")], y, g)), H_S3=[auc(y, oof([H, blk("s_l3", m)], y, g)) for m in range(5)])
    sec["centroid"] = dict(H_Kc=auc(y, oof([H, blk("k_l4c")], y, g)), H_Sc=[auc(y, oof([H, blk("s_l4c", m)], y, g)) for m in range(5)])
    res["secondary"] = sec
    return res, M.assign(**{f"oof_{a}": s for a, s in S.items()}, target=name, y=y)


def main():
    cdir, ann, out = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3]); out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(SEED)
    L = labels(ann); F, T = features(cdir)
    D = L.merge(F, on=["ct_series_uid", "tracking_id"], how="left", validate="one_to_one")
    summ = dict(n_nodule_groups=len(D), n_with_features=int(D.has_tokens.fillna(False).sum()),
                n_excluded_kept_frac=int(D.excluded.notna().sum()), n_error=int(D.error.notna().sum()) if "error" in D else 0,
                n_series_missing=int(D.has_tokens.isna().sum()))
    P = D[(D.n_ann >= 3) & (D.n_ann <= 4) & (D.has_tokens == True)]   # noqa: E712
    miss = P[H_COLS].isna().any(axis=1); summ["primary_missing_H"] = int(miss.sum()); P = P[~miss].reset_index(drop=True)
    summ["primary_nodules"] = len(P); summ["primary_patients"] = int(P.patient_id.nunique())
    res, outs = {}, []
    for name, (pos, neg) in TARGETS.items():
        r, M = run_target(P, T, name, pos, neg, rng); res[name] = r; outs.append(M); print(name, r["auroc"], r["n_members_pass"], flush=True)
    summ["primary"] = res
    # secondary: ordinal ratings (Spearman of out-of-fold ridge predictions with the reader mean)
    keys = list(zip(P.ct_series_uid, P.tracking_id)); g = P.patient_id.to_numpy(); H = P[H_COLS].to_numpy(float)
    blk = lambda k, m=None: np.stack([T[q][k][m] if m is not None else T[q][k] for q in keys])
    ordr = {}
    for c in SECONDARY_ORDINAL:
        y = P[c].to_numpy(float)
        ordr[c] = dict(H=float(spearmanr(oof([H], y, g, True), y)[0]), H_K=float(spearmanr(oof([H, blk("k_l4")], y, g, True), y)[0]),
                       H_S=[float(spearmanr(oof([H, blk("s_l4", m)], y, g, True), y)[0]) for m in range(5)])
    summ["secondary_ordinal_spearman"] = ordr
    # secondary: Sybil's scan logit and the most suspicious nodule of the scan (3-4 annotations)
    Sc = P.groupby("ct_series_uid").agg(maxmal=("malignancy", "max"), logit=("sybil_logit1", "first"), pid=("patient_id", "first"))
    Sc = Sc[(Sc.maxmal > 3) | (Sc.maxmal < 3)]
    summ["secondary_scan_logit_vs_max_malignancy"] = dict(n_scans=len(Sc), positives=int((Sc.maxmal > 3).sum()), auroc=auc((Sc.maxmal > 3).astype(int), Sc.logit))
    # secondary: nodules with 1-2 annotations (own cross-validation, descriptive)
    Q = D[(D.n_ann <= 2) & (D.has_tokens == True)]; Q = Q[~Q[H_COLS].isna().any(axis=1)].reset_index(drop=True)   # noqa: E712
    lo = {}
    for name, (pos, neg) in TARGETS.items():
        M = Q[pos(Q) | neg(Q)]
        if pos(M).sum() >= 30 and neg(M).sum() >= 30:
            r, _ = run_target(M, T, name, pos, neg, rng); lo[name] = dict(n=r["n"], positives=r["positives"], auroc=r["auroc"], n_members_pass=r["n_members_pass"])
        else: lo[name] = dict(n=int(len(M)), positives=int(pos(M).sum()), note="not evaluated (< 30 per class)")
    summ["secondary_1_2_annotations"] = lo
    pd.concat(outs).to_csv(out / "p3_nodules.csv", index=False, lineterminator="\n")
    (out / "p3_probe_summary.json").write_text(json.dumps(summ, indent=1, default=float)); print(json.dumps(summ, indent=1, default=float)[:5000])


if __name__ == "__main__":
    main()
