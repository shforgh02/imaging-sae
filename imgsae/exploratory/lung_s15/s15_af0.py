"""AF0 (AF0_PLAN.md, 3 Dec 2026; NLST dev only, exploratory): can Sybil-1.5's native fine token at the most suspicious spot predict the
form's nodule items (NLST radiologist records), beyond simple measures at the same spot? Committed before it was run.
usage (venv python -I, from D:\\Shayan, 4 BLAS threads):
  python -I imgsae/exploratory/lung_s15/s15_af0.py <fine copy dir (maps, prep, mask)> <NLST tables dir>
writes results/s15/fine/af0_summary.json and af0_scans.csv
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import ndimage
from scipy.stats import spearmanr
from sklearn.linear_model import Ridge
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import s15_fine_analysis as F  # noqa: E402

OUT = HERE / "results" / "s15" / "fine"
ALPHAS = (1e-1, 1.0, 1e1, 1e2, 1e3, 1e4)
N_REP, N_FOLD, MIN_CLASS = 5, 5, 8


def load(copy, k):
    with np.load(copy / "maps" / f"{k}.npz") as zz: z = {n: zz[n] for n in ("fine", "hu_mean", "hu_sd", "frac_lung", "frac_soft", "depth_rve")}
    d = int(z["depth_rve"]); return z, F.in_scan(d, F.depth_pad(d))


def ground_truth(tables, keys, PID, YR):
    ctab = pd.read_csv(tables / "nlst_780_ctab_idc_20210527.csv", low_memory=False)
    nod = ctab[ctab.sct_ab_desc == 51].copy(); nod["sct_long_dia"] = nod.sct_long_dia.fillna(4.0)
    nod = nod.sort_values("sct_long_dia", ascending=False); big = nod.groupby(["pid", "study_yr"]).first(); n = nod.groupby(["pid", "study_yr"]).size()
    rows = []
    for k in keys:
        t = (int(PID[k]), int(YR[k])); r = dict(key=k, n_nod=int(n.get(t, 0)), any_nod=float(n.get(t, 0) > 0))
        if t in big.index:
            b = big.loc[t]; r.update(max_dia=float(b.sct_long_dia), att=b.sct_pre_att, margin=b.sct_margins, lobe=b.sct_epi_loc)
        rows.append(r)
    G = pd.DataFrame(rows).set_index("key")
    for c in ("att", "margin", "lobe", "max_dia"):
        if c not in G: G[c] = np.nan
    G["solid"] = np.where(G.att == 1, 1.0, np.where(G.att.isin([2, 3]), 0.0, np.nan))
    G["spic"] = np.where(G.margin == 1, 1.0, np.where(G.margin.isin([2, 3]), 0.0, np.nan))
    G["poor"] = np.where(G.margin == 3, 1.0, np.where(G.margin.isin([1, 2]), 0.0, np.nan))
    G["upper"] = np.where(G.lobe.isin([1, 4]), 1.0, np.where(G.lobe.isin([2, 3, 5, 6]), 0.0, np.nan))
    return G


def finder_weights(m):
    sc, lr = m.named_steps["standardscaler"], m.named_steps["logisticregression"]
    return lr.coef_[0] / sc.scale_, float(lr.intercept_[0] - (lr.coef_[0] * sc.mean_ / sc.scale_).sum())


def top_spot(z, ins, w, b):
    body = F.body_of(z, ins)
    if not body.any(): return None, None
    s = z["fine"].reshape(z["fine"].shape[0], -1).T.astype(np.float64) @ w + b; s[~body] = -np.inf; t = int(np.argmax(s))
    return t, float(s[t])


def features(z, ins, t, score):
    ctx = F.context(z, ins); a0, a1, a2 = np.unravel_index(t, F.NATIVE)
    dense = ((z["hu_mean"].astype(np.float32) > -500) & ins.reshape(F.NATIVE)); lab, _ = ndimage.label(dense)
    lt = lab.reshape(-1)[t]; blob = int((lab == lt).sum()) if lt > 0 else 0
    h = [float(z[n].reshape(-1)[t]) for n in ("hu_mean", "hu_sd", "frac_lung", "frac_soft")] + [ctx[n][t] for n in ("n_hu_mean", "n_frac_lung", "b_hu_mean", "b_frac_lung")]
    h += [a0 / 31.0, a1 / 31.0, a2 / 63.0, np.log1p(blob), score]
    H = np.array(h); return np.concatenate([H, H ** 2]), z["fine"].reshape(z["fine"].shape[0], -1)[:, t].astype(np.float32), blob


def fit_ridge(X, y, seed):
    best, ba = -np.inf, ALPHAS[0]
    for a in ALPHAS:
        s = []
        for tr, te in F.grouped_folds(np.arange(len(y)), 3, seed):
            m = make_pipeline(StandardScaler(), Ridge(alpha=a)); m.fit(X[tr], y[tr]); s.append(-np.mean((m.predict(X[te]) - y[te]) ** 2))
        if np.mean(s) > best: best, ba = float(np.mean(s)), a
    m = make_pipeline(StandardScaler(), Ridge(alpha=ba)); m.fit(X, y); return m


def cv(X, y, binary):
    """out-of-fold predictions pooled per repeat (one scan per participant); AUROC or Spearman per repeat, mean over repeats."""
    vals = []
    for rep in range(N_REP):
        p = np.full(len(y), np.nan)
        for k, (tr, te) in enumerate(F.grouped_folds(np.arange(len(y)), N_FOLD, 500 + rep)):
            if binary:
                if len(np.unique(y[tr])) < 2: continue
                m, _ = F.fit_lr(X[tr], y[tr], np.arange(len(tr)), 600 + 10 * rep + k); p[te] = m.decision_function(X[te])
            else:
                m = fit_ridge(X[tr], y[tr], 600 + 10 * rep + k); p[te] = m.predict(X[te])
        ok = ~np.isnan(p)
        vals.append(roc_auc_score(y[ok], p[ok]) if binary else spearmanr(y[ok], p[ok]).correlation)
    return float(np.mean(vals)), [float(v) for v in vals]


def main():
    copy, tables = Path(sys.argv[1]), Path(sys.argv[2])
    L = pd.read_csv(F.LIST); PID, YR = dict(zip(L.key, L.pid)), dict(zip(L.key, L.study_yr))
    box = [k for k in L[L.group == "box"].key if (copy / "prep" / f"{k}.json").exists()]; ctrl = list(L[L.group == "ctrl"].key)
    G = ground_truth(tables, box + ctrl, PID, YR)
    # spots: out-of-fold finder for cancer scans (Q2c folds), the full finder for controls (never trained on them)
    spot = {}
    for tr, te in F.grouped_folds(np.array([PID[k] for k in box]), F.N_FOLD, 1000):
        Xs, ys, gs = [], [], []
        for i in tr:
            k = box[i]; z, ins = load(copy, k); mm, _ = F.load_mask(copy, k, int(z["depth_rve"])); cov = F.coverage(mm)[0]
            rng = np.random.default_rng(F.seed_of(k) + 7); pos = F.positives(z, cov, k, ins); nc = np.flatnonzero((cov.reshape(-1) == 0) & F.body_of(z, ins))
            neg = rng.choice(nc, min(20 * max(len(pos), 1), len(nc)), replace=False); idx = np.concatenate([pos, neg])
            Xs.append(z["fine"].reshape(z["fine"].shape[0], -1)[:, idx].T.astype(np.float32)); ys.append(np.r_[np.ones(len(pos)), np.zeros(len(neg))]); gs.append(np.full(len(idx), i))
        m, _ = F.fit_lr(np.concatenate(Xs), np.concatenate(ys), np.concatenate(gs), 3000); w, b = finder_weights(m)
        for i in te:
            k = box[i]; z, ins = load(copy, k); spot[k] = top_spot(z, ins, w, b)
    fz = np.load(OUT / "finder_v1.npz"); wf, bf = fz["w"], float(fz["b"])
    for k in ctrl:
        z, ins = load(copy, k); spot[k] = top_spot(z, ins, wf, bf)
    rows, Hs, Ss, keys = [], [], [], []
    for k in box + ctrl:
        t, s = spot[k]
        if t is None: rows.append(dict(key=k, group="box" if k in box else "ctrl", spot=None)); continue
        z, ins = load(copy, k); h, sv, blob = features(z, ins, t, s); Hs.append(h); Ss.append(sv); keys.append(k)
        r = dict(key=k, group="box" if k in box else "ctrl", spot=t, score=s, blob=blob, spot_hu=float(z["hu_mean"].reshape(-1)[t]))
        if k in box:
            mm, _ = F.load_mask(copy, k, int(z["depth_rve"])); r["spot_in_box"] = bool(F.coverage(mm)[0].reshape(-1)[t] > 0)
        rows.append(r)
    H, S = np.stack(Hs), np.stack(Ss); idx = {k: i for i, k in enumerate(keys)}
    T = pd.DataFrame(rows).set_index("key").join(G); out = dict(n_scans=len(keys), n_without_spot=int(T.spot.isna().sum()),
                                                                spot_in_box_cancer=float(T[T.group == "box"].spot_in_box.mean()))
    items = [("max_dia", "box_nod", False), ("solid", "box_nod", True), ("spic", "box_nod", True), ("poor", "box_nod", True), ("upper", "box_nod", True),
             ("any_nod", "all", True), ("n_nod", "all", False), ("any_nod", "ctrl", True)]
    res = {}
    for item, pop, binary in items:
        sel = [k for k in keys if (pop == "all") or (pop == "ctrl" and k in ctrl) or (pop == "box_nod" and k in box and G.loc[k, "n_nod"] > 0)]
        sel = [k for k in sel if pd.notna(G.loc[k, item])]; y = G.loc[sel, item].to_numpy(float); ii = [idx[k] for k in sel]
        name = f"{item} ({pop})"; r = dict(n=len(sel))
        if binary:
            r["n_pos"] = int(y.sum()); r["n_neg"] = int(len(y) - y.sum())
            if min(r["n_pos"], r["n_neg"]) < MIN_CLASS: r["reading"] = "too few"; res[name] = r; continue
        for mn, X in (("H", H[ii]), ("S", S[ii]), ("H+S", np.hstack([H[ii], S[ii]]))): r[mn], r[f"{mn}_reps"] = cv(X, y, binary)
        r["gain"] = r["H+S"] - r["H"]; thr = 0.05 if binary else 0.10
        r["reading"] = ("Sybil adds" if r["gain"] >= thr else "Sybil does not add") + ("; Sybil alone usable" if r["S"] >= (0.75 if binary else 0.5) else "")
        res[name] = r
    out["items"] = res; out["note"] = "AF0, dev only, exploratory; cancers are outcome-selected large last-year tumours; see AF0_PLAN.md"
    T.to_csv(OUT / "af0_scans.csv", lineterminator="\n"); (OUT / "af0_summary.json").write_text(json.dumps(out, indent=1, default=float))
    print("done")


if __name__ == "__main__":
    main()
