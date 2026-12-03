"""Fine-map pilot analysis (FINE_PILOT_PLAN.md sections 5-7; NLST dev only, exploratory). Written and tested on synthetic maps
(--selftest: a planted tumour direction and planted attention must be found, absent signals must not) before the real maps existed.
usage (venv python -I, from D:\\Shayan, 4 BLAS threads):
  python -I imgsae/exploratory/lung_s15/s15_fine_analysis.py <copy dir> <A2 V2_lz4 seed0 test.csv> [<out dir>]
  python -I imgsae/exploratory/lung_s15/s15_fine_analysis.py --selftest
copy dir = a copy of the volume's fine/ folder: maps/, mask/, prep/, qc/, score/<chunk>/(test.csv, full_rec.json, ids.npz).
writes <out dir> (default results/s15/fine/): fine_summary.json, fine_scans.csv, fine_q2.csv, overlays/*.png
"""
import hashlib
import json
import struct
import sys
import tempfile
import zlib
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

HERE = Path(__file__).resolve().parent
LIST = HERE / "results" / "s15" / "fine_cloud.csv"
NATIVE = (32, 32, 64); KERNEL = (8, 8, 4)
KS = (128, 256, 512); CS = (1e-3, 1e-2, 1e-1, 1.0); N_FOLD, N_REP = 5, 5
POS_COV, BODY_HU, MAX_POS, NEG_PER_POS = 0.5, -950.0, 100, 10


def seed_of(s): return int(hashlib.md5(s.encode()).hexdigest()[:8], 16)


# ------------------------------------------------------------------------------------------------------------------- loading
def load_ids(copy):
    fs = sorted((copy / "score").glob("*/ids.npz")); assert fs, "no ids.npz"
    z = [np.load(f) for f in fs]
    for o in z[1:]:
        assert all(np.array_equal(z[0][k], o[k]) for k in z[0].files), "ids differ between chunks"
    z = z[0]; native = tuple(int(v) for v in z["native"]); assert native == NATIVE, native
    blk = z["blk"].tolist(); out = dict(act0=z["act_s0"].reshape(-1))
    for s in (1, 2):
        f = blk[s]; sh = [native[j] // f[j] for j in range(3)]
        c = np.unravel_index(z[f"act_s{s}"].reshape(-1), native)
        out[f"act{s}"] = np.ravel_multi_index([c[j] // f[j] for j in range(3)], sh); out[f"sh{s}"] = sh
    out["kept"] = np.zeros(int(np.prod(NATIVE)), bool); out["kept"][out["act0"]] = True
    return out


def load_mask(copy, key, depth):
    z = np.load(copy / "mask" / f"{key}.npz"); sh = tuple(int(v) for v in z["shape"])
    m = np.unpackbits(z["packed"])[: int(np.prod(sh))].reshape(sh).astype(bool)
    assert sh[0] == depth and sh[1:] == (256, 256), (key, sh, depth)
    pad = (256 - depth) // 2; mm = np.zeros((256, 256, 256), bool); mm[pad:pad + depth] = m
    return mm, pad


def coverage(mm):
    c = mm.reshape(NATIVE[0], KERNEL[0], NATIVE[1], KERNEL[1], NATIVE[2], KERNEL[2]).mean((1, 3, 5))
    return c, c.reshape(8, 4, 8, 4, 16, 4).mean((1, 3, 5)), c.reshape(2, 16, 2, 16, 4, 16).mean((1, 3, 5))


def attention(z, ids):
    a = (z["att_vol1"][:, None, None] * z["att_img1"]).astype(np.float64)
    nat = np.zeros(int(np.prod(NATIVE))); np.add.at(nat, ids["act0"], a.reshape(-1))
    return a, nat


# ------------------------------------------------------------------------------------------------------------------- Q1 per scan
def q1_scan(z, ids, cov, covm, covc):
    a, nat = attention(z, ids); kept = ids["kept"]; touch = (cov > 0).reshape(-1)
    r = dict(att_sum=float(a.sum()), box_touches_kept=bool((touch & kept).any()), n_touch=int(touch.sum()), n_touch_kept=int((touch & kept).sum()))
    r["share"] = float(nat[touch].sum()); r["share_cw"] = float((nat * cov.reshape(-1)).sum())
    r["chance"] = float(touch[kept].mean()); r["chance_cw"] = float(cov.reshape(-1)[kept].mean())
    r["enrichment"] = r["share"] / r["chance"] if r["chance"] > 0 else None
    order = np.argsort(-nat, kind="stable"); r["top1_hit"] = bool(touch[order[0]])
    for k in KS: r[f"top{k}_capture"] = bool(touch[order[:k]].any())
    ma = z["max_arg"].astype(np.int64); C = len(ma) // 3
    r["ch_fine_in_box"] = float(touch[ids["act0"][ma[:C]]].mean()); r["ch_fine_chance"] = float(touch[ids["act0"]].mean())
    tm, tc = (covm > 0).reshape(-1), (covc > 0).reshape(-1)
    r["ch_mid_in_box"] = float(tm[ids["act1"][ma[C:2 * C]]].mean()); r["ch_mid_chance"] = float(tm[ids["act1"]].mean())
    r["ch_coarse_in_box"] = float(tc[ids["act2"][ma[2 * C:]]].mean()); r["ch_coarse_chance"] = float(tc[ids["act2"]].mean())
    r["peak_top1pct"] = float(np.sort(a.reshape(-1))[-int(0.01 * a.size):].sum())
    return r, nat


# ------------------------------------------------------------------------------------------------------------------- Q2 samples
def hfeat(z, idx):
    a0, a1, a2 = np.unravel_index(idx, NATIVE)
    cols = [z[k].reshape(-1)[idx].astype(np.float64) for k in ("hu_mean", "hu_sd", "frac_lung", "frac_soft")] + [a0 / 31.0, a1 / 31.0, a2 / 63.0]
    H = np.stack(cols, 1); return np.concatenate([H, H ** 2], 1)


def tokfeat(z, idx):
    a0, a1, a2 = np.unravel_index(idx, NATIVE)
    f = z["fine"].reshape(z["fine"].shape[0], -1)[:, idx].T.astype(np.float32)
    m = z["mid"][:, a0 // 4, a1 // 4, a2 // 4].T.astype(np.float32); c = z["coarse"][:, a0 // 16, a1 // 16, a2 // 16].T.astype(np.float32)
    return f, m, c


LUNG_EDGES = np.array([1e-6, 0.5])   # lung-like fraction bins: 0, (0, 0.5), >= 0.5


def sample_scan(z, cov, key, edges):
    """positives: tokens >= 50% inside the box (body); negatives: tokens outside the box in the same scan, matched to the positives on
    mean-HU decile x lung-fraction bin (0 / <0.5 / >=0.5), up to 10 per positive: dense spots with the same lung context (vessels,
    other nodules, pleura), so density and context alone cannot separate them."""
    hu = z["hu_mean"].reshape(-1).astype(np.float64); lf = z["frac_lung"].reshape(-1).astype(np.float64); cv = cov.reshape(-1); body = hu > BODY_HU
    rng = np.random.default_rng(seed_of(key))
    pos = np.flatnonzero((cv >= POS_COV) & body)
    if len(pos) > MAX_POS: pos = np.sort(rng.choice(pos, MAX_POS, replace=False))
    def bins(ix): return np.digitize(hu[ix], edges) * 3 + np.digitize(lf[ix], LUNG_EDGES)
    neg_all = np.flatnonzero((cv == 0) & body); bpos = bins(pos); bneg = bins(neg_all); neg = []
    for b in np.unique(bpos):
        cand = neg_all[bneg == b]; n = min(NEG_PER_POS * int((bpos == b).sum()), len(cand))
        if n: neg.append(rng.choice(cand, n, replace=False))
    neg = np.sort(np.concatenate(neg)) if neg else np.array([], int)
    return pos, neg


def grouped_folds(groups, n_fold, seed):
    u = np.unique(groups); rng = np.random.default_rng(seed); p = rng.permutation(u); fid = {g: i % n_fold for i, g in enumerate(p)}
    f = np.array([fid[g] for g in groups]); return [(np.flatnonzero(f != k), np.flatnonzero(f == k)) for k in range(n_fold)]


def fit_lr(X, y, groups, seed):
    """L2 logistic regression; penalty chosen by inner participant-grouped 3-fold CV (AUROC)."""
    best, bc = -1, CS[0]
    inner = grouped_folds(groups, 3, seed)
    for c in CS:
        s = []
        for tr, te in inner:
            if len(np.unique(y[te])) < 2 or len(np.unique(y[tr])) < 2: continue
            m = make_pipeline(StandardScaler(), LogisticRegression(C=c, max_iter=3000)); m.fit(X[tr], y[tr]); s.append(roc_auc_score(y[te], m.decision_function(X[te])))
        if s and np.mean(s) > best: best, bc = float(np.mean(s)), c
    m = make_pipeline(StandardScaler(), LogisticRegression(C=bc, max_iter=3000)); m.fit(X, y); return m, bc


def q2(S):
    """S: dict of arrays H, fine, mid, coarse, y, pid. Outer participant-grouped 5-fold x 5 repeats; AUROC per test fold."""
    rows = []
    for rep in range(N_REP):
        for k, (tr, te) in enumerate(grouped_folds(S["pid"], N_FOLD, 1000 + rep)):
            if len(np.unique(S["y"][te])) < 2: continue
            for name, X in (("H", S["H"]), ("H+fine", np.hstack([S["H"], S["fine"]])), ("H+mid", np.hstack([S["H"], S["mid"]])),
                            ("H+coarse", np.hstack([S["H"], S["coarse"]])), ("fine alone", S["fine"])):
                m, c = fit_lr(X[tr], S["y"][tr], S["pid"][tr], 2000 + 10 * rep + k)
                rows.append(dict(rep=rep, fold=k, model=name, C=c, auroc=float(roc_auc_score(S["y"][te], m.decision_function(X[te]))), n_te=int(len(te))))
    return pd.DataFrame(rows)


# ------------------------------------------------------------------------------------------------------------------- PNG overlays
def png_rgb(path, rgb):
    h, w, _ = rgb.shape; raw = b"".join(b"\x00" + rgb[r].astype(np.uint8).tobytes() for r in range(h))
    def chunk(t, d): return struct.pack(">I", len(d)) + t + d + struct.pack(">I", zlib.crc32(t + d) & 0xFFFFFFFF)
    path.write_bytes(b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0)) + chunk(b"IDAT", zlib.compress(raw, 6)) + chunk(b"IEND", b""))


def overlay(ct, m, att):
    g = np.clip((ct + 1000.0) / 1400.0, 0, 1) * 255; rgb = np.stack([g, g, g], -1)
    if att is not None and att.max() > 0:
        a = att / att.max(); rgb[..., 0] = np.maximum(rgb[..., 0], 255 * a); rgb[..., 1] = np.maximum(rgb[..., 1], 255 * a)
    edge = m & ~(np.roll(m, 1, 0) & np.roll(m, -1, 0) & np.roll(m, 1, 1) & np.roll(m, -1, 1))
    rgb[edge] = (255, 0, 0); return rgb


# ------------------------------------------------------------------------------------------------------------------- main
def run(copy, a2_csv, out, L=None):
    out.mkdir(parents=True, exist_ok=True); (out / "overlays").mkdir(exist_ok=True)
    L = pd.read_csv(LIST) if L is None else L; box = L[L.group == "box"]; ctrl = L[L.group == "ctrl"]
    ids = load_ids(copy); summ = dict(n_list_box=int(len(box)), n_list_ctrl=int(len(ctrl)))
    # checks C1 (position trace), C3 (reproducibility), C4 (masks)
    fr = [r for f in sorted((copy / "score").glob("*/full_rec.json")) for r in json.loads(f.read_text())]
    summ["c1"] = dict(n_records=len(fr), max_diff=max((max(v for k, v in r.items() if k.startswith("c1_maxdiff")) for r in fr), default=None),
                      blocks_complete=all(all(v for k, v in r.items() if k.startswith("blocks_complete")) for r in fr))
    lg = {}
    for f in sorted((copy / "score").glob("*/test.csv")):
        t = pd.read_csv(f, dtype={"accession": str}); lg.update({a: float(str(s).strip("[]").split()[0]) for a, s in zip(t.accession, t.survival)})
    a2 = pd.read_csv(a2_csv, dtype={"accession": str}); a2 = {a: float(str(s).strip("[]").split()[0]) for a, s in zip(a2.accession, a2.survival)}
    P = {k: json.loads((copy / "prep" / f"{k}.json").read_text()) for k in box.key if (copy / "prep" / f"{k}.json").exists()}
    have = [k for k in box.key if k in P and (copy / "maps" / f"{k}.npz").exists()]; haveC = [k for k in ctrl.key if (copy / "maps" / f"{k}.npz").exists()]
    d3 = [abs(lg[k] - a2[k]) for k in haveC if k in lg and k in a2]
    summ["c3"] = dict(n=len(d3), max_abs_diff=max(d3) if d3 else None, ok=bool(d3 and len(d3) == len(ctrl) and max(d3) <= 0.02))
    mr = np.array([P[k]["mask_ratio"] for k in P], float)
    summ["c4"] = dict(n_prepared=len(P), n_box_with_maps=len(have), n_ctrl_with_maps=len(haveC), mask_ratio_in_0p5_2=float(np.mean((mr >= 0.5) & (mr <= 2))),
                      mask_ratio_median=float(np.median(mr)), n_components=pd.Series([P[k].get("n_components") for k in P]).value_counts().sort_index().to_dict(),
                      ct_min_max=float(max(P[k]["ct_min"] for k in P)), hu_in_mask_median=float(np.median([P[k]["ct_hu_in_mask_mean"] for k in P])),
                      frac_soft_in_mask_median=float(np.median([P[k]["ct_frac_soft_in_mask"] for k in P])))
    summ["checks_pass"] = bool(summ["c1"]["max_diff"] == 0 and summ["c1"]["blocks_complete"] and summ["c3"]["ok"] and summ["c4"]["mask_ratio_in_0p5_2"] >= 0.9
                               and summ["c4"]["ct_min_max"] <= -1000 and len(have) == len(P) and len(haveC) == len(ctrl))
    # pass 1: Q1 per scan, positive HU for the density deciles
    rows, poshu, NAT, COV = [], [], {}, {}
    for k in have:
        z = np.load(copy / "maps" / f"{k}.npz"); mm, pad = load_mask(copy, k, int(z["depth_rve"])); cov, covm, covc = coverage(mm)
        r, nat = q1_scan(z, ids, cov, covm, covc); hu = z["hu_mean"].reshape(-1).astype(np.float64)
        sel = (cov.reshape(-1) >= POS_COV) & (hu > BODY_HU); poshu.append(hu[sel])
        r.update(key=k, group="box", pid=int(box.set_index("key").pid[k]), pad=pad, n_pos_tokens=int(sel.sum()), mask_vox=int(mm.sum()))
        rows.append(r); NAT[k] = nat; COV[k] = cov
    for k in haveC:
        z = np.load(copy / "maps" / f"{k}.npz"); a, nat = attention(z, ids); top = int(np.argmax(nat))
        rows.append(dict(key=k, group="ctrl", pid=int(ctrl.set_index("key").pid[k]), att_sum=float(a.sum()), peak_top1pct=float(np.sort(a.reshape(-1))[-int(0.01 * a.size):].sum()),
                         top_token_hu=float(z["hu_mean"].reshape(-1)[top]), lung_token_frac=float((z["frac_lung"].reshape(-1) >= 0.5).mean())))
    T = pd.DataFrame(rows); B = T[T.group == "box"]
    for k in have:   # lung share for the storage estimate (box scans)
        z = np.load(copy / "maps" / f"{k}.npz"); T.loc[T.key == k, "lung_token_frac"] = float((z["frac_lung"].reshape(-1) >= 0.5).mean())
    q1 = dict(n=int(len(B)), att_sum_range=[float(T.att_sum.min()), float(T.att_sum.max())], box_touches_kept=float(B.box_touches_kept.mean()),
              share_median=float(B.share.median()), chance_median=float(B.chance.median()), enrichment_median=float(B.enrichment.median()),
              share_cw_median=float(B.share_cw.median()), chance_cw_median=float(B.chance_cw.median()), top1_hit=float(B.top1_hit.mean()),
              **{f"top{k}_capture": float(B[f"top{k}_capture"].mean()) for k in KS},
              ch_fine_in_box_median=float(B.ch_fine_in_box.median()), ch_fine_chance_median=float(B.ch_fine_chance.median()),
              ch_mid_in_box_median=float(B.ch_mid_in_box.median()), ch_mid_chance_median=float(B.ch_mid_chance.median()),
              ch_coarse_in_box_median=float(B.ch_coarse_in_box.median()), ch_coarse_chance_median=float(B.ch_coarse_chance.median()),
              peak_top1pct_box_median=float(B.peak_top1pct.median()), peak_top1pct_ctrl_median=float(T[T.group == "ctrl"].peak_top1pct.median()) if len(haveC) else None)
    summ["q1"] = q1
    # pass 2: Q2 samples
    edges = np.percentile(np.concatenate(poshu), np.arange(10, 100, 10)) if poshu and len(np.concatenate(poshu)) else np.array([])
    S = dict(H=[], fine=[], mid=[], coarse=[], y=[], pid=[])
    for k in have:
        z = np.load(copy / "maps" / f"{k}.npz"); pos, neg = sample_scan(z, COV[k], k, edges); idx = np.concatenate([pos, neg])
        if not len(pos) or not len(neg): continue
        f, m, c = tokfeat(z, idx); S["H"].append(hfeat(z, idx)); S["fine"].append(f); S["mid"].append(m); S["coarse"].append(c)
        S["y"].append(np.r_[np.ones(len(pos)), np.zeros(len(neg))]); S["pid"].append(np.full(len(idx), int(box.set_index("key").pid[k])))
    S = {k: np.concatenate(v) for k, v in S.items()}
    R2 = q2(S); R2.to_csv(out / "fine_q2.csv", index=False, lineterminator="\n")
    M = R2.groupby("model").auroc.mean(); W = R2.pivot_table(index=["rep", "fold"], columns="model", values="auroc")
    summ["q2"] = dict(n_pos=int(S["y"].sum()), n_neg=int((1 - S["y"]).sum()), n_participants=int(len(np.unique(S["pid"]))), auroc_mean=M.round(4).to_dict(),
                      gain_over_H={m: dict(mean=float((W[m] - W["H"]).mean()), p5=float(np.percentile(W[m] - W["H"], 5)), p95=float(np.percentile(W[m] - W["H"], 95)))
                                   for m in ("H+fine", "H+mid", "H+coarse")},
                      reading={m: ("holds tumour information beyond density and position" if (W[m] - W["H"]).mean() >= 0.05 else "not shown (gain < 0.05)")
                               for m in ("H+fine", "H+mid", "H+coarse")}, ceiling_flag=bool(M["H"] >= 0.95))
    # Q2c finder: fine-token probe (tumour vs all body tokens), participant-grouped 5 folds (first repeat), ranks every body token
    fr_rows = []; folds = grouped_folds(np.array([int(box.set_index("key").pid[k]) for k in have]), N_FOLD, 1000)
    for tr, te in folds:
        Xtr, ytr, gtr = [], [], []
        for i in tr:
            k = have[i]; z = np.load(copy / "maps" / f"{k}.npz"); hu = z["hu_mean"].reshape(-1).astype(np.float64); cv = COV[k].reshape(-1)
            rng = np.random.default_rng(seed_of(k) + 7); pos = np.flatnonzero((cv >= POS_COV) & (hu > BODY_HU))
            if len(pos) > MAX_POS: pos = rng.choice(pos, MAX_POS, replace=False)
            nc = np.flatnonzero((cv == 0) & (hu > BODY_HU)); neg = rng.choice(nc, min(20 * max(len(pos), 1), len(nc)), replace=False)
            idx = np.concatenate([pos, neg]); Xtr.append(z["fine"].reshape(z["fine"].shape[0], -1)[:, idx].T.astype(np.float32))
            ytr.append(np.r_[np.ones(len(pos)), np.zeros(len(neg))]); gtr.append(np.full(len(idx), i))
        m, c = fit_lr(np.concatenate(Xtr), np.concatenate(ytr), np.concatenate(gtr), 3000)
        for i in te:
            k = have[i]; z = np.load(copy / "maps" / f"{k}.npz"); hu = z["hu_mean"].reshape(-1).astype(np.float64)
            sc = m.decision_function(z["fine"].reshape(z["fine"].shape[0], -1).T.astype(np.float32)); sc[hu <= BODY_HU] = -np.inf
            order = np.argsort(-sc, kind="stable"); touch = (COV[k] > 0).reshape(-1)
            fr_rows.append(dict(key=k, finder_top1_hit=bool(touch[order[0]]), **{f"finder_top{kk}_capture": bool(touch[order[:kk]].any()) for kk in KS}))
    FR = pd.DataFrame(fr_rows); T = T.merge(FR, on="key", how="left")
    summ["q2c"] = dict(n=int(len(FR)), top1_hit=float(FR.finder_top1_hit.mean()), **{f"top{k}_capture": float(FR[f"finder_top{k}_capture"].mean()) for k in KS})
    lf = float(T.lung_token_frac.mean())
    summ["storage"] = dict(lung_token_frac_mean=lf, gb_lung_only_fine_6711=6711 * 65536 * lf * 384 * 2 / 1e9, gb_all_fine_6711=6711 * 65536 * 384 * 2 / 1e9,
                           gb_top256_three_scales_6711=6711 * 256 * 3 * 384 * 2 / 1e9)
    att256, fin256 = q1["top256_capture"], summ["q2c"]["top256_capture"]
    if att256 >= 0.8: dec = "attention: save the 256 most-attended native fine tokens (with their middle and coarse tokens) + 512 random"
    elif att256 < 0.5:
        dec = ("finder: save the dev-trained finder's top 256" if fin256 >= 0.8 else
               "neither: lung-only full fine maps if storage allows, else random only; nodule work via known positions (LIDC, NLST501)")
    else: dec = "between 50% and 80%: report both; the lead decides"
    summ["decision_b1"] = dict(attention_top256_capture=att256, finder_top256_capture=fin256, rule_result=dec)
    # overlays: 10 random box scans (seed 0), axial slice through the mask centre, attention of that native depth slab (or the kept one below)
    rng = np.random.default_rng(0); pick = sorted(rng.choice(have, min(10, len(have)), replace=False).tolist()) if have else []
    for k in pick:
        q = np.load(copy / "qc" / f"{k}.npz"); c0 = int(q["centroid"][0]); pad = int(T.set_index("key").pad[k]); a0 = (c0 + pad) // KERNEL[0]
        nat = NAT[k].reshape(NATIVE); s = a0 if ids["kept"].reshape(NATIVE)[a0].any() else a0 - 1
        att = np.repeat(np.repeat(nat[s], KERNEL[1], 0), KERNEL[2], 1)
        png_rgb(out / "overlays" / f"{k[:24]}_slab{s}.png", overlay(q["ax_ct"].astype(np.float32), q["ax_m"].astype(bool), att))
    summ["overlays"] = pick
    T.to_csv(out / "fine_scans.csv", index=False, lineterminator="\n")
    (out / "fine_summary.json").write_text(json.dumps(summ, indent=1, default=float)); print(json.dumps(summ, indent=1, default=float))
    return summ


# ------------------------------------------------------------------------------------------------------------------- self-test
def selftest():
    """synthetic copy dir: 24 box + 6 control scans; a tumour direction is planted in fine tokens (not in middle/coarse); attention is
    planted on the tumour in the first half of the box scans only. Expect: checks pass, top-256 capture about 0.5 (+ chance), H+fine gain
    >= 0.05, H+mid and H+coarse gain < 0.05, finder top-256 capture >= 0.8."""
    rng = np.random.default_rng(1); d = Path(tempfile.mkdtemp()); C = 16
    for s in ("maps", "mask", "prep", "qc", "score/c0_1"): (d / s).mkdir(parents=True)
    i, j, k = np.meshgrid(np.arange(32), np.arange(32), np.arange(64), indexing="ij")   # half the native tokens, each twice (like the real map)
    a0, a1, a2 = 2 * (i // 2), j, (k + 32 * (i % 2)) % 64; act0 = np.ravel_multi_index([a0, a1, a2], NATIVE)
    def blk_id(f): return np.ravel_multi_index([(a0 // f) * f + f - 1, (a1 // f) * f + f - 1, (a2 // f) * f + f - 1], NATIVE)
    np.savez(d / "score/c0_1/ids.npz", native=np.array(NATIVE), res=np.array([32, 32, 64]), blk=np.array([[1, 1, 1], [4, 4, 4], [16, 16, 16]]),
             tok_s0=np.arange(10), act_s0=act0, act_s1=blk_id(4), act_s2=blk_id(16))
    u = rng.normal(size=C); u /= np.linalg.norm(u)
    L = pd.read_csv(LIST); box = L[L.group == "box"].iloc[:24]; ctrl = L[L.group == "ctrl"].iloc[:6]
    recs, logits, a2 = [], {}, {}
    for n, r in enumerate(box.itertuples(index=False)):
        D = int(rng.integers(180, 257)); pad = (256 - D) // 2; h = int(rng.integers(6, 16))
        c = [int(rng.integers(h, D - h)), int(rng.integers(h, 256 - h)), int(rng.integers(h, 256 - h))]
        m = np.zeros((D, 256, 256), bool); m[c[0] - h:c[0] + h, c[1] - h:c[1] + h, c[2] - h:c[2] + h] = True
        np.savez_compressed(d / "mask" / f"{r.key}.npz", packed=np.packbits(m.ravel()), shape=np.array(m.shape))
        mm = np.zeros((256, 256, 256), bool); mm[pad:pad + D] = m; cov = coverage(mm)[0]
        hu = np.where(rng.random(NATIVE) < 0.15, rng.normal(-80, 60, NATIVE), rng.normal(-850, 40, NATIVE)); hu[cov >= 0.5] = rng.normal(-80, 60, (cov >= 0.5).sum())
        fine = rng.normal(size=(C,) + NATIVE).astype(np.float32); fine += 0.002 * (hu + 850)[None] * rng.normal(size=(C, 1, 1, 1)).astype(np.float32)
        fine += 3.0 * u[:, None, None, None].astype(np.float32) * (cov >= 0.5)[None]
        att_img = rng.random((32, 32, 64)) * 0.1
        if n < 12:
            hot = (cov.reshape(-1)[act0.reshape(-1)] > 0).reshape(32, 32, 64); att_img[hot] += 50.0
        att_img /= att_img.reshape(32, -1).sum(1)[:, None, None]; vol1 = np.full(32, 1 / 32)
        np.savez(d / "maps" / f"{r.key}.npz", fine=fine.astype(np.float16), mid=rng.normal(size=(C, 8, 8, 16)).astype(np.float16),
                 coarse=rng.normal(size=(C, 2, 2, 4)).astype(np.float16), hu_mean=hu.astype(np.float16), hu_sd=np.abs(rng.normal(50, 10, NATIVE)).astype(np.float16),
                 frac_lung=(hu < -500).astype(np.float16), frac_soft=(hu > -300).astype(np.float16), att_img1=att_img.astype(np.float32), att_vol1=vol1.astype(np.float32),
                 att_vol2=vol1.astype(np.float32), max_arg=rng.integers(0, 65536, 3 * C).astype(np.int32), hidden=np.zeros(3 * C, np.float32),
                 depth_rve=np.array(D, np.int32), kernel=np.array(KERNEL, np.int32))
        (d / "prep" / f"{r.key}.json").write_text(json.dumps(dict(key=r.key, shape=[D, 256, 256], mask_ratio=1.0, n_components=1, ct_min=-1024.0,
                                                                   ct_hu_in_mask_mean=-100.0, ct_frac_soft_in_mask=0.6)))
        np.savez_compressed(d / "qc" / f"{r.key}.npz", centroid=np.array(c), ax_ct=np.full((256, 256), -800, np.int16), ax_m=m[c[0]], co_ct=np.zeros((D, 256), np.int16), co_m=m[:, c[1]])
        recs.append(dict(key=r.key, c1_maxdiff_s0=0.0, c1_maxdiff_s1=0.0, c1_maxdiff_s2=0.0, blocks_complete_s0=True, blocks_complete_s1=True, blocks_complete_s2=True))
        logits[r.key] = -3.0
    for r in ctrl.itertuples(index=False):
        hu = rng.normal(-850, 40, NATIVE); att = rng.random((32, 32, 64)); att /= att.reshape(32, -1).sum(1)[:, None, None]
        np.savez(d / "maps" / f"{r.key}.npz", fine=rng.normal(size=(C,) + NATIVE).astype(np.float16), mid=np.zeros((C, 8, 8, 16), np.float16), coarse=np.zeros((C, 2, 2, 4), np.float16),
                 hu_mean=hu.astype(np.float16), hu_sd=np.ones(NATIVE, np.float16), frac_lung=np.ones(NATIVE, np.float16), frac_soft=np.zeros(NATIVE, np.float16),
                 att_img1=att.astype(np.float32), att_vol1=np.full(32, 1 / 32, np.float32), att_vol2=np.full(32, 1 / 32, np.float32), max_arg=np.zeros(3 * C, np.int32),
                 hidden=np.zeros(3 * C, np.float32), depth_rve=np.array(256, np.int32), kernel=np.array(KERNEL, np.int32))
        logits[r.key] = -4.0; a2[r.key] = -4.0 + 0.001; recs.append(dict(key=r.key, c1_maxdiff_s0=0.0, blocks_complete_s0=True))
    (d / "score/c0_1/full_rec.json").write_text(json.dumps(recs))
    pd.DataFrame(dict(accession=list(logits), survival=[f"[{v} {v} {v} {v} {v} {v}]" for v in logits.values()])).to_csv(d / "score/c0_1/test.csv", index=False)
    pd.DataFrame(dict(accession=list(a2), survival=[f"[{v} {v} {v} {v} {v} {v}]" for v in a2.values()])).to_csv(d / "a2.csv", index=False)
    s = run(d, d / "a2.csv", d / "out", L=pd.concat([box, ctrl]))
    g = s["q2"]["gain_over_H"]
    checks = dict(checks_pass=s["checks_pass"], capture_half=0.45 <= s["q1"]["top256_capture"] <= 0.85, top1_planted=s["q1"]["top1_hit"] >= 0.45,
                  fine_gain=g["H+fine"]["mean"] >= 0.05, mid_no_gain=g["H+mid"]["mean"] < 0.05, coarse_no_gain=g["H+coarse"]["mean"] < 0.05,
                  finder=s["q2c"]["top256_capture"] >= 0.8, overlays=len(list((d / "out" / "overlays").glob("*.png"))) == 10)
    print("SELFTEST", json.dumps(checks)); print("SELFTEST PASS" if all(checks.values()) else "SELFTEST FAIL")


if __name__ == "__main__":
    if sys.argv[1] == "--selftest": selftest()
    else: run(Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3]) if len(sys.argv) > 3 else HERE / "results" / "s15" / "fine")
