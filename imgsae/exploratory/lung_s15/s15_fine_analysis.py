"""Fine-map pilot analysis (FINE_PILOT_PLAN.md sections 5-7; NLST dev only, exploratory). Written and tested on synthetic maps
(--selftest: a planted tumour direction and planted attention must be found, absent signals must not, padding must never be sampled)
before the real maps existed. Revised after the AI Studio review of 3 Dec (padding excluded, context-matched negatives, chance levels).
usage (venv python -I, from D:\\Shayan, 4 BLAS threads):
  python -I imgsae/exploratory/lung_s15/s15_fine_analysis.py <copy dir> <A2 V2_lz4 seed0 test.csv> [<out dir>]
  python -I imgsae/exploratory/lung_s15/s15_fine_analysis.py --selftest
copy dir = a copy of the volume's fine/ folder: maps/, mask/, prep/, qc/, score/<chunk>/(test.csv, full_rec.json, ids.npz).
writes <out dir> (default results/s15/fine/): fine_summary.json, fine_scans.csv, fine_q2.csv, overlays/*.png
"""
import hashlib
import json
import math
import struct
import sys
import tempfile
import zlib
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy import ndimage
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

HERE = Path(__file__).resolve().parent
LIST = HERE / "results" / "s15" / "fine_cloud.csv"
NATIVE = (32, 32, 64); KERNEL = (8, 8, 4); NTOK = 32 * 32 * 64
KS = (128, 256, 512); CS = (1e-5, 1e-4, 1e-3, 1e-2, 1e-1, 1.0); N_FOLD, N_REP = 5, 5
POS_COV, BODY_HU, MAX_POS, NEG_PER_POS, NB_LUNG = 0.5, -950.0, 100, 10, 0.1
LUNG_EDGES = np.array([1e-6, 0.5])   # own lung-like fraction bins: 0 / (0, 0.5) / >= 0.5


def seed_of(s): return int(hashlib.md5(s.encode()).hexdigest()[:8], 16)


# ------------------------------------------------------------------------------------------------------------------- geometry
def load_ids(copy):
    fs = sorted((copy / "score").glob("*/ids.npz")); assert fs, "no ids.npz"
    zs = [dict(np.load(f)) for f in fs]
    for o in zs[1:]: assert all(np.array_equal(zs[0][k], o[k]) for k in zs[0]), "ids differ between chunks"
    z = zs[0]; native = tuple(int(v) for v in z["native"]); assert native == NATIVE, native
    blk = z["blk"].tolist(); out = dict(act0=z["act_s0"].reshape(-1).astype(np.int64))
    for s in (1, 2):
        f = blk[s]; sh = [native[j] // f[j] for j in range(3)]; c = np.unravel_index(z[f"act_s{s}"].reshape(-1), native)
        out[f"act{s}"] = np.ravel_multi_index([c[j] // f[j] for j in range(3)], sh); out[f"sh{s}"] = sh
    out["kept"] = np.zeros(NTOK, bool); out["kept"][out["act0"]] = True
    return out


def depth_pad(depth):
    """mirrors csv_dataset._pad_along_depth for depth <= 256 (RAVE keeps at most the middle 256 slices; asserted in the prep)."""
    assert 0 < depth <= 256, depth
    return (256 - depth) // 2


def in_scan(depth, pad):
    """native tokens whose depth slab lies wholly inside the real slices (the dataset pads with 0 HU, which is not body)."""
    s0 = np.arange(NATIVE[0]) * KERNEL[0]
    frac = np.clip(np.minimum(s0 + KERNEL[0], pad + depth) - np.maximum(s0, pad), 0, KERNEL[0]) / KERNEL[0]
    return np.broadcast_to((frac == 1.0)[:, None, None], NATIVE).reshape(-1).copy()


def load_mask(copy, key, depth):
    z = np.load(copy / "mask" / f"{key}.npz"); sh = tuple(int(v) for v in z["shape"])
    m = np.unpackbits(z["packed"])[: int(np.prod(sh))].reshape(sh).astype(bool)
    assert sh[0] == depth and sh[1:] == (256, 256), (key, sh, depth)
    pad = depth_pad(depth); mm = np.zeros((256, 256, 256), bool); mm[pad:pad + depth] = m
    return mm, pad


def coverage(mm):
    c = mm.reshape(NATIVE[0], KERNEL[0], NATIVE[1], KERNEL[1], NATIVE[2], KERNEL[2]).mean((1, 3, 5))
    return c, c.reshape(8, 4, 8, 4, 16, 4).mean((1, 3, 5)), c.reshape(2, 16, 2, 16, 4, 16).mean((1, 3, 5))


def context(z, ins):
    """mean HU and lung-like fraction of the 3 x 3 x 3 token neighbourhood and of the 4 x 4 x 4 middle block (in-scan tokens only)."""
    w = ins.reshape(NATIVE).astype(np.float64); out = {}
    for name in ("hu_mean", "frac_lung"):
        x = z[name].astype(np.float64) * w
        num, den = ndimage.uniform_filter(x, 3, mode="constant"), ndimage.uniform_filter(w, 3, mode="constant")
        out[f"n_{name}"] = np.where(den > 0, num / np.maximum(den, 1e-9), 0).reshape(-1)
        bn = x.reshape(8, 4, 8, 4, 16, 4).sum((1, 3, 5)); bd = w.reshape(8, 4, 8, 4, 16, 4).sum((1, 3, 5))
        b = np.where(bd > 0, bn / np.maximum(bd, 1e-9), 0)
        out[f"b_{name}"] = np.repeat(np.repeat(np.repeat(b, 4, 0), 4, 1), 4, 2).reshape(-1)
    return out


def lung_mask(z, ins):
    """a filled, dilated lung region on the token grid (keeps solid tumours inside or touching the lung): lung-like fraction >= 0.25,
    closed (2 x 3^3), holes filled, dilated by one token, in-scan only."""
    m = (z["frac_lung"].astype(np.float32) >= 0.25) & ins.reshape(NATIVE)
    m = ndimage.binary_closing(m, structure=np.ones((3, 3, 3)), iterations=2); m = ndimage.binary_fill_holes(m)
    return (ndimage.binary_dilation(m, structure=np.ones((3, 3, 3))) & ins.reshape(NATIVE)).reshape(-1)


def attention(z, ids):
    a = (z["att_vol1"][:, None, None] * z["att_img1"]).astype(np.float64)
    nat = np.zeros(NTOK); np.add.at(nat, ids["act0"], a.reshape(-1))
    return a, nat


def p_capture(N, m, K):
    """chance that K tokens drawn at random (without replacement) from N include at least one of m."""
    if m <= 0 or N <= 0: return 0.0
    if N - m < K: return 1.0
    return float(1 - math.exp(math.lgamma(N - m + 1) - math.lgamma(N - m - K + 1) - math.lgamma(N + 1) + math.lgamma(N - K + 1)))


# ------------------------------------------------------------------------------------------------------------------- Q1 per scan
def q1_scan(z, ids, cov, covm, covc, ins, lung):
    a, nat = attention(z, ids); kept = ids["kept"]; base = kept & ins; cv = cov.reshape(-1)
    touch, touch50 = cv > 0, cv >= POS_COV
    r = dict(att_sum=float(a.sum()), att_on_padding=float(nat[kept & ~ins].sum()), box_touches_kept=bool((touch & base).any()),
             n_touch=int((touch & ins).sum()), n_touch_kept=int((touch & base).sum()), n_base=int(base.sum()), n_base_lung=int((base & lung).sum()))
    r["share"] = float(nat[touch].sum()); r["share_cw"] = float((nat * cv).sum())
    r["chance"] = float(touch[base].mean()); r["chance_cw"] = float(cv[base].mean()); r["chance_lung"] = float(touch[base & lung].mean()) if (base & lung).any() else None
    r["enrichment"] = r["share"] / r["chance"] if r["chance"] > 0 else None
    order = np.argsort(-nat, kind="stable"); r["top1_hit"] = bool(touch[order[0]]); r["top1_chance"] = r["chance"]
    a0 = np.unravel_index(order, NATIVE)[0]; pair = np.where(a0 + 1 < NATIVE[0], order + NATIVE[1] * NATIVE[2], order)
    for k in KS:
        r[f"top{k}_capture"] = bool(touch[order[:k]].any()); r[f"top{k}_capture50"] = bool(touch50[order[:k]].any())
        r[f"top{k}_capture_pair"] = bool((touch[order[:k]] | touch[pair[:k]]).any())
        r[f"top{k}_chance"] = p_capture(int(base.sum()), int((touch & base).sum()), k)
        r[f"top{k}_chance_lung"] = p_capture(int((base & lung).sum()), int((touch & base & lung).sum()), k)
        r[f"top{k}_chance50"] = p_capture(int(base.sum()), int((touch50 & base).sum()), k)
    pos_in = ins[ids["act0"]]                                                    # activ positions whose FINE token is on real slices
    insm = ins.reshape(8, 4, 8, 4, 16, 4).any((1, 3, 5)).reshape(-1); insc = ins.reshape(2, 16, 2, 16, 4, 16).any((1, 3, 5)).reshape(-1)
    tm, tc = (covm > 0).reshape(-1), (covc > 0).reshape(-1)                      # (each scale is re-ordered differently: own in-scan masks;
    natm = np.zeros(len(tm)); np.add.at(natm, ids["act1"], a.reshape(-1))        #  every middle/coarse token appears equally often in activ)
    r["mid_share"] = float(natm[tm].sum()); r["mid_chance"] = float(tm[insm].mean())
    slice_touch = touch[ids["act0"]].reshape(a.shape).any((1, 2)); slice_in = pos_in.reshape(a.shape).any((1, 2))
    r["vol2_share"] = float(z["att_vol2"][slice_touch].sum()); r["vol2_chance"] = float(slice_touch[slice_in].mean()) if slice_in.any() else None
    ma = z["max_arg"].astype(np.int64); C = len(ma) // 3
    r["ch_fine_in_box"] = float(touch[ids["act0"][ma[:C]]].mean()); r["ch_fine_chance"] = float(touch[ids["act0"]][pos_in].mean())
    r["ch_mid_in_box"] = float(tm[ids["act1"][ma[C:2 * C]]].mean()); r["ch_mid_chance"] = float(tm[insm].mean())
    r["ch_coarse_in_box"] = float(tc[ids["act2"][ma[2 * C:]]].mean()); r["ch_coarse_chance"] = float(tc[insc].mean())
    r["peak_top1pct"] = float(np.sort(a.reshape(-1))[-int(0.01 * a.size):].sum())
    return r, nat


# ------------------------------------------------------------------------------------------------------------------- Q2 samples
def body_of(z, ins): return (z["hu_mean"].reshape(-1).astype(np.float64) > BODY_HU) & ins


def positives(z, cov, key, ins):
    pos = np.flatnonzero((cov.reshape(-1) >= POS_COV) & body_of(z, ins)); rng = np.random.default_rng(seed_of(key))
    return np.sort(rng.choice(pos, MAX_POS, replace=False)) if len(pos) > MAX_POS else pos


def sample_scan(z, cov, key, edges, ins, ctx):
    """positives (<= 100 per scan) vs negatives outside the box in the same scan, matched EXACTLY 1:10 within strata of mean-HU decile x
    own lung-fraction bin x neighbourhood lung (> 0.1): every stratum has the same ratio, so density and context cannot separate the
    groups; positives in strata without enough candidates are dropped (counted)."""
    hu = z["hu_mean"].reshape(-1).astype(np.float64); lf = z["frac_lung"].reshape(-1).astype(np.float64); nl = ctx["n_frac_lung"]
    rng = np.random.default_rng(seed_of(key) + 1); pos = positives(z, cov, key, ins); neg_all = np.flatnonzero((cov.reshape(-1) == 0) & body_of(z, ins))
    def strata(ix): return np.digitize(hu[ix], edges) * 6 + np.digitize(lf[ix], LUNG_EDGES) * 2 + (nl[ix] > NB_LUNG)
    bp, bn = strata(pos), strata(neg_all); kp, kn, dropped = [], [], 0
    for b in np.unique(bp):
        pb, cand = pos[bp == b], neg_all[bn == b]; k = min(len(pb), len(cand) // NEG_PER_POS)
        dropped += len(pb) - k
        if k == 0: continue
        kp.append(np.sort(rng.choice(pb, k, replace=False)) if k < len(pb) else pb); kn.append(rng.choice(cand, NEG_PER_POS * k, replace=False))
    if not kp: return np.array([], int), np.array([], int), dropped
    return np.concatenate(kp), np.sort(np.concatenate(kn)), dropped


def hfeat(z, idx, ctx):
    a0, a1, a2 = np.unravel_index(idx, NATIVE)
    cols = [z[k].reshape(-1)[idx].astype(np.float64) for k in ("hu_mean", "hu_sd", "frac_lung", "frac_soft")] + [a0 / 31.0, a1 / 31.0, a2 / 63.0]
    cols += [ctx[k][idx] for k in ("n_hu_mean", "n_frac_lung", "b_hu_mean", "b_frac_lung")]
    H = np.stack(cols, 1); return np.concatenate([H, H ** 2], 1)


def tokfeat(z, idx):
    a0, a1, a2 = np.unravel_index(idx, NATIVE)
    f = z["fine"].reshape(z["fine"].shape[0], -1)[:, idx].T.astype(np.float32)
    m = z["mid"][:, a0 // 4, a1 // 4, a2 // 4].T.astype(np.float32); c = z["coarse"][:, a0 // 16, a1 // 16, a2 // 16].T.astype(np.float32)
    return f, m, c


def grouped_folds(groups, n_fold, seed):
    u = np.unique(groups); p = np.random.default_rng(seed).permutation(u); fid = {g: i % n_fold for i, g in enumerate(p)}
    f = np.array([fid[g] for g in groups]); return [(np.flatnonzero(f != k), np.flatnonzero(f == k)) for k in range(n_fold)]


def fit_lr(X, y, groups, seed):
    """L2 logistic regression; penalty chosen by inner participant-grouped 3-fold CV (AUROC)."""
    best, bc = -1, CS[0]
    for c in CS:
        s = []
        for tr, te in grouped_folds(groups, 3, seed):
            if len(np.unique(y[te])) < 2 or len(np.unique(y[tr])) < 2: continue
            m = make_pipeline(StandardScaler(), LogisticRegression(C=c, max_iter=3000)); m.fit(X[tr], y[tr]); s.append(roc_auc_score(y[te], m.decision_function(X[te])))
        if s and np.mean(s) > best: best, bc = float(np.mean(s)), c
    m = make_pipeline(StandardScaler(), LogisticRegression(C=bc, max_iter=3000)); m.fit(X, y); return m, bc


def _split(S, rep, k, tr, te):
    rows = []
    for name, X in (("H", S["H"]), ("H+fine", np.hstack([S["H"], S["fine"]])), ("H+mid", np.hstack([S["H"], S["mid"]])),
                    ("H+coarse", np.hstack([S["H"], S["coarse"]])), ("fine alone", S["fine"])):
        m, c = fit_lr(X[tr], S["y"][tr], S["pid"][tr], 2000 + 10 * rep + k); p = m.decision_function(X[te]); y = S["y"][te]
        ws = [roc_auc_score(y[S["pid"][te] == g], p[S["pid"][te] == g]) for g in np.unique(S["pid"][te]) if len(np.unique(y[S["pid"][te] == g])) == 2]
        lc = S["nlung"][te] > NB_LUNG
        rows.append(dict(rep=rep, fold=k, model=name, C=c, auroc=float(roc_auc_score(y, p)), ap=float(average_precision_score(y, p)),
                         auroc_within_scan=float(np.mean(ws)) if ws else None,
                         auroc_lung_compartment=float(roc_auc_score(y[lc], p[lc])) if len(np.unique(y[lc])) == 2 else None, n_te=int(len(te))))
    return rows


def q2(S, n_jobs=4):
    """outer participant-grouped 5-fold x 5 repeats; per test fold: pooled AUROC, AP, mean within-scan AUROC, AUROC among tokens with
    lung in their neighbourhood (lung compartment)."""
    jobs = [(rep, k, tr, te) for rep in range(N_REP) for k, (tr, te) in enumerate(grouped_folds(S["pid"], N_FOLD, 1000 + rep)) if len(np.unique(S["y"][te])) == 2]
    res = Parallel(n_jobs=n_jobs)(delayed(_split)(S, *j) for j in jobs)
    return pd.DataFrame([r for rr in res for r in rr])


# ------------------------------------------------------------------------------------------------------------------- PNG overlays
def png_rgb(path, rgb):
    h, w, _ = rgb.shape; raw = b"".join(b"\x00" + rgb[r].astype(np.uint8).tobytes() for r in range(h))
    def chunk(t, d): return struct.pack(">I", len(d)) + t + d + struct.pack(">I", zlib.crc32(t + d) & 0xFFFFFFFF)
    path.write_bytes(b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0)) + chunk(b"IDAT", zlib.compress(raw, 6)) + chunk(b"IEND", b""))


def overlay(ct, m, att, att_max):
    g = np.clip((ct + 1000.0) / 1400.0, 0, 1) * 255; rgb = np.stack([g, g, g], -1)
    if att_max > 0:
        a = np.clip(att / att_max, 0, 1); rgb[..., 0] = np.maximum(rgb[..., 0], 255 * a); rgb[..., 1] = np.maximum(rgb[..., 1], 255 * a)
    edge = m & ~(np.roll(m, 1, 0) & np.roll(m, -1, 0) & np.roll(m, 1, 1) & np.roll(m, -1, 1))
    rgb[edge] = (255, 0, 0); return rgb


# ------------------------------------------------------------------------------------------------------------------- main
def run(copy, a2_csv, out, L=None):
    out.mkdir(parents=True, exist_ok=True); (out / "overlays").mkdir(exist_ok=True)
    L = pd.read_csv(LIST) if L is None else L; box = L[L.group == "box"]; ctrl = L[L.group == "ctrl"]; PID = dict(zip(L.key, L.pid))
    ids = load_ids(copy); summ = dict(n_list_box=int(len(box)), n_list_ctrl=int(len(ctrl)))
    P = {k: json.loads((copy / "prep" / f"{k}.json").read_text()) for k in box.key if (copy / "prep" / f"{k}.json").exists()}
    have = [k for k in box.key if k in P and (copy / "maps" / f"{k}.npz").exists()]; haveC = [k for k in ctrl.key if (copy / "maps" / f"{k}.npz").exists()]
    # checks C1 (position trace), C3 (reproducibility), C4 (masks)
    fr = [r for f in sorted((copy / "score").glob("*/full_rec.json")) for r in json.loads(f.read_text())]
    summ["c1"] = dict(n_records=len(fr), covers_all=bool({r["key"] for r in fr} >= set(have) | set(haveC)),
                      max_diff=max((max(v for k, v in r.items() if k.startswith("c1_maxdiff")) for r in fr), default=None),
                      blocks_complete=all(all(v for k, v in r.items() if k.startswith("blocks_complete")) for r in fr))
    lg = {}
    for f in sorted((copy / "score").glob("*/test.csv")):
        t = pd.read_csv(f, dtype={"accession": str}); lg.update({a: float(str(s).strip("[]").split()[0]) for a, s in zip(t.accession, t.survival)})
    a2 = pd.read_csv(a2_csv, dtype={"accession": str}); a2 = {a: float(str(s).strip("[]").split()[0]) for a, s in zip(a2.accession, a2.survival)}
    d3 = [abs(lg[k] - a2[k]) for k in haveC if k in lg and k in a2]
    summ["c3"] = dict(n=len(d3), max_abs_diff=max(d3) if d3 else None, ok=bool(d3 and len(d3) == len(ctrl) and max(d3) <= 0.02))
    mr = np.array([P[k]["mask_ratio"] for k in P], float)
    summ["c4"] = dict(n_prepared=len(P), n_box_with_maps=len(have), n_ctrl_with_maps=len(haveC), mask_ratio_in_0p5_2=float(np.mean((mr >= 0.5) & (mr <= 2))),
                      mask_ratio_median=float(np.median(mr)), n_components=pd.Series([P[k].get("n_components") for k in P]).value_counts().sort_index().to_dict(),
                      ct_min_max=float(max(P[k]["ct_min"] for k in P)), hu_in_mask_median=float(np.median([P[k]["ct_hu_in_mask_mean"] for k in P])),
                      frac_soft_in_mask_median=float(np.median([P[k]["ct_frac_soft_in_mask"] for k in P])))
    # pass 1: Q1 per scan; positive HU (capped as in the sampling) for the decile edges; lung masks
    rows, poshu, NAT, COV, INS, LUNG = [], [], {}, {}, {}, {}
    for k in have + haveC:
        with np.load(copy / "maps" / f"{k}.npz") as zz:
            z = {n: zz[n] for n in zz.files if n not in ("fine", "mid", "coarse")}
        depth = int(z["depth_rve"]); pad = depth_pad(depth); ins = in_scan(depth, pad); lung = lung_mask(z, ins)
        r = dict(key=k, group="box" if k in P else "ctrl", pid=int(PID[k]), pad=pad, depth=depth, lung_frac=float(lung.mean()))
        if k in P:
            mm, _ = load_mask(copy, k, depth); cov, covm, covc = coverage(mm); q, nat = q1_scan(z, ids, cov, covm, covc, ins, lung)
            pos = positives(z, cov, k, ins); poshu.append(z["hu_mean"].reshape(-1)[pos].astype(np.float64))
            t50 = cov.reshape(-1) >= POS_COV
            r.update(q, mask_vox=int(mm.sum()), n_pos_tokens=int((t50 & body_of(z, ins)).sum()), n_cov025=int(((cov.reshape(-1) >= 0.25) & body_of(z, ins)).sum()),
                     tumour_tokens_in_lung_mask=float(lung[t50].mean()) if t50.any() else None, tumour_touch_in_lung_mask=bool((lung & (cov.reshape(-1) > 0)).any()))
            NAT[k], COV[k] = nat, cov
        else:
            a, nat = attention(z, ids); top = int(np.argmax(nat))
            r.update(att_sum=float(a.sum()), peak_top1pct=float(np.sort(a.reshape(-1))[-int(0.01 * a.size):].sum()), top_token_hu=float(z["hu_mean"].reshape(-1)[top]),
                     top_token_in_lung_mask=bool(lung[top]))
        INS[k], LUNG[k] = ins, lung; rows.append(r)
    T = pd.DataFrame(rows); B = T[T.group == "box"].copy()
    summ["checks_pass"] = bool(summ["c1"]["max_diff"] == 0 and summ["c1"]["blocks_complete"] and summ["c1"]["covers_all"] and summ["c3"]["ok"]
                               and summ["c4"]["mask_ratio_in_0p5_2"] >= 0.9 and summ["c4"]["ct_min_max"] <= -1000 and len(P) == len(box)
                               and len(have) == len(P) and len(haveC) == len(ctrl) and bool((T.att_sum - 1).abs().max() < 1e-4))
    big = B.mask_vox >= B.mask_vox.median()
    q1 = dict(n=int(len(B)), att_sum_max_dev=float((T.att_sum - 1).abs().max()), att_on_padding_median=float(B.att_on_padding.median()),
              box_touches_kept=float(B.box_touches_kept.mean()), share_median=float(B.share.median()), chance_median=float(B.chance.median()),
              chance_lung_median=float(pd.to_numeric(B.chance_lung, errors="coerce").median()), enrichment_median=float(B.enrichment.median()), share_cw_median=float(B.share_cw.median()),
              chance_cw_median=float(B.chance_cw.median()), top1_hit=float(B.top1_hit.mean()), top1_chance_mean=float(B.top1_chance.mean()),
              **{f"top{k}_{s}": float(B[f"top{k}_{s}"].mean()) for k in KS for s in ("capture", "capture50", "capture_pair", "chance", "chance_lung", "chance50")},
              top256_capture_large_boxes=float(B[big].top256_capture.mean()), top256_capture_small_boxes=float(B[~big].top256_capture.mean()),
              mid_share_median=float(B.mid_share.median()), mid_chance_median=float(B.mid_chance.median()),
              vol2_share_median=float(B.vol2_share.median()), vol2_chance_median=float(pd.to_numeric(B.vol2_chance, errors="coerce").median()),
              ch_fine_in_box_median=float(B.ch_fine_in_box.median()), ch_fine_chance_median=float(B.ch_fine_chance.median()),
              ch_mid_in_box_median=float(B.ch_mid_in_box.median()), ch_mid_chance_median=float(B.ch_mid_chance.median()),
              ch_coarse_in_box_median=float(B.ch_coarse_in_box.median()), ch_coarse_chance_median=float(B.ch_coarse_chance.median()),
              peak_top1pct_box_median=float(B.peak_top1pct.median()), peak_top1pct_ctrl_median=float(T[T.group == "ctrl"].peak_top1pct.median()) if haveC else None,
              ctrl_top_token_in_lung_mask=float(T[T.group == "ctrl"].top_token_in_lung_mask.mean()) if haveC else None)
    summ["q1"] = q1
    # pass 2: Q2 samples (strata edges from the capped positives)
    edges = np.percentile(np.concatenate(poshu), np.arange(10, 100, 10)) if poshu and len(np.concatenate(poshu)) else np.array([])
    S = dict(H=[], fine=[], mid=[], coarse=[], y=[], pid=[], nlung=[]); drops, n_pad_sampled = {}, 0
    for k in have:
        with np.load(copy / "maps" / f"{k}.npz") as zz: z = {n: zz[n] for n in zz.files}
        ctx = context(z, INS[k]); pos, neg, dropped = sample_scan(z, COV[k], k, edges, INS[k], ctx); drops[k] = dropped
        if not len(pos): continue
        idx = np.concatenate([pos, neg]); n_pad_sampled += int((~INS[k][idx]).sum())
        f, m, c = tokfeat(z, idx); S["H"].append(hfeat(z, idx, ctx)); S["fine"].append(f); S["mid"].append(m); S["coarse"].append(c)
        S["y"].append(np.r_[np.ones(len(pos)), np.zeros(len(neg))]); S["pid"].append(np.full(len(idx), int(PID[k]))); S["nlung"].append(ctx["n_frac_lung"][idx])
    S = {k: np.concatenate(v) for k, v in S.items()}
    R2 = q2(S); R2.to_csv(out / "fine_q2.csv", index=False, lineterminator="\n")
    M = R2.groupby("model")[["auroc", "ap", "auroc_within_scan", "auroc_lung_compartment"]].mean()
    W = R2.pivot_table(index=["rep", "fold"], columns="model", values="auroc")
    WL = R2.pivot_table(index=["rep", "fold"], columns="model", values="auroc_lung_compartment")
    summ["q2"] = dict(n_pos=int(S["y"].sum()), n_neg=int((1 - S["y"]).sum()), n_participants=int(len(np.unique(S["pid"]))), n_padding_sampled=n_pad_sampled,
                      n_scans_no_positive=int((B.n_pos_tokens == 0).sum()), n_scans_no_positive_but_cov025=int(((B.n_pos_tokens == 0) & (B.n_cov025 > 0)).sum()),
                      positives_dropped_unmatched=int(sum(drops.values())), means=M.round(4).to_dict(),
                      gain_over_H={m: dict(mean=float((W[m] - W["H"]).mean()), p5=float(np.percentile(W[m] - W["H"], 5)), p95=float(np.percentile(W[m] - W["H"], 95)),
                                           lung_compartment_mean=float((WL[m] - WL["H"]).mean())) for m in ("H+fine", "H+mid", "H+coarse")},
                      reading={m: ("holds tumour information beyond density, position and context" if (W[m] - W["H"]).mean() >= 0.05 else "not shown (gain < 0.05)")
                               for m in ("H+fine", "H+mid", "H+coarse")}, ceiling_flag=bool(M.loc["H", "auroc"] >= 0.95))
    # Q2c finder: fine-token probe (tumour vs all real body tokens), participant-grouped 5 folds (first repeat), ranks every real body token
    fr_rows = []; folds = grouped_folds(np.array([int(PID[k]) for k in have]), N_FOLD, 1000)
    for tr, te in folds:
        Xtr, ytr, gtr = [], [], []
        for i in tr:
            k = have[i]
            with np.load(copy / "maps" / f"{k}.npz") as zz: z = {n: zz[n] for n in ("fine", "hu_mean")}
            rng = np.random.default_rng(seed_of(k) + 7); pos = positives(z, COV[k], k, INS[k]); nc = np.flatnonzero((COV[k].reshape(-1) == 0) & body_of(z, INS[k]))
            neg = rng.choice(nc, min(20 * max(len(pos), 1), len(nc)), replace=False); idx = np.concatenate([pos, neg])
            Xtr.append(z["fine"].reshape(z["fine"].shape[0], -1)[:, idx].T.astype(np.float32)); ytr.append(np.r_[np.ones(len(pos)), np.zeros(len(neg))]); gtr.append(np.full(len(idx), i))
        m, c = fit_lr(np.concatenate(Xtr), np.concatenate(ytr), np.concatenate(gtr), 3000)
        for i in te:
            k = have[i]
            with np.load(copy / "maps" / f"{k}.npz") as zz: z = {n: zz[n] for n in ("fine", "hu_mean")}
            body = body_of(z, INS[k]); sc = m.decision_function(z["fine"].reshape(z["fine"].shape[0], -1).T.astype(np.float32)); sc[~body] = -np.inf
            order = np.argsort(-sc, kind="stable"); touch = (COV[k] > 0).reshape(-1)
            fr_rows.append(dict(key=k, finder_top1_hit=bool(touch[order[0]]), **{f"finder_top{kk}_capture": bool(touch[order[:kk]].any()) for kk in KS},
                                **{f"finder_top{kk}_chance": p_capture(int(body.sum()), int((touch & body).sum()), kk) for kk in KS}))
    FR = pd.DataFrame(fr_rows); T = T.merge(FR, on="key", how="left")
    summ["q2c"] = dict(n=int(len(FR)), top1_hit=float(FR.finder_top1_hit.mean()),
                       **{f"top{k}_{s}": float(FR[f"finder_top{k}_{s}"].mean()) for k in KS for s in ("capture", "chance")})
    lf = float(T.lung_frac.mean())
    summ["storage"] = dict(lung_mask_token_frac_mean=lf, gb_lung_mask_fine_6711=6711 * NTOK * lf * 384 * 2 / 1e9, gb_all_fine_6711=6711 * NTOK * 384 * 2 / 1e9,
                           gb_top256_three_scales_6711=6711 * 256 * 3 * 384 * 2 / 1e9, gb_top256_pairs_three_scales_6711=6711 * 512 * 3 * 384 * 2 / 1e9,
                           tumour_tokens_in_lung_mask_median=float(pd.to_numeric(B.tumour_tokens_in_lung_mask, errors="coerce").median()), scans_tumour_touch_in_lung_mask=float(B.tumour_touch_in_lung_mask.mean()))
    att256, fin256 = q1["top256_capture"], summ["q2c"]["top256_capture"]
    if att256 >= 0.8: dec = "attention: save the 256 most-attended native fine tokens (with their middle and coarse tokens) + 512 random"
    elif att256 < 0.5:
        dec = ("finder: save the dev-trained finder's top 256" if fin256 >= 0.8 else
               "neither: lung-mask full fine maps if storage allows, else random only; nodule work via known positions (LIDC, NLST501)")
    else: dec = "between 50% and 80%: report both; the lead decides"
    summ["decision_b1"] = dict(attention_top256_capture=att256, attention_top256_chance_lung=q1["top256_chance_lung"], finder_top256_capture=fin256, rule_result=dec,
                               note="compare with the lung-only chance: attention that only matches it acts as a lung detector, not a tumour detector")
    # overlays: 10 random box scans (seed 0), max-area axial slice of the box, attention of that native depth slab (or the kept one below),
    # scaled to the scan's own maximum token attention
    rng = np.random.default_rng(0); pick = sorted(rng.choice(have, min(10, len(have)), replace=False).tolist()) if have else []; ov = {}
    for k in pick:
        q = np.load(copy / "qc" / f"{k}.npz"); c0 = int(q["centroid"][0]); pad = int(T.set_index("key").pad[k]); a0 = (c0 + pad) // KERNEL[0]
        nat = NAT[k].reshape(NATIVE); s = a0 if ids["kept"].reshape(NATIVE)[a0].any() else a0 - 1
        att = np.repeat(np.repeat(nat[s], KERNEL[1], 0), KERNEL[2], 1); fn = f"pid{PID[k]}_{k.split('__')[0][-10:]}_slab{s}.png"
        png_rgb(out / "overlays" / fn, overlay(q["ax_ct"].astype(np.float32), q["ax_m"].astype(bool), att, float(NAT[k].max())))
        ov[fn] = dict(key=k, slab=int(s), slab_attention_share=float(nat[s].sum()))
    summ["overlays"] = ov
    T.to_csv(out / "fine_scans.csv", index=False, lineterminator="\n")
    (out / "fine_summary.json").write_text(json.dumps(summ, indent=1, default=float)); print(json.dumps(summ, indent=1, default=float))
    return summ


# ------------------------------------------------------------------------------------------------------------------- self-test
def selftest():
    """synthetic copy dir: 24 box + 6 control scans with 0-HU depth padding like the real dataset; a tumour direction is planted in
    fine tokens only; attention is planted on the tumour in the first half of the box scans only. Expect: checks pass; no padding
    sampled; top-256 capture about 0.5 + chance; H+fine gain >= 0.05; H+mid and H+coarse gain < 0.05; finder top-256 capture at least
    0.3 above its chance (dense blob-shaped spots are planted as decoys, so the finder must use the planted direction, not density)."""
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
    def padded(x, ins, val): x = x.copy(); x.reshape(-1)[~ins] = val; return x
    for n, r in enumerate(box.itertuples(index=False)):
        D = int(rng.integers(176, 241)); pad = depth_pad(D); ins = in_scan(D, pad); h = int(rng.integers(6, 16))
        c = [int(rng.integers(h, D - h)), int(rng.integers(h, 256 - h)), int(rng.integers(h, 256 - h))]
        m = np.zeros((D, 256, 256), bool); m[c[0] - h:c[0] + h, c[1] - h:c[1] + h, c[2] - h:c[2] + h] = True
        np.savez_compressed(d / "mask" / f"{r.key}.npz", packed=np.packbits(m.ravel()), shape=np.array(m.shape))
        mm = np.zeros((256, 256, 256), bool); mm[pad:pad + D] = m; cov = coverage(mm)[0]
        hu = rng.normal(-850, 40, NATIVE)                                    # lung, with 60 dense blobs (like vessels/organs) and the tumour
        for _ in range(60):
            b, s = [int(rng.integers(0, n)) for n in NATIVE], int(rng.integers(1, 3))
            hu[max(b[0] - s, 0):b[0] + s + 1, max(b[1] - s, 0):b[1] + s + 1, max(b[2] - 2 * s, 0):b[2] + 2 * s + 1] = rng.normal(-80, 60)
        hu[cov >= 0.5] = rng.normal(-80, 60, (cov >= 0.5).sum())
        fine = rng.normal(size=(C,) + NATIVE).astype(np.float32); fine += 0.002 * (hu + 850)[None] * rng.normal(size=(C, 1, 1, 1)).astype(np.float32)
        fine += 3.0 * u[:, None, None, None].astype(np.float32) * (cov >= 0.5)[None]
        att_img = rng.random((32, 32, 64)) * 0.1
        if n < 12:
            hot = (cov.reshape(-1)[act0.reshape(-1)] > 0).reshape(32, 32, 64); att_img[hot] += 50.0
        att_img /= att_img.reshape(32, -1).sum(1)[:, None, None]; vol1 = np.full(32, 1 / 32)
        np.savez(d / "maps" / f"{r.key}.npz", fine=fine.astype(np.float16), mid=rng.normal(size=(C, 8, 8, 16)).astype(np.float16),
                 coarse=rng.normal(size=(C, 2, 2, 4)).astype(np.float16), hu_mean=padded(hu, ins, 0).astype(np.float16),
                 hu_sd=padded(np.abs(rng.normal(50, 10, NATIVE)), ins, 0).astype(np.float16), frac_lung=padded((hu < -500).astype(float), ins, 0).astype(np.float16),
                 frac_soft=padded((hu > -300).astype(float), ins, 1).astype(np.float16), att_img1=att_img.astype(np.float32), att_vol1=vol1.astype(np.float32),
                 att_vol2=vol1.astype(np.float32), max_arg=rng.integers(0, 65536, 3 * C).astype(np.int32), hidden=np.zeros(3 * C, np.float32),
                 depth_rve=np.array(D, np.int32), kernel=np.array(KERNEL, np.int32))
        (d / "prep" / f"{r.key}.json").write_text(json.dumps(dict(key=r.key, shape=[D, 256, 256], mask_ratio=1.0, n_components=1, ct_min=-1024.0,
                                                                   ct_hu_in_mask_mean=-100.0, ct_frac_soft_in_mask=0.6)))
        np.savez_compressed(d / "qc" / f"{r.key}.npz", centroid=np.array(c), ax_ct=np.full((256, 256), -800, np.int16), ax_m=m[c[0]], co_ct=np.zeros((D, 256), np.int16), co_m=m[:, c[1]])
        recs.append(dict(key=r.key, c1_maxdiff_s0=0.0, c1_maxdiff_s1=0.0, c1_maxdiff_s2=0.0, blocks_complete_s0=True, blocks_complete_s1=True, blocks_complete_s2=True))
        logits[r.key] = -3.0
    for r in ctrl.itertuples(index=False):
        D = 230; ins = in_scan(D, depth_pad(D)); hu = rng.normal(-850, 40, NATIVE); att = rng.random((32, 32, 64)); att /= att.reshape(32, -1).sum(1)[:, None, None]
        np.savez(d / "maps" / f"{r.key}.npz", fine=rng.normal(size=(C,) + NATIVE).astype(np.float16), mid=np.zeros((C, 8, 8, 16), np.float16), coarse=np.zeros((C, 2, 2, 4), np.float16),
                 hu_mean=padded(hu, ins, 0).astype(np.float16), hu_sd=np.ones(NATIVE, np.float16), frac_lung=padded(np.ones(NATIVE), ins, 0).astype(np.float16),
                 frac_soft=padded(np.zeros(NATIVE), ins, 1).astype(np.float16), att_img1=att.astype(np.float32), att_vol1=np.full(32, 1 / 32, np.float32),
                 att_vol2=np.full(32, 1 / 32, np.float32), max_arg=np.zeros(3 * C, np.int32), hidden=np.zeros(3 * C, np.float32), depth_rve=np.array(D, np.int32),
                 kernel=np.array(KERNEL, np.int32))
        logits[r.key] = -4.0; a2[r.key] = -4.0 + 0.001; recs.append(dict(key=r.key, c1_maxdiff_s0=0.0, blocks_complete_s0=True))
    (d / "score/c0_1/full_rec.json").write_text(json.dumps(recs))
    pd.DataFrame(dict(accession=list(logits), survival=[f"[{v} {v} {v} {v} {v} {v}]" for v in logits.values()])).to_csv(d / "score/c0_1/test.csv", index=False)
    pd.DataFrame(dict(accession=list(a2), survival=[f"[{v} {v} {v} {v} {v} {v}]" for v in a2.values()])).to_csv(d / "a2.csv", index=False)
    s = run(d, d / "a2.csv", d / "out", L=pd.concat([box, ctrl]))
    g = s["q2"]["gain_over_H"]
    checks = dict(checks_pass=s["checks_pass"], no_padding_sampled=s["q2"]["n_padding_sampled"] == 0, capture_half=0.45 <= s["q1"]["top256_capture"] <= 0.85,
                  top1_planted=s["q1"]["top1_hit"] >= 0.45, fine_gain=g["H+fine"]["mean"] >= 0.05, mid_no_gain=g["H+mid"]["mean"] < 0.05,
                  coarse_no_gain=g["H+coarse"]["mean"] < 0.05, finder_above_chance=s["q2c"]["top256_capture"] - s["q2c"]["top256_chance"] >= 0.3,
                  chance_below_capture=s["q1"]["top256_chance"] < s["q1"]["top256_capture"],
                  overlays=len(list((d / "out" / "overlays").glob("*.png"))) == 10)
    print("SELFTEST", json.dumps(checks)); print("SELFTEST PASS" if all(checks.values()) else "SELFTEST FAIL")


if __name__ == "__main__":
    if sys.argv[1] == "--selftest": selftest()
    else: run(Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3]) if len(sys.argv) > 3 else HERE / "results" / "s15" / "fine")
