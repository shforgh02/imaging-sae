"""LIDC test (LIDC_PLAN.md, 4 Dec 2026; written and committed before any Sybil-1.5 LIDC feature exists): can Sybil-1.5's tokens at a
LIDC-IDRI nodule give the radiologists' findings (the form's nodule items)? Step 3's probe code (lung_p3/p3_probes.py, frozen) is imported
unchanged; new are the Sybil-1.5 token blocks and the point-only baseline A.
Q1 (automatic form): A + Tc vs A.  Q2 (step-3 repeat): H + Tw vs the best of H, H+K, H+L.  Pass per seed: gain >= 0.05 AUROC and 99% lower
bound > 0 (best baseline per draw); reading "shown" only if all 3 seeds pass.
usage (venv python -I, from D:\\Shayan, OMP/MKL/OPENBLAS threads 4):
  python -I imgsae/exploratory/lung_s15/s15_lidc_probes.py <step-3 cloud copy (feat/)> <annotations.csv> <Sybil-1.5 LIDC copy (nodtok/, hooked/)> <out dir>
  python -I imgsae/exploratory/lung_s15/s15_lidc_probes.py --selftest
writes <out>/s15_lidc_summary.json and <out>/s15_lidc_nodules.csv.
"""
import json
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "lung_p3")); sys.path.insert(0, str(HERE))
import p3_probes as P3  # noqa: E402  (frozen step-3 probe)

SEEDS = ("seed0", "seed1", "seed2"); NATIVE = (32, 32, 64); MID_F = (4, 4, 4); KEPT_MIN = 0.5
MAPS = ("hu_mean", "hu_sd", "hu_max", "frac_lung", "frac_soft", "frac_ggo", "frac_calc")
A_SPLINE = ["c_hu_mean", "c_hu_sd", "c_hu_max", "c_frac_lung", "c_frac_soft", "n_hu_mean", "n_hu_sd", "n_hu_max", "n_frac_lung", "n_frac_soft", "pos_d", "pos_h"]
A_LINEAR = ["c_frac_ggo", "c_frac_calc", "n_frac_ggo", "n_frac_calc", "pos_w"]
A_COLS = A_SPLINE + A_LINEAR
assert len(A_SPLINE) == len(P3.H_SPLINE), "P3._design splines the first len(H_SPLINE) columns"
BLOCKS = ("Tc", "Tw", "Ec", "Ew", "Mc")


# ------------------------------------------------------------------ Sybil-1.5 features
def _nb(c):
    g = np.stack(np.meshgrid(*[np.clip(np.arange(c[a] - 1, c[a] + 2), 0, NATIVE[a] - 1) for a in range(3)], indexing="ij")).reshape(3, -1)
    return np.unique(np.ravel_multi_index(g, NATIVE))


def nod_blocks(z):
    """one scan's <key>.nod.npz (one seed) -> {tracking_id: blocks, point measures A, finder ranks}."""
    pos = z["pos_nod"]; row = {int(p): i for i, p in enumerate(pos)}; fine = z["fine_nod"].astype(np.float32); early = z["early_nod"].astype(np.float32)
    ml = {int(p): i for i, p in enumerate(z["pos_mid"])} if "pos_mid" in z.files else {}; mid = z["mid_nod"].astype(np.float32) if ml else None
    mf = tuple(int(x) for x in z["mid_f"]) if "mid_f" in z.files else MID_F; shm = tuple(NATIVE[a] // mf[a] for a in range(3)); out = {}
    for j, tid in enumerate(z["groups"]):
        if f"cen_{j}" not in z.files: continue
        cells, w, cen = z[f"cells_{j}"], z[f"w_{j}"].astype(np.float64), z[f"cen_{j}"]
        ci = row[int(np.ravel_multi_index(tuple(cen), NATIVE))]; ri = [row[int(c)] for c in cells]; ni = [row[int(c)] for c in _nb(cen)]
        mi = ml[int(np.ravel_multi_index(tuple(int(cen[a]) // mf[a] for a in range(3)), shm))]
        r = dict(Tc=fine[ci], Tw=(w[:, None] * fine[ri]).sum(0), Ec=early[ci], Ew=(w[:, None] * early[ri]).sum(0), Mc=mid[mi], n_cells=int(len(cells)), max_w=float(w.max()))
        for m in MAPS:
            v = z[f"{m}_nod"].astype(np.float64); r[f"c_{m}"] = float(v[ci]); r[f"n_{m}"] = float(v[ni].mean())
        r.update(pos_d=cen[0] / NATIVE[0], pos_h=cen[1] / NATIVE[1], pos_w=cen[2] / NATIVE[2])
        if "rank_nod" in z.files: r.update(finder_rank_best=int(z["rank_nod"][ri].min()), finder_rank_cen=int(z["rank_nod"][ci]), n_body=int(z["n_body"]))
        out[str(tid)] = r
    return out


def s15_features(sdir):
    prep = {}
    for f in sorted((sdir / "hooked").glob("prep_c*.json")):
        for r in json.loads(f.read_text()): prep[r["key"]] = r
    G, scan = {}, []
    for s in SEEDS:
        for f in sorted((sdir / "nodtok" / s).glob("*.nod.npz")):
            key = f.name[:-len(".nod.npz")]
            with np.load(f) as z:
                for tid, r in nod_blocks(z).items(): G.setdefault((key.rsplit("__", 1)[0], tid), {})[s] = r
                if s == "seed0" and "top20" in z.files:
                    cl = [np.array(np.unravel_index(z[f"cells_{j}"], NATIVE)).T for j in range(len(z["groups"])) if f"cells_{j}" in z.files]
                    t1 = np.array(np.unravel_index(int(z["top20"][0]), NATIVE))
                    if cl: scan.append(dict(key=key, top1_on_or_next_to_nodule=bool(min(int(np.abs(c - t1).max(1).min()) for c in cl) <= 1), n_groups_placed=len(cl)))
    rows, T15 = [], {}
    for (uid, tid), d in G.items():
        pk = prep.get(f"{uid}__full", {}); pr = next((g for g in pk.get("groups", []) if g["tracking_id"] == tid), {})
        rec = dict(ct_series_uid=uid, tracking_id=tid, n_seeds=len(d), kept_frac15=pr.get("kept_frac"), n_vox=pr.get("n_vox"), hu_in_mask=pr.get("hu_in_mask"), z_rule_flip=pk.get("z_rule_flip"))
        if "seed0" in d: rec.update({k: v for k, v in d["seed0"].items() if k not in BLOCKS})
        rows.append(rec); T15[(uid, tid)] = {f"{b}_{s}": d[s][b] for s in d for b in BLOCKS}   # review: never average token vectors across seeds
    return pd.DataFrame(rows), T15, pd.DataFrame(scan), prep


def scan_logits(sdir):
    import s15_test_analysis as TA                      # frozen survival reader
    L = {}
    for s in SEEDS:
        for f in sorted((sdir / "hooked" / s).glob("c*/test.csv")):
            for k, v in TA.survival(f).items(): L.setdefault(k.rsplit("__", 1)[0], {})[s] = v
    return {u: float(np.mean([v[s][0] for s in SEEDS])) for u, v in L.items() if len(v) == 3}


# ------------------------------------------------------------------ rule
def rule(base_arms, member_arms, y, g, rng, n_rep):
    """arms: name -> (H-like matrix or None, [blocks]). Step-3 rule; reading 'shown' only if every member passes."""
    R = {a: P3.run_arm(h, b, y, g, n_rep) for a, (h, b) in {**base_arms, **member_arms}.items()}; A = {a: P3._mean_metric(r) for a, r in R.items()}
    ci, pairs = P3.boot_rule(y, g, R, list(member_arms), list(base_arms), rng); best = max(base_arms, key=lambda a: A[a])
    mem = [dict(arm=a, auc=A[a], diff_vs_best=A[a] - A[best], ci99_vs_best_per_draw=ci[a], passes=bool(A[a] - A[best] >= P3.MARGIN and ci[a][0] > 0)) for a in member_arms]
    n = sum(m["passes"] for m in mem)
    return dict(n=int(len(y)), positives=int(y.sum()), auroc_fold_mean=A, best_baseline=best, ceiling_flag=bool(A[best] > 0.90), members=mem, n_members_pass=n,
                reading="shown" if n == len(member_arms) else "not shown", ci99_pairs=pairs), R


def _oof(R, n):
    o = {}
    for a, r in R.items():
        s = np.zeros(n); c = np.zeros(n)
        for f in r: s[f["te"]] += f["s"]; c[f["te"]] += 1
        o[f"oof_{a}"] = s / np.maximum(c, 1)
    return o


def analyse(P, T, T15, rng, n_rep=P3.N_REP, n_sec=P3.N_REP_SEC, secondary=True):
    keys = list(zip(P.ct_series_uid, P.tracking_id)); blk = lambda b, s, K: np.stack([T15[q][f"{b}_{s}"] for q in K])
    res, outs = {}, []
    for name, (pos, neg) in P3.TARGETS.items():
        sel = (pos(P) | neg(P)).to_numpy(); M = P[sel].reset_index(drop=True); K = [q for q, s_ in zip(keys, sel) if s_]
        y = pos(M).to_numpy().astype(int); g = M.patient_id.to_numpy(); Am = M[A_COLS].to_numpy(float); Hm = M[P3.H_COLS].to_numpy(float)
        q1, R1 = rule({"A": (Am, [])}, {f"A+Tc_{s}": (Am, [blk("Tc", s, K)]) for s in SEEDS}, y, g, rng, n_rep)
        base2 = {"H": (Hm, [])}
        if T is not None: base2.update({"H+K": (Hm, [P3._blk(T, K, "k_l4")]), "H+L": (Hm, [M[[f"L{i}" for i in range(6)]].to_numpy(float)])})
        q2, R2 = rule(base2, {f"H+Tw_{s}": (Hm, [blk("Tw", s, K)]) for s in SEEDS}, y, g, rng, n_rep)
        r = dict(Q1_automatic_form=q1, Q2_step3_repeat=q2)
        if secondary:                                    # review: one probe per seed (and per Sybil v1 member); AUROCs averaged, vectors never
            arms = {f"{b}_alone_{s}": (None, [blk(b, s, K)]) for b in BLOCKS for s in SEEDS}
            if T is not None:
                arms.update({f"v1_alone_m{m}": (None, [P3._blk(T, K, "s_l4", m)]) for m in range(5)}); arms["K_alone"] = (None, [P3._blk(T, K, "k_l4")])
            RS = {a: P3.run_arm(h, b, y, g, n_sec) for a, (h, b) in arms.items()}; au = {a: P3._mean_metric(v) for a, v in RS.items()}
            r["descriptive_auroc_per_arm"] = au
            r["descriptive_auroc_mean_over_seeds"] = {f"{b}_alone": float(np.mean([au[f"{b}_alone_{s}"] for s in SEEDS])) for b in BLOCKS}
            if T is not None:
                r["descriptive_auroc_mean_over_seeds"]["v1_alone_mean_over_members"] = float(np.mean([au[f"v1_alone_m{m}"] for m in range(5)]))
                ci, _ = P3.boot_rule(y, g, RS, [f"Tw_alone_{s}" for s in SEEDS], [f"v1_alone_m{m}" for m in range(5)], rng)
                r["sybil15_Tw_alone_vs_best_v1_member"] = {s: dict(diff=au[f"Tw_alone_{s}"] - max(au[f"v1_alone_m{m}"] for m in range(5)), ci99=ci[f"Tw_alone_{s}"]) for s in SEEDS}
            nz = (M.z_rule_flip != True).to_numpy()                                                    # noqa: E712
            if nz.sum() < len(M) and len(set(y[nz])) == 2:
                sv = {"A": (Am, []), "H": (Hm, []), **{f"A+Tc_{s}": (Am, [blk("Tc", s, K)]) for s in SEEDS}, **{f"H+Tw_{s}": (Hm, [blk("Tw", s, K)]) for s in SEEDS}}
                r["sensitivity_without_z_flagged"] = dict(n=int(nz.sum()), **{a: P3._mean_metric(P3.run_arm(h[nz], [b_[nz] for b_ in bl], y[nz], g[nz], n_sec)) for a, (h, bl) in sv.items()})
        res[name] = r; outs.append(M.assign(target=name, y=y, **_oof({**R1, **R2}, len(y)))); print(name, q1["n_members_pass"], q2["n_members_pass"], flush=True)
    return res, outs


def ordinal(P, T15, cols, n_sec):
    keys = list(zip(P.ct_series_uid, P.tracking_id)); g = P.patient_id.to_numpy(); Am = P[A_COLS].to_numpy(float); Hm = P[P3.H_COLS].to_numpy(float)
    Tc = {s: np.stack([T15[q][f"Tc_{s}"] for q in keys]) for s in SEEDS}; Tw = {s: np.stack([T15[q][f"Tw_{s}"] for q in keys]) for s in SEEDS}; out = {}
    for c in cols:                                       # per seed, Spearman averaged over seeds (review: no vector averaging)
        y = P[c].to_numpy(float); arms = {"A": (Am, []), **{f"Tc_alone_{s}": (None, [Tc[s]]) for s in SEEDS}, **{f"A+Tc_{s}": (Am, [Tc[s]]) for s in SEEDS}}
        if c != "log_vol": arms.update({"H": (Hm, []), **{f"H+Tw_{s}": (Hm, [Tw[s]]) for s in SEEDS}})          # H holds the volume itself
        m = {a: P3._mean_metric(P3.run_arm(h, b, y, g, n_sec, ordinal=True)) for a, (h, b) in arms.items()}
        out[c] = dict(per_arm=m, **{k: float(np.mean([m[f"{k}_{s}"] for s in SEEDS])) for k in ("Tc_alone", "A+Tc", "H+Tw") if f"{k}_seed0" in m}); print("ordinal", c, flush=True)
    return out


# ------------------------------------------------------------------ main
def main():
    p3dir, ann, sdir, out = (Path(a) for a in sys.argv[1:5]); out.mkdir(parents=True, exist_ok=True); rng = np.random.default_rng(P3.SEED)
    L = P3.labels(ann); F, T = P3.features(p3dir); S, T15, SC, prep = s15_features(sdir)
    clash = ((set(S.columns) & set(F.columns)) | (set(S.columns) & set(L.columns))) - {"ct_series_uid", "tracking_id"}; assert not clash, f"column clash {clash}"
    D = L.merge(F, on=["ct_series_uid", "tracking_id"], how="left", validate="one_to_one").merge(S, on=["ct_series_uid", "tracking_id"], how="left", validate="one_to_one")
    step3 = (D.n_ann >= 3) & (D.n_ann <= 4) & (D.has_tokens == True) & np.isfinite(D[P3.H_COLS].to_numpy(float)).all(1)   # noqa: E712
    has15 = D.n_seeds == 3; kept = D.kept_frac15 >= KEPT_MIN; finA = np.isfinite(D[A_COLS].to_numpy(float)).all(1)
    summ = dict(n_series_prepared=len(prep), n_series_with_nodule_files=int(S.ct_series_uid.nunique()) if len(S) else 0, n_groups_with_data=int(has15.sum()),
                step3_primary=int(step3.sum()), step3_primary_without_s15_data=int((step3 & ~has15).sum()), step3_primary_kept_below_min=int((step3 & has15 & ~kept).sum()),
                step3_primary_A_not_finite=int((step3 & has15 & kept & ~finA).sum()))
    P = D[step3 & has15 & kept & finA].reset_index(drop=True); summ.update(primary_nodules=len(P), primary_patients=int(P.patient_id.nunique()))
    res, outs = analyse(P, T, T15, rng); summ["primary"] = res
    summ["size_and_full_scales_spearman"] = ordinal(P, T15, ["log_vol"] + list(P3.RATINGS), P3.N_REP_SEC)
    Q = D[has15 & (D.kept_frac15 > 0)].copy(); bins = pd.cut(Q.diam, [0, 6, 10, 20, 1e9], labels=["<6", "6-10", "10-20", ">=20"], right=False)
    summ["finder"] = dict(scans=int(len(SC)), top1_on_or_next_to_nodule=float(SC.top1_on_or_next_to_nodule.mean()) if len(SC) else None,
                          nodule_best_cell_in_top20_by_diameter_mm={str(b): dict(n=int(len(q)), frac=float((q.finder_rank_best < 20).mean())) for b, q in Q.groupby(bins, observed=True)})
    lg = scan_logits(sdir); Sc = P.groupby("ct_series_uid").agg(maxmal=("malignancy", "max")); Sc["logit"] = Sc.index.map(lg); Sc = Sc[Sc.logit.notna() & ((Sc.maxmal > 3) | (Sc.maxmal < 3))]
    summ["scan_logit_vs_max_malignancy"] = dict(n_scans=len(Sc), positives=int((Sc.maxmal > 3).sum()), auroc=P3._metric((Sc.maxmal > 3).astype(int).to_numpy(), Sc.logit.to_numpy(), False),
                                                step3_sybil_v1=0.785)
    smoke = D[has15 & D.hu_mean.notna() & D.hu_in_mask.notna()]
    summ["mask_check_hu_model_frame_minus_outline"] = dict(n=len(smoke), median_abs=float((smoke.hu_in_mask - smoke.hu_mean).abs().median()) if len(smoke) else None)
    pd.concat(outs).drop(columns=[c for c in ("Tc", "Tw") if c in outs[0]]).to_csv(out / "s15_lidc_nodules.csv", index=False, lineterminator="\n")
    (out / "s15_lidc_summary.json").write_text(json.dumps(summ, indent=1, default=float)); print("done")


# ------------------------------------------------------------------ self-test (synthetic; no real data)
def selftest():
    rng = np.random.default_rng(1)
    # 1. nod_blocks on a synthetic nodule file
    pos = np.array(sorted(set(_nb(np.array([8, 13, 12])).tolist()) | {int(np.ravel_multi_index((8, 12, 12), NATIVE))})); C = 4
    f = {"pos_nod": pos, "fine_nod": rng.normal(size=(len(pos), C)).astype(np.float16), "early_nod": rng.normal(size=(len(pos), C)).astype(np.float16),
         "pos_mid": np.array([int(np.ravel_multi_index((2, 3, 3), (8, 8, 16)))]), "mid_nod": np.ones((1, C), np.float16), "groups": np.array(["Nodule 1", "Nodule 2"]),
         "cells_0": np.array([np.ravel_multi_index((8, 12, 12), NATIVE), np.ravel_multi_index((8, 13, 12), NATIVE)]), "w_0": np.array([0.4, 0.6], np.float32),
         "cen_0": np.array([8, 13, 12]), "rank_nod": np.arange(len(pos)), "n_body": np.array(100), **{f"{m}_nod": np.arange(len(pos), dtype=np.float16) for m in MAPS}}
    tmp = Path(tempfile.mkdtemp()) / "x.npz"; np.savez(tmp, **f)
    with np.load(tmp) as z: b = nod_blocks(z)
    assert list(b) == ["Nodule 1"]; r = b["Nodule 1"]; i8, i13 = (int(np.where(pos == np.ravel_multi_index(c, NATIVE))[0][0]) for c in ((8, 12, 12), (8, 13, 12)))
    assert np.allclose(r["Tw"], 0.4 * f["fine_nod"][i8].astype(np.float32) + 0.6 * f["fine_nod"][i13].astype(np.float32), atol=1e-3) and np.allclose(r["Tc"], f["fine_nod"][i13].astype(np.float32))
    assert r["c_hu_mean"] == i13 and np.isclose(r["n_hu_mean"], np.mean([int(np.where(pos == c)[0][0]) for c in _nb(np.array([8, 13, 12]))])) and r["finder_rank_best"] == min(i8, i13)
    # 2. the rule finds a planted signal in Tc and none when Tc is noise (3 'seeds')
    n = 500; pid = np.repeat(np.arange(250), 2); y = rng.integers(0, 2, n); A = rng.normal(size=(n, len(A_COLS))); A[:, 0] += 0.8 * y
    base = rng.normal(size=(n, 16)); planted = base.copy(); planted[:, :3] += 1.5 * y[:, None]
    for tc, want in ((planted, "shown"), (base, "not shown")):
        q, _ = rule({"A": (A, [])}, {f"A+Tc_{s}": (A, [tc + 0.05 * rng.normal(size=tc.shape)]) for s in SEEDS}, y, pid, rng, 1)
        assert q["reading"] == want, (want, q["auroc_fold_mean"], [m["ci99_vs_best_per_draw"] for m in q["members"]])
    print("selftest: ALL PASS")


if __name__ == "__main__":
    selftest() if sys.argv[1:] == ["--selftest"] else main()
