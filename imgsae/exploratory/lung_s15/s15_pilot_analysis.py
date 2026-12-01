"""Sybil-1.5 pilot (PILOT_PLAN.md): P1-P6 from the volume copy. Written and committed before any pilot score exists.
usage (venv python, from D:\\Shayan):
  python -I imgsae/exploratory/lung_s15/s15_pilot_analysis.py <volume copy dir> <dev arrays dir> [tag=pilot]
<volume copy dir>: `modal volume get imgsae-s15 / <dir> --profile shforghani2002` (holds rve/, score/, errors/, run_info/).
<dev arrays dir>: D:\\Shayan\\imgsae_data\\lung_l2\\dev (Sybil v1: arrays_dev_main.npz, arrays_dev_zfix.npz; logit = (n, 5 members, 6 years);
the z-fix file holds only series with spacing/thickness <= 0.65).
Writes results/s15/pilot/pilot_scores.csv and pilot_summary.json.
Review round 2 (Neon, 1 Dec 2026): set labels come from the local pilot_sets.csv; the spread reference is set B (random exams without a
one-year cancer), A+B pooled only as a secondary; correlations within A and within B; P1 read from smoke.json; all 6 years saved;
integrity checks on every join; timings on 'full' rows, startup separated from per-series time.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score

HERE = Path(__file__).resolve().parent
RES = HERE / "results" / "s15"
SEEDS = ("seed0", "seed1", "seed2")
N_PROJECT = 6330          # NLST test series <= 2.5 mm (385 of 6,715 are thicker)


def survival(test_csv):
    t = pd.read_csv(test_csv, dtype={"accession": str})
    assert t.accession.is_unique, f"duplicate accessions in {test_csv}"
    return {a: np.array(str(s).strip("[]").split(), dtype=float) for a, s in zip(t.accession, t.survival)}


def v1_l1(npz):
    z = np.load(npz, allow_pickle=True)     # our own files (lung_l2 l2_data.py): series_uid is an object array
    lg, uid = z["logit"], z["series_uid"].astype(str)
    assert lg.ndim == 3 and lg.shape[1:] == (5, 6) and np.isfinite(lg).all() and len(set(uid)) == len(uid), npz
    return pd.Series(lg[:, :, 0].mean(axis=1), index=uid)


def stats(x):
    x = pd.Series(x, dtype=float).dropna()
    return dict(n=int(len(x)), mean=float(x.mean()), median=float(x.median()), p90=float(x.quantile(0.9))) if len(x) else dict(n=0)


def main():
    vdir, adir = Path(sys.argv[1]), Path(sys.argv[2]); tag = sys.argv[3] if len(sys.argv) > 3 else "pilot"
    sets = pd.read_csv(RES / "pilot_sets.csv", dtype={"pid": str, "series_uid": str})
    cloud = pd.read_csv(RES / "pilot_cloud.csv", dtype={"series_uid": str})
    cloud["key"] = cloud.series_uid + "__" + cloud.variant
    out = dict(tag=tag)
    # P1 (smoke)
    sm = json.loads((vdir / "run_info" / "smoke.json").read_text())
    out["P1"] = dict(pass_=sm["P1"]["pass_"], survival=sm["P1"]["survival"], reference=sm["P1"].get("reference"),
                     seed0_md5_matches_issue3=sm["hf"].get("seed0_md5_matches_issue3"), revisions=sm["hf"]["revisions"],
                     chain_independent_check=[c.get("independent_check") for c in sm["chain"]["prep"]], versions=sm["versions"])
    # per-seed logits; the authors' rule (scripts/ensemble.py) = mean of the seeds' survival logits
    S = {s: survival(vdir / "score" / tag / s / "test.csv") for s in SEEDS}
    ks = [set(v) for v in S.values()]
    assert all(k == ks[0] for k in ks), "seeds scored different series"
    assert ks[0] <= set(cloud.key), "scored keys outside the pilot list"
    keys = sorted(ks[0])
    L = np.stack([np.stack([S[s][k] for k in keys]) for s in SEEDS])          # (3 seeds, n keys, 6 years)
    assert L.shape[2] == 6 and np.isfinite(L).all(), "non-finite or wrong-shaped logits"
    ens = L.mean(axis=0)
    D = pd.DataFrame({"key": keys})
    for y in range(6):
        D[f"ens_y{y + 1}"] = ens[:, y]
        for i, s in enumerate(SEEDS): D[f"{s}_y{y + 1}"] = L[i, :, y]
    D["seed_sd_y1"] = L[:, :, 0].std(axis=0, ddof=1)
    # prep records (P2, P4)
    P = []
    for k in cloud.key:
        f = vdir / "rve" / k / "prep.json"
        if f.exists(): P.append(json.loads(f.read_text()))
    P = pd.DataFrame(P)
    P["rave_z"] = P.rave_original_spacing.map(lambda v: float(v[2]) if isinstance(v, list) and len(v) == 3 else np.nan)
    # expected z = the spacing measured in the cloud from this series' own slice positions (full: as is; half: x2); the manifest value is a cross-check
    P["expected_z"] = np.where(P.variant == "half", 2 * P.dicom_spacing_pos, P.dicom_spacing_pos)
    P["manifest_spacing_nonpositive"] = P.manifest_true_spacing <= 0
    P["z_err"] = (P.rave_z - P.expected_z).abs()
    D = cloud[["key", "series_uid", "variant", "true_spacing", "thickness", "maker"]].merge(D, on="key", how="left", validate="one_to_one").merge(
        P[["key", "rave_z", "expected_z", "z_err", "dicom_spacing_pos", "instance_monotonic", "sec_download", "sec_rave"]], on="key", how="left", validate="one_to_one")
    D = D.merge(sets[["series_uid", "set", "y1", "stretched"]], on="series_uid", how="left", validate="many_to_one")
    assert D["set"].notna().all()
    errs = sorted(p.name for p in (vdir / "errors").glob("*.json")) if (vdir / "errors").exists() else []
    out.update(n_rows=len(cloud), n_prepared=int(len(P)), n_scored=len(keys), n_errors=len(errs), errors=errs[:20],
               error_share=float(len(errs) / len(cloud)))
    assert out["error_share"] <= 0.05, f"STOP RULE: errors {len(errs)} of {len(cloud)} series runs (> 5%)"
    # P2 geometry
    P_all = P; P = P[P.expected_z > 0]          # series with duplicate slice positions (expected 0) are reported separately below
    full, half = P[P.variant == "full"], P[P.variant == "half"]
    out["P2"] = dict(full_n=int(len(full)), full_within_0p01=int((full.z_err <= 0.01).sum()), full_missing_rave_z=int(full.rave_z.isna().sum()),
                     half_n=int(len(half)), half_within_0p02=int((half.z_err <= 0.02).sum()), half_missing_rave_z=int(half.rave_z.isna().sum()),
                     max_err_full=float(full.z_err.max(skipna=True)) if full.z_err.notna().any() else None,
                     max_err_half=float(half.z_err.max(skipna=True)) if half.z_err.notna().any() else None,
                     instance_not_monotonic_full=int((~full.instance_monotonic.astype(bool)).sum()),
                     excluded_expected_nonpositive=P_all.loc[P_all.expected_z <= 0, ["key", "dicom_spacing_pos", "rave_z"]].to_dict("records"),
                     manifest_spacing_nonpositive=P_all.loc[P_all.manifest_spacing_nonpositive, ["key", "dicom_spacing_pos", "rave_z"]].to_dict("records"),
                     manifest_vs_dicom_spacing_max_abs_full=float((full.manifest_true_spacing - full.dicom_spacing_pos).abs()[~full.manifest_spacing_nonpositive].max()))
    # Sybil v1 (existing dev files)
    v1m, v1z = v1_l1(adir / "arrays_dev_main.npz"), v1_l1(adir / "arrays_dev_zfix.npz")
    F = D[D.variant == "full"].copy(); out["n_full_unscored"] = int(F.ens_y1.isna().sum())   # failed prep (within the 5% rule)
    F = F[F.ens_y1.notna()].copy(); F["v1_l1"] = F.series_uid.map(v1m)
    assert F.v1_l1.notna().all(), "missing Sybil v1 score on a full series"
    B, A, AB = F[F["set"] == "B"], F[F["set"] == "A"], F[F["set"].isin(["A", "B"])]
    sd15_B, sdv1_B = float(B.ens_y1.std(ddof=1)), float(B.v1_l1.std(ddof=1))
    # P5 sanity
    out["P5"] = dict(n_A=int(len(A)), n_B=int(len(B)), auroc_s15=float(roc_auc_score(AB.y1, AB.ens_y1)),
                     auroc_v1_reference=float(roc_auc_score(AB.y1, AB.v1_l1)),
                     spearman_within_A=float(spearmanr(A.ens_y1, A.v1_l1).correlation), spearman_within_B=float(spearmanr(B.ens_y1, B.v1_l1).correlation),
                     spearman_pooled_AB_secondary=float(spearmanr(AB.ens_y1, AB.v1_l1).correlation),
                     note="dev; optimistic for both models; 30 vs 40 exams; descriptive only; pooled A+B is case-control (43% cancers)")
    # P3 robustness: every stretched pilot series, half - full (Sybil-1.5); z-fix - main (Sybil v1) on the same series
    W = D[D.stretched.astype(bool)].pivot_table(index="series_uid", columns="variant", values="ens_y1")
    W = W.dropna(subset=["full", "half"]); d15 = (W["half"] - W["full"])
    dv1 = pd.Series({u: v1z[u] - v1m[u] for u in d15.index if u in v1z.index and u in v1m.index})
    assert set(dv1.index) == set(d15.index), "Sybil v1 z-fix missing for some stretched series"
    grp = sets.set_index("series_uid")["set"]
    def p3(idx):
        a, b = d15.loc[idx], dv1.loc[idx]
        return dict(n=int(len(idx)), s15_mean_delta=float(a.mean()), s15_sd_delta=float(a.std(ddof=1)) if len(a) > 1 else None,
                    s15_share_ge_quarter_sdB=float((a.abs() >= 0.25 * sd15_B).mean()),
                    v1_mean_delta=float(b.mean()), v1_sd_delta=float(b.std(ddof=1)) if len(b) > 1 else None,
                    v1_share_ge_quarter_sdB=float((b.abs() >= 0.25 * sdv1_B).mean()))
    idx_all = list(d15.index); idx_A = [u for u in idx_all if grp[u] == "A"]; idx_nonA = [u for u in idx_all if grp[u] != "A"]
    out["P3"] = dict(all=p3(idx_all), cancers_A=p3(idx_A) if idx_A else None, non_cancers_BC=p3(idx_nonA) if idx_nonA else None,
                     sd_ref_B=dict(s15=sd15_B, v1=sdv1_B), sd_pooled_AB_secondary=dict(s15=float(AB.ens_y1.std(ddof=1)), v1=float(AB.v1_l1.std(ddof=1))),
                     note=("Sybil-1.5: every second slice minus all slices (RAVE; correct spacing both times). Sybil v1: z-fix minus main = the size of "
                           "v1's z-stretch error on the same series. Different interventions; side by side, not a test. All stretched pilot series "
                           "have spacing/thickness = 0.5."))
    # P6 seeds (full series)
    out["P6"] = dict(rule="mean of the 3 seeds' survival logits (scripts/ensemble.py)",
                     between_seed_sd_by_year={f"y{y + 1}": float(L[:, [keys.index(k) for k in F.key], y].std(axis=0, ddof=1).mean()) for y in range(6)},
                     max_between_seed_sd_y1=float(F.seed_sd_y1.max()))
    # P4 timings ('full' rows only; startup separated with the smoke chain run)
    runs = {s: json.loads((vdir / "score" / tag / s / "run.json").read_text()) for s in SEEDS}
    chain = sm["chain"]["score"]
    per_series = None
    if chain and chain.get("ok") and all(r.get("ok") for r in runs.values()):
        n_chain = chain["n_expected"]; n_pilot = runs["seed0"]["n_expected"]
        per_series = float(np.mean([(r["sec"] - chain["sec"]) / max(n_pilot - n_chain, 1) for r in runs.values()]))
    out["P4"] = dict(download_full=stats(full.sec_download), rave_full=stats(full.sec_rave), rave_half=stats(half.sec_rave),
                     score_wall_sec_by_seed={s: r["sec"] for s, r in runs.items()}, score_rc_by_seed={s: r["rc"] for s, r in runs.items()},
                     score_sec_per_series_per_seed_excl_startup=per_series,
                     projection_hours_for_test=dict(n_series=N_PROJECT,
                                                    gpu_hours_3_seeds=(per_series * 3 * N_PROJECT / 3600) if per_series else None,
                                                    cpu_container_hours_download_rave=float((full.sec_download.mean() + full.sec_rave.mean()) * N_PROJECT / 3600)),
                     note="billed cost is taken from the ledger after collection; startup per seed = chain run time minus per-series time x 2")
    (RES / "pilot").mkdir(parents=True, exist_ok=True)
    D.to_csv(RES / "pilot" / "pilot_scores.csv", index=False, lineterminator="\n")
    (RES / "pilot" / "pilot_summary.json").write_text(json.dumps(out, indent=1, default=str))
    print(json.dumps(out, indent=1, default=str))


if __name__ == "__main__":
    main()
