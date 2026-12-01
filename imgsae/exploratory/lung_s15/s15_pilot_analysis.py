"""Sybil-1.5 pilot (PILOT_PLAN.md): P2-P6 from the volume copy. Written and committed before any pilot score exists.
usage (venv python, from D:\\Shayan):
  python -I imgsae/exploratory/lung_s15/s15_pilot_analysis.py <volume copy dir> <dev arrays dir> [tag=pilot]
<volume copy dir>: `modal volume get imgsae-s15 / <dir> --profile shforghani2002` (holds rve/, score/, errors/, run_info/).
<dev arrays dir>: D:\\Shayan\\imgsae_data\\lung_l2\\dev (Sybil v1: arrays_dev_main.npz, arrays_dev_zfix.npz; logit = (n, 5 members, 6 years)).
Writes results/s15/pilot/pilot_scores.csv and pilot_summary.json.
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


def survival(test_csv):
    t = pd.read_csv(test_csv)
    return {str(a): np.array(str(s).strip("[]").split(), dtype=float) for a, s in zip(t.accession, t.survival)}


def v1_l1(npz):
    z = np.load(npz)
    return pd.Series(z["logit"][:, :, 0].mean(axis=1), index=z["series_uid"].astype(str))


def main():
    vdir, adir = Path(sys.argv[1]), Path(sys.argv[2]); tag = sys.argv[3] if len(sys.argv) > 3 else "pilot"
    sets = pd.read_csv(RES / "pilot_sets.csv", dtype={"pid": str})
    cloud = pd.read_csv(RES / "pilot_cloud.csv")
    cloud["key"] = cloud.series_uid + "__" + cloud.variant
    # per-seed logits; the authors' ensemble rule (scripts/ensemble.py) = mean of the seeds' survival logits
    S = {s: survival(vdir / "score" / tag / s / "test.csv") for s in SEEDS}
    keys = sorted(set.intersection(*[set(v) for v in S.values()]))
    L = np.stack([np.stack([S[s][k] for k in keys]) for s in SEEDS])          # (3 seeds, n keys, 6 years)
    assert L.shape[2] == 6 and np.isfinite(L).all(), "non-finite or wrong-shaped logits"
    ens = L.mean(axis=0)
    D = pd.DataFrame(dict(key=keys, ens_l1=ens[:, 0], ens_l6=ens[:, 5], seed_sd_l1=L[:, :, 0].std(axis=0, ddof=1)))
    for i, s in enumerate(SEEDS): D[f"{s}_l1"] = L[i, :, 0]
    # prep records (P2, P4)
    P = []
    for k in cloud.key:
        f = vdir / "rve" / k / "prep.json"
        if f.exists(): P.append(json.loads(f.read_text()))
    P = pd.DataFrame(P)
    P["rave_z"] = P.rave_original_spacing.map(lambda v: float(v[2]) if isinstance(v, list) and len(v) == 3 else np.nan)
    P["expected_z"] = np.where(P.variant == "half", 2 * P.manifest_true_spacing, P.manifest_true_spacing)
    P["z_err"] = (P.rave_z - P.expected_z).abs()
    D = cloud[["key", "series_uid", "variant", "set", "true_spacing", "thickness", "maker"]].merge(D, on="key", how="left").merge(
        P[["key", "rave_z", "expected_z", "z_err", "dicom_spacing_pos", "instance_monotonic", "sec_download", "sec_rave"]], on="key", how="left")
    D = D.merge(sets[["series_uid", "y1"]], on="series_uid", how="left")
    errs = sorted(p.name for p in (vdir / "errors").glob("*.json")) if (vdir / "errors").exists() else []
    out = dict(tag=tag, n_rows=len(cloud), n_prepared=int(len(P)), n_scored=len(keys), n_errors=len(errs), errors=errs[:20])
    # P2 geometry
    full, half = P[P.variant == "full"], P[P.variant == "half"]
    out["P2"] = dict(full_n=int(len(full)), full_within_0p01=int((full.z_err <= 0.01).sum()), half_n=int(len(half)),
                     half_within_0p02=int((half.z_err <= 0.02).sum()), max_err_full=float(full.z_err.max()) if len(full) else None,
                     max_err_half=float(half.z_err.max()) if len(half) else None, instance_not_monotonic=int((~P.instance_monotonic.astype(bool)).sum()))
    # P5 sanity (A vs B, full) and P3 robustness (C: half - full), each model against its own SD over A and B
    AB = D[(D.variant == "full") & D.set.isin(["A", "B"])].dropna(subset=["ens_l1"])
    v1m, v1z = v1_l1(adir / "arrays_dev_main.npz"), v1_l1(adir / "arrays_dev_zfix.npz")
    AB = AB.assign(v1_l1=AB.series_uid.map(v1m))
    sd15, sdv1 = float(AB.ens_l1.std(ddof=1)), float(AB.v1_l1.std(ddof=1))
    out["P5"] = dict(n_A=int((AB.set == "A").sum()), n_B=int((AB.set == "B").sum()),
                     auroc_s15=float(roc_auc_score(AB.y1, AB.ens_l1)), auroc_v1=float(roc_auc_score(AB.y1, AB.v1_l1)),
                     spearman_s15_v1=float(spearmanr(AB.ens_l1, AB.v1_l1).correlation), sd_l1_s15=sd15, sd_l1_v1=sdv1,
                     note="dev; optimistic for both models; 30 vs 40 exams; descriptive only")
    C = D[D.set == "C"].pivot_table(index="series_uid", columns="variant", values="ens_l1").dropna()
    d15 = (C["half"] - C["full"])
    dv1 = pd.Series({u: v1z.get(u, np.nan) - v1m.get(u, np.nan) for u in C.index}).dropna()
    out["P3"] = dict(n_pairs=int(len(d15)), s15_mean_delta=float(d15.mean()), s15_sd_delta=float(d15.std(ddof=1)),
                     s15_share_ge_quarter_sd=float((d15.abs() >= 0.25 * sd15).mean()),
                     v1_n=int(len(dv1)), v1_mean_delta_zfix_minus_main=float(dv1.mean()), v1_sd_delta=float(dv1.std(ddof=1)),
                     v1_share_ge_quarter_sd=float((dv1.abs() >= 0.25 * sdv1).mean()),
                     note="Sybil-1.5: every second slice minus all slices (RAVE); Sybil v1: z-fix minus main (existing dev files); different interventions on the same series")
    # P6 seeds
    out["P6"] = dict(rule="mean of the 3 seeds' survival logits (scripts/ensemble.py)", mean_between_seed_sd_l1=float(D.seed_sd_l1.mean()),
                     max_between_seed_sd_l1=float(D.seed_sd_l1.max()))
    # P4 timings (cost is taken from the ledger after collection)
    runs = {s: json.loads((vdir / "score" / tag / s / "run.json").read_text()) for s in SEEDS if (vdir / "score" / tag / s / "run.json").exists()}
    out["P4"] = dict(sec_download_median=float(P.sec_download.median()), sec_rave_median=float(P.sec_rave.median()),
                     sec_score_per_seed_total={s: r["sec"] for s, r in runs.items()},
                     sec_score_per_series_per_seed=float(np.mean([r["sec"] for r in runs.values()]) / max(len(keys), 1)) if runs else None,
                     rc={s: r["rc"] for s, r in runs.items()})
    (RES / "pilot").mkdir(parents=True, exist_ok=True)
    D.to_csv(RES / "pilot" / "pilot_scores.csv", index=False, lineterminator="\n")
    (RES / "pilot" / "pilot_summary.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
