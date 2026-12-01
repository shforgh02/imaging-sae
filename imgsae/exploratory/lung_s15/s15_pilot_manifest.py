"""Sybil-1.5 pilot (PILOT_PLAN.md section 2): draw the 100 dev exams (sets A, B, C) and write two lists.
- results/s15/pilot_cloud.csv (+ .gz, LF bytes, gzip level 9, mtime 0): what the cloud job reads. NO outcome and NO set label
  (A = cancers would encode the outcome); rows sorted by series_uid, variant. Every pilot series with 0 < spacing/thickness <= 0.65
  (any set) gets a second row, variant 'half' (every second slice by position).
- results/s15/pilot_sets.csv: series_uid, pid, study_yr, set, y1, thickness, true_spacing, ratio (local analysis only; never sent to the cloud).
usage (venv python, from D:\\Shayan): python -I imgsae/exploratory/lung_s15/s15_pilot_manifest.py <exams_dev.csv> <manifest_dev.csv>
Review round 2 (Neon, 1 Dec 2026): set column and A-B-C order removed from the cloud list; 'half' extended to stretched series of A and B.
"""
import gzip
import hashlib
import json
import sys
from pathlib import Path

import pandas as pd

SEED = 20261201
N_A, N_B, N_C = 30, 40, 30
STRETCH_MAX = 0.65
OUT = Path(__file__).resolve().parent / "results" / "s15"


def main():
    ex_p, man_p = sys.argv[1:3]
    E = pd.read_csv(ex_p, low_memory=False, usecols=["series_uid", "pid", "study_yr", "y1", "thickness", "true_spacing", "ratio"], dtype={"pid": str})
    M = pd.read_csv(man_p, dtype={"pid": str}, usecols=["series_uid", "url", "n_images", "Manufacturer", "ConvolutionKernel"])
    assert E.series_uid.is_unique and M.series_uid.is_unique
    E = E.merge(M, on="series_uid", how="inner", validate="one_to_one")
    assert len(E) == 7336, len(E)
    E = E[E.thickness <= 2.5].copy()                              # as Sybil-1.5's own NLST evaluation
    A = E[E.y1 == 1].sample(n=N_A, random_state=SEED)
    B = E[E.y1 == 0].sample(n=N_B, random_state=SEED)
    rest = E[~E.series_uid.isin(set(A.series_uid) | set(B.series_uid))]
    C = rest[(rest.ratio > 0) & (rest.ratio <= STRETCH_MAX)].sample(n=N_C, random_state=SEED)
    S = pd.concat([A.assign(set="A"), B.assign(set="B"), C.assign(set="C")], ignore_index=True)
    assert S.series_uid.is_unique and len(S) == N_A + N_B + N_C
    S["stretched"] = (S.ratio > 0) & (S.ratio <= STRETCH_MAX)
    rows = []
    for r in S.itertuples(index=False):
        for v in (("full", "half") if r.stretched else ("full",)):
            rows.append(dict(series_uid=r.series_uid, variant=v, url=r.url, n_images=int(r.n_images),
                             true_spacing=float(r.true_spacing), thickness=float(r.thickness), maker=r.Manufacturer, kernel=r.ConvolutionKernel))
    cloud = pd.DataFrame(rows).sort_values(["series_uid", "variant"]).reset_index(drop=True)
    assert not {"y1", "set", "y6", "candx_days"} & set(cloud.columns)
    OUT.mkdir(parents=True, exist_ok=True)
    cloud.to_csv(OUT / "pilot_cloud.csv", index=False, lineterminator="\n")
    b = (OUT / "pilot_cloud.csv").read_bytes()
    (OUT / "pilot_cloud.csv.gz").write_bytes(gzip.compress(b, compresslevel=9, mtime=0))
    S[["series_uid", "pid", "study_yr", "set", "y1", "thickness", "true_spacing", "ratio", "stretched"]].to_csv(OUT / "pilot_sets.csv", index=False, lineterminator="\n")
    info = dict(seed=SEED, n_exams=len(S), n_participants=int(S.pid.nunique()), n_series_runs=len(cloud), sets=S.set.value_counts().to_dict(),
                y1_by_set={k: int(v) for k, v in S.groupby("set").y1.sum().items()},
                stretched_by_set={k: int(v) for k, v in S.groupby("set").stretched.sum().items()},
                makers=cloud[cloud.variant == "full"].maker.value_counts().to_dict(),
                stretched_ratio=dict(min=float(S[S.stretched].ratio.min()), median=float(S[S.stretched].ratio.median()), max=float(S[S.stretched].ratio.max())),
                cloud_csv_sha256=hashlib.sha256(b).hexdigest())
    (OUT / "pilot_manifest.json").write_text(json.dumps(info, indent=1))
    print(json.dumps(info, indent=1))


if __name__ == "__main__":
    main()
