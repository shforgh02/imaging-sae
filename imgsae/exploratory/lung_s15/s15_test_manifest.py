"""Sybil-1.5 test run (TEST_PLAN.md section 5): the cloud lists of the 6,715 test exams, split by participant into halves A and B.
results/s15/test_A_cloud.csv(.gz) and test_B_cloud.csv(.gz): series_uid, variant (full), url, n_images, true_spacing, thickness, maker, kernel.
No outcome, no form score, no set label; rows sorted by series_uid. Half = parity of the first byte of md5(pid).
usage (venv python, from D:\\Shayan): python -I imgsae/exploratory/lung_s15/s15_test_manifest.py <exams_test.csv> <manifest_test.csv>
"""
import gzip
import hashlib
import json
import sys
from pathlib import Path

import pandas as pd

OUT = Path(__file__).resolve().parent / "results" / "s15"


def main():
    ex_p, man_p = sys.argv[1:3]
    E = pd.read_csv(ex_p, low_memory=False, usecols=["series_uid", "pid", "study_yr", "thickness", "true_spacing"], dtype={"pid": str})
    M = pd.read_csv(man_p, dtype={"pid": str}, usecols=["series_uid", "url", "n_images", "Manufacturer", "ConvolutionKernel"])
    assert E.series_uid.is_unique and M.series_uid.is_unique and len(E) == 6715, len(E)
    E = E.merge(M, on="series_uid", how="left", validate="one_to_one")
    assert E.url.notna().all(), "test exam without a scan URL"
    E["half"] = E.pid.map(lambda p: "A" if hashlib.md5(str(p).encode()).digest()[0] % 2 == 0 else "B")
    info = dict(n=len(E), n_le_2p5=int((E.thickness <= 2.5).sum()), participants=int(E.pid.nunique()))
    for h in ("A", "B"):
        C = E[E.half == h].rename(columns={"Manufacturer": "maker", "ConvolutionKernel": "kernel"})
        C = C.assign(variant="full")[["series_uid", "variant", "url", "n_images", "true_spacing", "thickness", "maker", "kernel"]]
        C = C.sort_values("series_uid").reset_index(drop=True)
        p = OUT / f"test_{h}_cloud.csv"; C.to_csv(p, index=False, lineterminator="\n"); b = p.read_bytes()
        (OUT / f"test_{h}_cloud.csv.gz").write_bytes(gzip.compress(b, compresslevel=9, mtime=0))
        info[h] = dict(n=len(C), n_le_2p5=int((C.thickness <= 2.5).sum()), participants=int(E[E.half == h].pid.nunique()), sha256=hashlib.sha256(b).hexdigest())
    assert info["A"]["n"] + info["B"]["n"] == len(E)
    assert not set(E[E.half == "A"].pid) & set(E[E.half == "B"].pid), "a participant in both halves"
    (OUT / "test_manifest.json").write_text(json.dumps(info, indent=1)); print(json.dumps(info, indent=1))


if __name__ == "__main__":
    main()
