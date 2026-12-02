"""Step 3 (STEP3_PLAN.md): the cloud list for the LIDC-IDRI probe run. One row per reader annotation (SEG) of every nodule group, with the
CT series it belongs to. NO rating, no volume/diameter, no reader text: the cloud never sees a label.
Columns: ct_series_uid, patient_id, ct_url, tracking_id, n_annotations (of this nodule group), seg_series_uid, seg_url, seg_sop_uid.
Rows sorted by ct_series_uid, tracking_id, seg_series_uid. Also writes the .gz (gzip level 9, mtime 0, LF bytes) carried by the image.
usage (mibg env, -I): python -I p3_lidc_list.py <idc index dir> <annotations.csv> <results dir>
"""
import gzip
import hashlib
import json
import sys
from pathlib import Path

import pandas as pd
import pyarrow.parquet as pq


def main():
    idx, ann, out = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
    A = pd.read_csv(ann, low_memory=False)
    assert A.sr_series_uid.is_unique and (A.n_seg_candidates == 1).all(), "every SR must match exactly one SEG"
    I = pq.read_table(idx / "idc_index.parquet", columns=["collection_id", "SeriesInstanceUID", "Modality", "series_aws_url", "instanceCount"]).to_pandas()
    I = I[(I.collection_id == "lidc_idri") & (I.Modality == "CT")].rename(columns={"SeriesInstanceUID": "ct_series_uid", "series_aws_url": "ct_url",
                                                                                  "instanceCount": "ct_n_images"})
    n = A.groupby(["ct_series_uid", "tracking_id"]).size().rename("n_annotations").reset_index()
    L = A.merge(n, on=["ct_series_uid", "tracking_id"]).merge(I[["ct_series_uid", "ct_url", "ct_n_images"]], on="ct_series_uid", how="left", validate="many_to_one")
    assert L.ct_url.notna().all(), "an annotated CT series is not in the index"
    L = L[["ct_series_uid", "patient_id", "ct_url", "ct_n_images", "tracking_id", "n_annotations", "seg_series_uid", "seg_url", "seg_sop_uid"]]
    L = L.sort_values(["ct_series_uid", "tracking_id", "seg_series_uid"]).reset_index(drop=True)
    p = out / "p3_cloud_list.csv"; L.to_csv(p, index=False, lineterminator="\n"); b = p.read_bytes()
    (out / "p3_cloud_list.csv.gz").write_bytes(gzip.compress(b, compresslevel=9, mtime=0))
    info = dict(rows=len(L), ct_series=int(L.ct_series_uid.nunique()), patients=int(L.patient_id.nunique()),
                nodule_groups=int(L[["ct_series_uid", "tracking_id"]].drop_duplicates().shape[0]), sha256=hashlib.sha256(b).hexdigest(),
                columns=list(L.columns))
    (out / "p3_cloud_list.json").write_text(json.dumps(info, indent=1)); print(json.dumps(info, indent=1))


if __name__ == "__main__":
    main()
