"""Step 3a (plan round 2, step 3; free, on the PC): the LIDC-IDRI nodule table from the public IDC copies of the LIDC annotations
(DICOM SR "evaluations" + DICOM SEG outlines, Fedorov et al. conversion; analysis_result_id dicom_lidc_idri_nodules).
Downloads every SR (one per reader per nodule; public bucket idc-open-data, anonymous HTTPS), records sha256, parses: patient, CT series,
nodule tracking id (pylidc cluster), annotation id, referenced SEG SOP UID, pylidc volume / diameter / surface area, the 9 ratings.
Matches each SR to its SEG series (same patient + study, description "Segmentation of <same text>") for the cloud list.
No image and no model output is read. Ratings stay on this PC (the cloud list has no rating).
usage (mibg conda env: pyarrow + pydicom; run with -I):
  python -I p3_lidc_labels.py <idc index dir> <data dir (outside git)> <results dir>
writes <data>/sr/<SeriesInstanceUID>.dcm, <data>/sr_manifest.csv (sha256), <data>/annotations.csv (one row per reader annotation),
<results>/p3_labels_summary.json (counts only).
"""
import concurrent.futures as cf
import hashlib
import json
import os
import re
import sys
import time
import urllib.request
from pathlib import Path

import pandas as pd
import pyarrow.parquet as pq
import pydicom

BUCKET = "https://idc-open-data.s3.amazonaws.com"
RATINGS = ("Subtlety score", "Internal structure", "Calcification", "Sphericity", "Margin", "Lobular Pattern", "Spiculation", "Texture", "Malignancy")


def _get(url, tries=4):
    for k in range(tries):
        try:
            return urllib.request.urlopen(url, timeout=60).read()
        except Exception:
            if k == tries - 1: raise
            time.sleep(2 * (k + 1))


def fetch(row, sr_dir):
    """list the one object of this SR series and download it (skip if present with a recorded hash)."""
    p = sr_dir / f"{row.SeriesInstanceUID}.dcm"
    if p.exists() and p.stat().st_size > 0:
        return row.SeriesInstanceUID, hashlib.sha256(p.read_bytes()).hexdigest(), "cached"
    pre = row.series_aws_url.replace("s3://idc-open-data/", "").rstrip("*")
    keys = re.findall(r"<Key>([^<]+)</Key>", _get(f"{BUCKET}/?list-type=2&prefix={pre}").decode())
    if len(keys) != 1: raise RuntimeError(f"{row.SeriesInstanceUID}: {len(keys)} objects")
    b = _get(f"{BUCKET}/{keys[0]}"); tmp = p.with_suffix(".tmp"); tmp.write_bytes(b); os.replace(tmp, p)
    return row.SeriesInstanceUID, hashlib.sha256(b).hexdigest(), keys[0]


def _items(seq):
    for it in seq:
        yield it
        if "ContentSequence" in it: yield from _items(it.ContentSequence)


def _name(it):
    return it.ConceptNameCodeSequence[0].CodeMeaning if "ConceptNameCodeSequence" in it else None


def parse(path):
    """one SR: the single measurement group (asserted)."""
    d = pydicom.dcmread(path)
    groups = [it for it in _items(d.ContentSequence) if _name(it) == "Measurement Group"]
    if len(groups) != 1: raise RuntimeError(f"{path.name}: {len(groups)} measurement groups")
    rec = dict(sr_series_uid=d.SeriesInstanceUID, patient_id=d.PatientID, study_uid=d.StudyInstanceUID, sr_description=d.SeriesDescription)
    for it in groups[0].ContentSequence:
        n, t = _name(it), it.ValueType
        if n == "Tracking Identifier": rec["tracking_id"] = it.TextValue
        elif n == "Tracking Unique Identifier": rec["tracking_uid"] = it.UID
        elif n == "Referenced Segment": rec["seg_sop_uid"] = it.ReferencedSOPSequence[0].ReferencedSOPInstanceUID
        elif n == "Source series for segmentation": rec["ct_series_uid"] = it.UID
        elif t == "NUM" and n in ("Volume", "Diameter", "Surface area of mesh"):
            rec[{"Volume": "vol_mm3", "Diameter": "diam_mm", "Surface area of mesh": "area_mm2"}[n]] = float(it.MeasuredValueSequence[0].NumericValue)
        elif t == "CODE" and n in RATINGS:
            c = it.ConceptCodeSequence[0]; k = n.split()[0].lower()
            rec[f"{k}_meaning"] = c.CodeMeaning; rec[f"{k}_code"] = f"{c.CodeValue}|{c.CodingSchemeDesignator}"
    m = re.match(r"(.*) evaluations$", rec["sr_description"])
    rec["annotation_text"] = m.group(1) if m else rec["sr_description"]
    return rec


def main():
    idx, data, res = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
    sr_dir = data / "sr"; sr_dir.mkdir(parents=True, exist_ok=True); res.mkdir(parents=True, exist_ok=True)
    I = pq.read_table(idx / "idc_index.parquet", columns=["collection_id", "analysis_result_id", "PatientID", "StudyInstanceUID", "SeriesInstanceUID",
                                                         "Modality", "SeriesDescription", "series_aws_url", "series_size_MB"]).to_pandas()
    I = I[(I.collection_id == "lidc_idri") & (I.analysis_result_id == "dicom_lidc_idri_nodules")]
    SR, SEG = I[I.Modality == "SR"].reset_index(drop=True), I[I.Modality == "SEG"].reset_index(drop=True)
    print(f"SR {len(SR)}, SEG {len(SEG)}", flush=True)
    man, errs = [], []
    with cf.ThreadPoolExecutor(16) as ex:
        futs = {ex.submit(fetch, r, sr_dir): r.SeriesInstanceUID for r in SR.itertuples(index=False)}
        for i, f in enumerate(cf.as_completed(futs)):
            try: uid, h, key = f.result(); man.append(dict(sr_series_uid=uid, sha256=h, key=key))
            except Exception as e: errs.append(dict(sr_series_uid=futs[f], error=repr(e)[-300:]))
            if (i + 1) % 1000 == 0: print(f"  {i + 1}/{len(SR)}", flush=True)
    pd.DataFrame(man).sort_values("sr_series_uid").to_csv(data / "sr_manifest.csv", index=False, lineterminator="\n")
    if errs: raise SystemExit(f"{len(errs)} downloads failed, e.g. {errs[:3]}")
    A = pd.DataFrame([parse(sr_dir / f"{u}.dcm") for u in sorted(SR.SeriesInstanceUID)])
    # SEG match: same patient and study, description "Segmentation of <annotation text>"
    S = SEG.assign(annotation_text=SEG.SeriesDescription.str.replace(r"^Segmentation of ", "", regex=True))
    S = S.rename(columns={"PatientID": "patient_id", "StudyInstanceUID": "study_uid", "SeriesInstanceUID": "seg_series_uid", "series_aws_url": "seg_url"})
    S = S[["patient_id", "study_uid", "annotation_text", "seg_series_uid", "seg_url"]]
    n_cand = S.groupby(["patient_id", "study_uid", "annotation_text"]).size().rename("n_seg_candidates").reset_index()
    A = A.merge(n_cand, on=["patient_id", "study_uid", "annotation_text"], how="left")
    A = A.merge(S, on=["patient_id", "study_uid", "annotation_text"], how="left")   # ambiguous matches stay as several rows; the cloud keeps the one
    A.to_csv(data / "annotations.csv", index=False, lineterminator="\n")           # whose SOP UID equals seg_sop_uid
    one = A.drop_duplicates("sr_series_uid")
    nod = one.groupby(["patient_id", "ct_series_uid", "tracking_id"]).size()
    summ = dict(n_sr=len(SR), n_seg=len(SEG), n_annotations=int(len(one)), n_patients=int(one.patient_id.nunique()),
                n_ct_series=int(one.ct_series_uid.nunique()), n_nodules=int(len(nod)),
                nodules_by_n_readers={str(k): int(v) for k, v in nod.value_counts().sort_index().items()},
                seg_candidates={str(k): int(v) for k, v in one.n_seg_candidates.fillna(0).astype(int).value_counts().sort_index().items()},
                missing={c: int(one[c].isna().sum()) for c in ("tracking_id", "seg_sop_uid", "ct_series_uid", "vol_mm3", "diam_mm", "malignancy_meaning")},
                rating_meanings={k: one[f"{k}_meaning"].value_counts().to_dict() for k in ("subtlety", "internal", "calcification", "sphericity", "margin",
                                                                                         "lobular", "spiculation", "texture", "malignancy")})
    (res / "p3_labels_summary.json").write_text(json.dumps(summ, indent=1)); print(json.dumps(summ, indent=1)[:4000])


if __name__ == "__main__":
    main()
