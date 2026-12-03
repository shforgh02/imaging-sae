"""Fine-map pilot (FINE_PILOT_PLAN.md, 3 Dec 2026; NLST dev only, no test data): the scan list.
Group "box": every dev participant with the Sybil authors' tumour boxes (IDC analysis result nlst_sybil = DICOM SR TID 1500, one 2-D box
per slice, POLYLINE in pixel coordinates of the referenced CT image); one scan per participant = the boxed scan of the LATEST screening
year (the scan nearest the diagnosis). Group "ctrl": the 40 non-cancer pilot scans (set B), already on the pilot volume as lossless LZ4.
No outcome is used to choose scans beyond "has a tumour box" (box group) and the pilot's own set B.
usage (D:\\sybil_env\\python.exe -I; needs pandas, pyarrow, pydicom):
  python -I imgsae/exploratory/lung_s15/s15_fine_list.py <idc index dir> <sr download dir>
writes results/s15/fine_cloud.csv, fine_cloud.csv.gz (same LF bytes) and fine_list_summary.json
"""
import gzip
import hashlib
import json
import sys
import time
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from pathlib import Path

import pandas as pd
import pydicom

HERE = Path(__file__).resolve().parent
S15 = HERE / "results" / "s15"
L2 = HERE.parent / "lung_l2" / "results"
NS = "{http://s3.amazonaws.com/doc/2006-03-01/}"


def s3_keys(url):
    assert url.startswith("s3://idc-open-data/") and url.endswith("/*"), url
    q = {"list-type": "2", "prefix": url[len("s3://idc-open-data/"):-1]}
    x = ET.fromstring(urllib.request.urlopen("https://idc-open-data.s3.amazonaws.com/?" + urllib.parse.urlencode(q), timeout=60).read())
    return [(c.find(NS + "Key").text, int(c.find(NS + "Size").text)) for c in x.findall(NS + "Contents")]


def fetch_sr(url, dst):
    if dst.exists(): return dst
    keys = [(k, s) for k, s in s3_keys(url) if not k.endswith("/") and s > 0]
    if len(keys) != 1: raise RuntimeError(f"{url}: {len(keys)} files, expected 1")
    for attempt in range(3):
        try:
            b = urllib.request.urlopen("https://idc-open-data.s3.amazonaws.com/" + urllib.parse.quote(keys[0][0]), timeout=60).read()
            if len(b) == keys[0][1]: dst.write_bytes(b); return dst
        except Exception:
            if attempt == 2: raise
        time.sleep(2)
    raise RuntimeError(f"size mismatch {url}")


def parse_sr(path):
    """-> (referenced CT series UIDs from the evidence, [[sop, x0, y0, x1, y1, tracking id], ...]); x = column, y = row (DICOM SCOORD:
    (0,0) = top-left corner of the top-left pixel)."""
    d = pydicom.dcmread(str(path))
    ev = sorted({s.SeriesInstanceUID for e in d.get("CurrentRequestedProcedureEvidenceSequence", []) for s in e.ReferencedSeriesSequence})
    boxes = []

    def walk(items, tid=None):
        for it in items:
            cn = it.ConceptNameCodeSequence[0].CodeMeaning if "ConceptNameCodeSequence" in it else ""
            if it.ValueType == "TEXT" and cn == "Tracking Identifier": tid = it.TextValue
            if it.ValueType == "SCOORD":
                if it.GraphicType != "POLYLINE": raise RuntimeError(f"{path.name}: graphic type {it.GraphicType}")
                g = [float(v) for v in it.GraphicData]; xs, ys = g[0::2], g[1::2]
                if len(set(round(v, 3) for v in xs)) != 2 or len(set(round(v, 3) for v in ys)) != 2: raise RuntimeError(f"{path.name}: not an axis-aligned box {g}")
                refs = [c.ReferencedSOPSequence[0].ReferencedSOPInstanceUID for c in it.get("ContentSequence", []) if c.ValueType == "IMAGE"]
                if len(refs) != 1: raise RuntimeError(f"{path.name}: {len(refs)} image references for one box")
                boxes.append([refs[0], min(xs), min(ys), max(xs), max(ys), tid])
            if "ContentSequence" in it: walk(it.ContentSequence, tid)
    walk(d.ContentSequence)
    return ev, boxes


def lf_csv_and_gz(df, path_csv):
    b = df.to_csv(index=False, lineterminator="\n").encode()
    path_csv.write_bytes(b); path_csv.with_name(path_csv.name + ".gz").write_bytes(gzip.compress(b, mtime=0))
    return hashlib.sha256(b).hexdigest()


def main():
    idx_dir, sr_dir = Path(sys.argv[1]), Path(sys.argv[2]); sr_dir.mkdir(parents=True, exist_ok=True)
    ix = pd.read_parquet(idx_dir / "idc_index.parquet", columns=["collection_id", "analysis_result_id", "Modality", "StudyInstanceUID", "SeriesInstanceUID",
                                                                "PatientID", "series_aws_url", "instanceCount", "series_size_MB"])
    ix = ix[ix.collection_id == "nlst"]
    dev = pd.read_csv(L2 / "manifest_dev.csv", usecols=["pid", "study_yr", "StudyInstanceUID", "series_uid"])
    test_pids = set(pd.read_csv(L2 / "manifest_test.csv", usecols=["pid"]).pid)
    sr = ix[ix.analysis_result_id == "nlst_sybil"].copy(); sr["pid"] = sr.PatientID.astype(int)
    sr = sr[sr.pid.isin(set(dev.pid))]
    assert not (set(sr.pid) & test_pids), "a test participant in the dev selection"
    yr = dev.drop_duplicates("StudyInstanceUID").set_index("StudyInstanceUID").study_yr
    ct = ix[ix.Modality == "CT"].set_index("SeriesInstanceUID")
    rows, problems, sha = [], {}, {}
    for r in sr.sort_values(["pid", "SeriesInstanceUID"]).itertuples(index=False):
        p = fetch_sr(r.series_aws_url, sr_dir / f"{r.SeriesInstanceUID}.dcm"); sha[r.SeriesInstanceUID] = hashlib.sha256(p.read_bytes()).hexdigest()
        try:
            ev, boxes = parse_sr(p)
            if len(ev) != 1: raise RuntimeError(f"{len(ev)} evidence series")
            if ev[0] not in ct.index: raise RuntimeError("referenced series is not an NLST CT series in the index")
            if not boxes: raise RuntimeError("no boxes")
        except Exception as e:
            problems[r.SeriesInstanceUID] = repr(e)[-300:]; continue
        c = ct.loc[ev[0]]
        rows.append(dict(key=f"{ev[0]}__full", series_uid=ev[0], url=c.series_aws_url, group="box", pid=r.pid, study_yr=int(yr.get(r.StudyInstanceUID, -1)),
                         n_images=int(c.instanceCount), size_mb=round(float(c.series_size_MB), 3), n_box_slices=len(boxes),
                         n_tracking_ids=len({b[5] for b in boxes}), boxes=json.dumps([b[:5] for b in boxes]), sr_series_uid=r.SeriesInstanceUID,
                         in_dev_manifest=bool(ev[0] in set(dev.series_uid))))
    B = pd.DataFrame(rows)
    B = B.sort_values(["pid", "study_yr", "series_uid"]).groupby("pid", as_index=False).tail(1)   # latest screening year per participant
    sets = pd.read_csv(S15 / "pilot_sets.csv"); pc = pd.read_csv(S15 / "pilot_cloud.csv"); pc = pc[pc.variant == "full"].set_index("series_uid")
    ctrl = sets[sets.set == "B"]
    C = pd.DataFrame(dict(key=ctrl.series_uid + "__full", series_uid=ctrl.series_uid, url=[pc.loc[u].url for u in ctrl.series_uid], group="ctrl",
                          pid=ctrl.pid, study_yr=ctrl.study_yr, n_images=[int(pc.loc[u].n_images) for u in ctrl.series_uid], size_mb=float("nan"),
                          n_box_slices=0, n_tracking_ids=0, boxes="[]", sr_series_uid="", in_dev_manifest=True))
    assert not (set(C.pid) & set(B.pid)), "a control participant also has a tumour box"
    F = pd.concat([B, C], ignore_index=True)
    assert F.key.is_unique
    h = lf_csv_and_gz(F, S15 / "fine_cloud.csv")
    summ = dict(n_sr_dev=int(len(sr)), n_sr_parsed=len(rows), problems=problems, n_box_participants=int(len(B)), n_ctrl=int(len(C)),
                box_study_yr=B.study_yr.value_counts().sort_index().to_dict(), box_in_dev_manifest=int(B.in_dev_manifest.sum()),
                box_slices_median=float(B.n_box_slices.median()), box_slices_min=int(B.n_box_slices.min()), box_slices_max=int(B.n_box_slices.max()),
                box_n_tracking_ids=B.n_tracking_ids.value_counts().sort_index().to_dict(), ct_size_mb_total=float(B.size_mb.sum()),
                fine_cloud_sha256_lf=h, sr_sha256=sha)
    (S15 / "fine_list_summary.json").write_text(json.dumps(summ, indent=1, default=int))
    print(json.dumps({k: v for k, v in summ.items() if k != "sr_sha256"}, indent=1, default=int))


if __name__ == "__main__":
    main()
