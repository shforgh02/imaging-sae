"""Sybil-1.5 pilot on NLST dev (imgsae/exploratory/lung_s15/PILOT_PLAN.md). Task sybil15_pilot, app imgsae-s15, volume imgsae-s15.
The authors' code is used unchanged, pinned: pillar-finetune @ PF_COMMIT (installed from its uv.lock) and rave @ RAVE_COMMIT.
usage (from D:\\Shayan, miniconda python, PYTHONUTF8=1, always --detach and --profile; never `modal profile activate`):
  modal run --detach --profile shforghani2002 imgsae/exploratory/lung_s15/cloud/s15_modal.py --step smoke
  ... --step prep --nshard 4 --limit-min 40      (CPU: download + RAVE for every pilot row; rows already done are skipped)
  ... --step score --backbone-rev <sha from smoke>   (L4: the authors' evaluate command, seeds 0-2, on every prepared row)
  ... --step count
Collect each run: python imgsae/exploratory/lung_l2/cloud/collect.py <rid> --profile shforghani2002
Volume: /vol/hf/sybil15 (weights), /vol/hf/home (HF cache incl. the backbone repo), /vol/rve/<key>/out (RAVE folder) + prep.json
(written last = done), /vol/errors/<key>.json, /vol/score/<tag>/<seed>/test.csv|test.pth|run.json, /vol/run_info/*.json.
key = <series_uid>__<variant> (variant full = all slices, half = every second slice by position).
"""
import json
import sys
import time
from pathlib import Path

import modal

TASK, APP, VOL = "sybil15_pilot", "imgsae-s15", "imgsae-s15"
PROFILE_ONLY = "shforghani2002"
PF_COMMIT = "47506d5267cb448867fe415d416910ce6aad9422"
RAVE_COMMIT = "20adeb873021c864e9410fae8898b0c8da309769"
HF_REPO, HF_BACKBONE = "YalaLab/Pillar0-Sybil-1.5", "YalaLab/Pillar0-ChestCT"
SEEDS = ("seed0", "seed1", "seed2")
REF_EXAMPLE, REF_TOL = -1.546875, 0.02          # pillar-finetune README: seed0 on examples/rve_example -> survival [-1.546875] x 6
FA_WHEEL = ("https://github.com/Dao-AILab/flash-attention/releases/download/v2.8.3/"
            "flash_attn-2.8.3+cu12torch2.8cxx11abi${ABI}-cp310-cp310-linux_x86_64.whl")
LOCAL = modal.is_local()
HERE = Path(__file__).resolve().parent if LOCAL else Path("/root/s15")
LIST_GZ = "pilot_cloud.csv.gz"
LIST_LOCAL = (HERE.parent / "results" / "s15" / LIST_GZ) if LOCAL else Path("/root/s15") / LIST_GZ
L2_CLOUD = Path(r"D:\Shayan\imgsae\exploratory\lung_l2\cloud")

image = (modal.Image.debian_slim(python_version="3.10")
         .apt_install("git", "ffmpeg", "libgl1", "libglib2.0-0")
         .pip_install("uv==0.10.12")
         .run_commands(
             f"git clone -q https://github.com/YalaLab/pillar-finetune.git /opt/pf && git -C /opt/pf checkout -q {PF_COMMIT}",
             f"git clone -q https://github.com/YalaLab/rave.git /opt/rave && git -C /opt/rave checkout -q {RAVE_COMMIT}",
             "cd /opt/pf && uv export --frozen --no-hashes --no-dev --no-emit-project --format requirements-txt -o /tmp/req_all.txt",
             "grep -v -i -E '^(flash-attn|flash_attn)' /tmp/req_all.txt > /tmp/req.txt && grep -i 'rad-vision-engine' /tmp/req.txt",
             "uv pip install --system --index-strategy unsafe-best-match --extra-index-url https://download.pytorch.org/whl/cu128 -r /tmp/req.txt",
             "ABI=$(python -c 'import torch; print(str(torch._C._GLIBCXX_USE_CXX11_ABI).upper())') && uv pip install --system --no-deps " + FA_WHEEL,
             # as the authors' README (uv pip install -e ../rad-vision-engine): RAVE finds configs/exporters/*.yaml relative to its source tree
             "uv pip install --system --no-deps -e /opt/rave",
             "python -c \"import vision_engine, rve; assert vision_engine.__file__.startswith('/opt/rave/'), vision_engine.__file__\"",
             "test -f /opt/rave/configs/exporters/video_hevc.yaml && test -f /opt/rave/configs/ct_chest.yaml",
             "python -c 'import torch, flash_attn; print(torch.__version__, flash_attn.__version__)'",
         )
         .env({"HF_HOME": "/vol/hf/home", "TOKENIZERS_PARALLELISM": "false", "WANDB_MODE": "disabled", "PYTHONPATH": "/opt/pf"})
         .add_local_file(str(LIST_LOCAL), f"/root/s15/{LIST_GZ}"))

app = modal.App(APP, image=image)
vol = modal.Volume.from_name(VOL, create_if_missing=True)
hf_secret = modal.Secret.from_name("hf-read")


# ----------------------------------------------------------------------------------------------------------------- helpers (remote)
def _sh(cmd, cwd=None, timeout=3600):
    import subprocess
    t = time.time(); p = subprocess.run(cmd, cwd=cwd, capture_output=True, text=True, timeout=timeout)
    return dict(rc=p.returncode, sec=round(time.time() - t, 2), out=p.stdout[-4000:], err=p.stderr[-4000:])


def _rows():
    import pandas as pd
    return pd.read_csv(f"/root/s15/{LIST_GZ}")


def _s3_keys(url):
    """url = s3://idc-open-data/<uuid>/* -> [(key, size)] via the public S3 REST listing (no credentials)."""
    import urllib.parse
    import urllib.request
    import xml.etree.ElementTree as ET
    assert url.startswith("s3://idc-open-data/") and url.endswith("/*"), url
    prefix = url[len("s3://idc-open-data/"):-1]
    ns = "{http://s3.amazonaws.com/doc/2006-03-01/}"; out = []; token = None
    while True:
        q = {"list-type": "2", "prefix": prefix}
        if token: q["continuation-token"] = token
        x = ET.fromstring(urllib.request.urlopen("https://idc-open-data.s3.amazonaws.com/?" + urllib.parse.urlencode(q), timeout=60).read())
        out += [(c.find(ns + "Key").text, int(c.find(ns + "Size").text)) for c in x.findall(ns + "Contents")]
        if x.find(ns + "IsTruncated").text != "true": break
        token = x.find(ns + "NextContinuationToken").text
    return out


def _download(url, d):
    import os
    import urllib.request
    from concurrent.futures import ThreadPoolExecutor
    keys = _s3_keys(url); os.makedirs(d, exist_ok=True)
    if not keys: raise RuntimeError(f"no files under {url}")

    def get(ks):
        k, size = ks; p = os.path.join(d, k.split("/")[-1])
        for attempt in range(3):
            try:
                urllib.request.urlretrieve("https://idc-open-data.s3.amazonaws.com/" + k, p)
                if os.path.getsize(p) == size: return p
            except Exception:
                if attempt == 2: raise
            time.sleep(2)
        raise RuntimeError(f"size mismatch {k}")
    with ThreadPoolExecutor(16) as ex: return sorted(ex.map(get, keys))


def _geometry(paths):
    """DICOM headers: position along the slice normal, InstanceNumber, thickness; true spacing = median position step."""
    import numpy as np
    import pydicom
    rec = []
    for p in paths:
        h = pydicom.dcmread(p, stop_before_pixels=True)
        o = np.array(h.ImageOrientationPatient, float); n = np.cross(o[:3], o[3:])
        rec.append((float(np.dot(n, np.array(h.ImagePositionPatient, float))), int(h.InstanceNumber), p, float(getattr(h, "SliceThickness", "nan") or "nan")))
    rec.sort()
    z = np.array([r[0] for r in rec]); steps = np.diff(z); inst = np.array([r[1] for r in rec])
    di = np.diff(inst)
    return dict(n_files=len(rec), spacing_pos=float(np.median(np.abs(steps))) if len(steps) else None,
                spacing_min=float(np.abs(steps).min()) if len(steps) else None, spacing_max=float(np.abs(steps).max()) if len(steps) else None,
                thickness=float(np.nanmedian([r[3] for r in rec])),
                instance_monotonic=bool((di > 0).all() or (di < 0).all()), files_by_position=[r[2] for r in rec])


def _half_dir(files_by_position, d):
    """every second slice by position (indices 0, 2, 4, ...): the DICOM files themselves are copied unchanged."""
    import os
    import shutil
    os.makedirs(d, exist_ok=True)
    keep = files_by_position[::2]
    for p in keep: shutil.copy2(p, os.path.join(d, os.path.basename(p)))
    return len(keep)


def _rave(series_dir, key, out_root):
    """the authors' preprocessing, exactly as their README: vision-engine process --config configs/ct_chest.yaml (rave repo)."""
    import csv
    import os
    os.makedirs(out_root, exist_ok=True)
    lst = os.path.join(out_root, "series.csv")
    with open(lst, "w", newline="") as f:
        w = csv.writer(f); w.writerow(["series_path", "accession", "series_number"]); w.writerow([series_dir, key, 1])
    r = _sh(["vision-engine", "process", "--config", "/opt/rave/configs/ct_chest.yaml", "--input-series-csv", lst, "--output", out_root,
             "--workers", "1", "--stop-on-error"], timeout=900)
    mp = os.path.join(out_root, "mapping.csv")
    if r["rc"] != 0 or not os.path.exists(mp): raise RuntimeError(f"RAVE failed rc={r['rc']}: {r['err'][-800:]}")
    import pandas as pd
    m = pd.read_csv(mp); assert len(m) == 1, m
    outp = str(m.iloc[0]["output_path"])
    if not os.path.isdir(outp): raise RuntimeError(f"RAVE output is not a folder: {outp}")
    meta = json.load(open(os.path.join(outp, "metadata.json")))
    return outp, meta, r["sec"]


def _independent_check(series_dir, rve_dir):
    """smoke only: rebuild RAVE's volume independently (SimpleITK, GDCM order, 1.25 mm linear, middle 256 slices, centre crop/pad 256,
    HU clipped to the export range) and compare with the decoded RAVE file; the residual is the video compression (+ any sort difference)."""
    import numpy as np
    import SimpleITK as sitk
    import rve
    r = sitk.ImageSeriesReader(); r.SetFileNames(r.GetGDCMSeriesFileNames(series_dir)); img = r.Execute()
    sp = img.GetSpacing(); sz = img.GetSize(); t = [1.25, 1.25, 1.25]
    rs = sitk.ResampleImageFilter(); rs.SetOutputSpacing(t); rs.SetSize([int(round(sz[i] * sp[i] / t[i])) for i in range(3)])
    rs.SetOutputDirection(img.GetDirection()); rs.SetOutputOrigin(img.GetOrigin()); rs.SetTransform(sitk.Transform()); rs.SetDefaultPixelValue(0)
    rs.SetInterpolator(sitk.sitkLinear); v = sitk.GetArrayFromImage(rs.Execute()).astype(np.float32)
    if v.shape[0] > 256: s0 = (v.shape[0] - 256) // 2; v = v[s0:s0 + 256]
    pad = float(v.min()); out = np.full((v.shape[0], 256, 256), pad, np.float32)
    def win(n):
        if n >= 256: a = (n - 256) // 2; return slice(a, a + 256), slice(0, 256)
        a = (256 - n) // 2; return slice(0, n), slice(a, a + n)
    (sh, dh), (sw, dw) = win(v.shape[1]), win(v.shape[2]); out[:, dh, dw] = v[:, sh, sw]
    ref = np.clip(out, -1024, 3071)
    dec = rve.load_sample(rve_dir, use_hardware_acceleration=False).numpy().astype(np.float32)
    if dec.shape != ref.shape: return dict(shape_ref=list(ref.shape), shape_dec=list(dec.shape), equal_shape=False)
    d = np.abs(dec - ref)
    return dict(equal_shape=True, shape=list(ref.shape), mean_abs_hu=float(d.mean()), p99_abs_hu=float(np.percentile(d, 99)),
                max_abs_hu=float(d.max()), dec_min=float(dec.min()), dec_max=float(dec.max()), sitk_spacing=list(sp))


def _prep_one(row_group, keep_dicom_for_check=False):
    """one series_uid: download once, then every variant listed for it; each finished variant is saved and committed at once."""
    import os
    import shutil
    uid = row_group.iloc[0].series_uid; url = row_group.iloc[0].url; base = f"/tmp/w/{uid}"
    if all(os.path.exists(f"/vol/rve/{uid}__{v}/prep.json") for v in row_group.variant): return [dict(key=f"{uid}__{v}", skipped=True) for v in row_group.variant]
    shutil.rmtree(base, ignore_errors=True); t0 = time.time()
    files = _download(url, f"{base}/dicom"); t_dl = time.time() - t0
    geo = _geometry(files); fbp = geo.pop("files_by_position"); results = []
    for r in row_group.itertuples(index=False):
        key = f"{uid}__{r.variant}"
        if os.path.exists(f"/vol/rve/{key}/prep.json"): results.append(dict(key=key, skipped=True)); continue
        try:
            sdir = f"{base}/dicom"; n_used = geo["n_files"]
            if r.variant == "half": sdir = f"{base}/half"; n_used = _half_dir(fbp, sdir)
            outp, meta, sec_rave = _rave(sdir, key, f"{base}/rve_{r.variant}")
            chk = _independent_check(sdir, outp) if keep_dicom_for_check else None
            dst = f"/vol/rve/{key}"; shutil.rmtree(dst, ignore_errors=True); os.makedirs(dst)
            shutil.copytree(outp, f"{dst}/out")
            pm = meta.get("processing_metadata", {})
            rec = dict(key=key, series_uid=uid, variant=r.variant, set=r.set, n_files_series=geo["n_files"], n_files_used=n_used,
                       dicom_spacing_pos=geo["spacing_pos"], dicom_spacing_min=geo["spacing_min"], dicom_spacing_max=geo["spacing_max"],
                       dicom_thickness=geo["thickness"], instance_monotonic=geo["instance_monotonic"], manifest_true_spacing=r.true_spacing,
                       rave_original_spacing=pm.get("original_spacing"), rave_original_shape=pm.get("original_shape"),
                       rave_final_shape=pm.get("final_shape"), rave_export=meta.get("export_info"), independent_check=chk,
                       sec_download=round(t_dl, 2), sec_rave=sec_rave, out_dir=f"{dst}/out")
            json.dump(rec, open(f"{dst}/prep.json", "w"))          # written last: its presence means the variant is done
            vol.commit(); results.append(rec)
        except Exception as e:
            os.makedirs("/vol/errors", exist_ok=True)
            json.dump(dict(key=key, error=repr(e)[-2000:]), open(f"/vol/errors/{key}.json", "w")); vol.commit()
            results.append(dict(key=key, error=repr(e)[-500:]))
    shutil.rmtree(base, ignore_errors=True)
    return results


def _score_csv(keys, path):
    """the authors' CSV format; y / time_at_event are dummies (alternating y so their metric code has two classes; never read)."""
    import pandas as pd
    pd.DataFrame(dict(accession=keys, image_paths=[json.dumps([f"/vol/rve/{k}/out"]) for k in keys], split="test",
                      y=[i % 2 for i in range(len(keys))], time_at_event=5)).to_csv(path, index=False)


def _score_seed(seed, csv_path, tag, backbone_rev):
    """the authors' command (scripts/validate.sh), one seed; outputs copied to /vol/score/<tag>/<seed>/."""
    import os
    import shutil
    run_root = f"/tmp/run_{tag}"; shutil.rmtree(f"{run_root}/{seed}", ignore_errors=True)
    cmd = ["torchrun", "--nproc_per_node=1", "--master_port=29531", "scripts/train.py", "configs/csv_dataset.yaml",
           "--resume", f"/vol/hf/sybil15/{seed}/epoch=2.ckpt", "--evaluate", "--opts",
           "experiment.name", seed, "engine.max_epochs", "3", "dataset.shared_dataset_kwargs.csv_path", csv_path,
           "main.checkpoints_dir", run_root, "model.kwargs.backbone_kwargs.model_revision", backbone_rev]
    r = _sh(cmd, cwd="/opt/pf", timeout=3000)
    src = f"{run_root}/{seed}/checkpoints/3"; dst = f"/vol/score/{tag}/{seed}"; os.makedirs(dst, exist_ok=True)
    found = {f: os.path.exists(f"{src}/{f}") for f in ("test.csv", "test.pth")}
    for f, ok in found.items():
        if ok: shutil.copy2(f"{src}/{f}", f"{dst}/{f}")
    rec = dict(seed=seed, rc=r["rc"], sec=r["sec"], found=found, err_tail=r["err"][-3000:], out_tail=r["out"][-1500:], cmd=cmd)
    json.dump(rec, open(f"{dst}/run.json", "w")); vol.commit()
    return rec


def _read_survival(test_csv):
    import numpy as np
    import pandas as pd
    t = pd.read_csv(test_csv)
    return {str(a): np.array(s.strip("[]").split(), dtype=float).tolist() for a, s in zip(t.accession, t.survival)}


def _versions():
    import subprocess
    import torch
    import flash_attn
    enc = subprocess.run(["ffmpeg", "-hide_banner", "-h", "encoder=libx265"], capture_output=True, text=True).stdout
    return dict(torch=torch.__version__, cuda=torch.version.cuda, cxx11abi=bool(torch._C._GLIBCXX_USE_CXX11_ABI), flash_attn=flash_attn.__version__,
                gpu=torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
                ffmpeg=subprocess.run(["ffmpeg", "-version"], capture_output=True, text=True).stdout.splitlines()[0],
                libx265_10bit=("yuv420p10le" in enc), pf_commit=PF_COMMIT, rave_commit=RAVE_COMMIT)


def _hf_fetch():
    """weights to /vol/hf/sybil15 (local dir), backbone repo into the HF cache; revisions and SHA-256 recorded."""
    import hashlib
    import os
    from huggingface_hub import HfApi, snapshot_download
    api = HfApi(); info = {}
    for repo in (HF_REPO, HF_BACKBONE): info[repo] = api.model_info(repo).sha
    snapshot_download(HF_REPO, revision=info[HF_REPO], local_dir="/vol/hf/sybil15")
    snapshot_download(HF_BACKBONE, revision=info[HF_BACKBONE])
    sha = {}
    for s in SEEDS:
        h = hashlib.sha256(); f = open(f"/vol/hf/sybil15/{s}/epoch=2.ckpt", "rb")
        for b in iter(lambda: f.read(1 << 24), b""): h.update(b)
        sha[s] = h.hexdigest()
    ex = {}
    for p in ("/vol/hf/sybil15/rve-example/volume.mp4", "/opt/pf/examples/rve_example/volume.mp4"):
        ex[p] = hashlib.sha256(open(p, "rb").read()).hexdigest() if os.path.exists(p) else None
    vol.commit()
    return dict(revisions=info, ckpt_sha256=sha, example_sha256=ex)


# ----------------------------------------------------------------------------------------------------------------- functions
@app.function(gpu="L4", cpu=4, memory=32 * 1024, timeout=40 * 60, retries=0, volumes={"/vol": vol}, secrets=[hf_secret])
def smoke():
    """P1 (the authors' own check) + the whole chain on the first 2 'full' rows (with the independent HU check)."""
    import os
    os.makedirs("/vol/run_info", exist_ok=True)
    out = dict(versions=_versions(), t0=time.strftime("%Y-%m-%dT%H:%M:%S"))
    out["hf"] = _hf_fetch(); rev = out["hf"]["revisions"][HF_BACKBONE]
    # P1: seed0 on the authors' example, their own CSV (examples/nlst.csv -> examples/rve_example)
    p1 = _score_seed("seed0", "examples/nlst.csv", "p1_example", rev)
    surv = _read_survival("/vol/score/p1_example/seed0/test.csv") if p1["found"]["test.csv"] else {}
    v = surv.get("example")
    out["P1"] = dict(run=p1, survival=v, pass_=bool(v is not None and len(v) == 6 and all(abs(x - REF_EXAMPLE) <= REF_TOL for x in v)))
    if not out["P1"]["pass_"]:
        out["STOPPED"] = "P1 failed"; json.dump(out, open("/vol/run_info/smoke.json", "w")); vol.commit(); return out
    # chain: first 2 'full' rows of the pilot list
    R = _rows(); first = R[R.variant == "full"].series_uid.drop_duplicates().iloc[:2].tolist()
    chain = []
    for uid in first: chain += _prep_one(R[(R.series_uid == uid) & (R.variant == "full")], keep_dicom_for_check=True)
    keys = [c["key"] for c in chain if "error" not in c]
    _score_csv(keys, "/tmp/smoke.csv"); s0 = _score_seed("seed0", "/tmp/smoke.csv", "smoke_chain", rev)
    surv = _read_survival("/vol/score/smoke_chain/seed0/test.csv") if s0["found"]["test.csv"] else {}
    import math
    out["chain"] = dict(prep=chain, score=s0, survival=surv, finite=bool(surv) and all(math.isfinite(x) for s in surv.values() for x in s))
    os.makedirs("/vol/run_info", exist_ok=True); json.dump(out, open("/vol/run_info/smoke.json", "w")); vol.commit()
    return out


@app.function(cpu=4, memory=16 * 1024, timeout=45 * 60, retries=0, volumes={"/vol": vol})
def prep(shard: int, nshard: int, limit_min: float):
    """download + RAVE for the pilot rows of this shard (by series_uid); skips variants already done; soft stop at limit_min."""
    t0 = time.time(); R = _rows(); uids = sorted(R.series_uid.unique()); mine = [u for i, u in enumerate(uids) if i % nshard == shard]
    res = []
    for u in mine:
        if (time.time() - t0) / 60 > limit_min: res.append(dict(stopped_at=u)); break
        res += _prep_one(R[R.series_uid == u])
    return dict(shard=shard, n_uids=len(mine), results=res, minutes=round((time.time() - t0) / 60, 2))


@app.function(gpu="L4", cpu=8, memory=32 * 1024, timeout=45 * 60, retries=0, volumes={"/vol": vol}, secrets=[hf_secret])
def score(backbone_rev: str, tag: str = "pilot"):
    """the authors' evaluate command for seeds 0-2 on every prepared row (prep.json present)."""
    import os
    vol.reload()
    keys = sorted(k for k in os.listdir("/vol/rve") if os.path.exists(f"/vol/rve/{k}/prep.json"))
    _score_csv(keys, f"/tmp/{tag}.csv")
    runs = [_score_seed(s, f"/tmp/{tag}.csv", tag, backbone_rev) for s in SEEDS]
    return dict(n_keys=len(keys), runs=[{k: v for k, v in r.items() if k != "cmd"} for r in runs], versions=_versions())


@app.function(cpu=1, memory=2048, timeout=10 * 60, retries=0, volumes={"/vol": vol})
def count():
    import os
    vol.reload()
    done = [k for k in os.listdir("/vol/rve") if os.path.exists(f"/vol/rve/{k}/prep.json")] if os.path.isdir("/vol/rve") else []
    errs = os.listdir("/vol/errors") if os.path.isdir("/vol/errors") else []
    return dict(n_done=len(done), n_errors=len(errs), errors=errs[:50])


# ----------------------------------------------------------------------------------------------------------------- local entrypoint
def _check_gz():
    import gzip
    import hashlib
    csv = (HERE.parent / "results" / "s15" / "pilot_cloud.csv").read_bytes().replace(b"\r\n", b"\n")
    if gzip.decompress(LIST_LOCAL.read_bytes()) != csv: raise SystemExit("REFUSED: pilot_cloud.csv.gz does not hold the bytes of pilot_cloud.csv")
    return hashlib.sha256(csv).hexdigest()


@app.local_entrypoint()
def main(step: str = "smoke", nshard: int = 4, limit_min: float = 40.0, backbone_rev: str = ""):
    sys.path.insert(0, str(L2_CLOUD)); import launch as LN
    profile = LN.client_profile()
    if profile != PROFILE_ONLY: raise SystemExit(f"REFUSED: the pilot runs on {PROFILE_ONLY} only (got {profile})")
    print("pilot list sha256 (LF bytes):", _check_gz())
    if step == "smoke":
        LN.launch(smoke, TASK, APP, "s15_smoke", 40, "L4", 4, 32, result_name="s15_smoke", profile=profile)
    elif step == "prep":
        assert 1 <= nshard <= 4 and limit_min <= 40
        LN.launch_many(prep, [(s, nshard, limit_min) for s in range(nshard)], TASK, APP, "s15_prep", 45, None, 4, 16, result_name="s15_prep", profile=profile)
    elif step == "score":
        if len(backbone_rev) != 40: raise SystemExit("REFUSED: give --backbone-rev (the 40-character revision recorded by the smoke)")
        LN.launch(score, TASK, APP, "s15_score", 45, "L4", 8, 32, args=(backbone_rev,), result_name="s15_score", profile=profile)
    elif step == "count":
        LN.launch(count, TASK, APP, "s15_count", 10, None, 1, 2, result_name="s15_count", profile=profile)
    else:
        raise SystemExit(f"unknown step {step}")
