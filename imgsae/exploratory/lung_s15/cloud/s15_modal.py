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
# lists (TEST_PLAN.md section 5): each list runs on one account and is booked to one task
LISTS = {"pilot": ("pilot_cloud.csv.gz", "shforghani2002", "sybil15_pilot"), "test_A": ("test_A_cloud.csv.gz", "armanfo", "sybil15_test"),
         "test_B": ("test_B_cloud.csv.gz", "forghanishayan", "sybil15_test"),
         "fine": ("fine_cloud.csv.gz", "shforghani2002", "s15_fine_pilot")}        # fine-map pilot (FINE_PILOT_PLAN.md, 3 Dec; dev only)
PROFILE_TASK = {v[1]: v[2] for v in LISTS.values()}
PF_COMMIT = "47506d5267cb448867fe415d416910ce6aad9422"
RAVE_COMMIT = "20adeb873021c864e9410fae8898b0c8da309769"
HF_REPO, HF_BACKBONE = "YalaLab/Pillar0-Sybil-1.5", "YalaLab/Pillar0-ChestCT"
HF_PINNED = {HF_REPO: "8822380c58ce4d111486bce319a9ff226fd80537", HF_BACKBONE: "b9dfd833a947744382d4f1bd73b5dd72fcb58b34"}   # recorded by smoke 058
SEEDS = ("seed0", "seed1", "seed2")
SCORE_TIMEOUT_MIN, SEED_TIMEOUT_S = 55, 16 * 60   # pilot/hooked functions     # 3 seeds x 16 min + model download/start < 55 min (the function's hard limit)
TEST_SEED_TIMEOUT_S = 17 * 60                        # test chunks: per seed, capped by the time left (review B)
TEST_TIMEOUT_MIN = 70
# P1 reference: seed0 on examples/rve_example. The README's [-1.546875] x 6 (test loss 0.5797) is from an OLDER checkpoint (GitHub issue #3,
# YalaLab/pillar-finetune, closed 18 Jun 2026: commit 9a21234 switched test_setup.sh to Pillar0-Sybil-1.5 without updating the numbers);
# with the current Sybil-1.5 seed0 (md5 9de5c2c1146d17cae66117aed5a873bc in that issue) the example gives [-2.21875] x 6, test loss 0.6579.
REF_EXAMPLE, REF_TOL, REF_README_OLD = -2.21875, 0.04, -1.546875   # 0.04 = about 2-3 bf16 steps at this size (GPU differences)
REF_SEED0_MD5 = "9de5c2c1146d17cae66117aed5a873bc"
FA_WHEEL = ("https://github.com/Dao-AILab/flash-attention/releases/download/v2.8.3/"
            "flash_attn-2.8.3%2Bcu12torch2.8cxx11abi${ABI}-cp310-cp310-linux_x86_64.whl")   # '+' percent-encoded (review round 2)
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
         .add_local_file(str(LIST_LOCAL), f"/root/s15/{LIST_GZ}")
         .add_local_file(str(LIST_LOCAL.with_name("test_A_cloud.csv.gz")), "/root/s15/test_A_cloud.csv.gz")
         .add_local_file(str(LIST_LOCAL.with_name("test_B_cloud.csv.gz")), "/root/s15/test_B_cloud.csv.gz")
         .add_local_file(str(LIST_LOCAL.with_name("fine_cloud.csv.gz")), "/root/s15/fine_cloud.csv.gz")
         .add_local_file(str(LIST_LOCAL.parent / "fine" / "finder_v1.npz"), "/root/s15/finder_v1.npz")   # B1: dev-trained finder
         .add_local_file(str(LIST_LOCAL.with_name("lidc_cloud.csv.gz")), "/root/s15/lidc_cloud.csv.gz"))   # LIDC test (LIDC_PLAN.md): step 3's list

app = modal.App(APP, image=image)
vol = modal.Volume.from_name(VOL, create_if_missing=True)
hf_secret = modal.Secret.from_name("hf-read")


# ----------------------------------------------------------------------------------------------------------------- helpers (remote)
def _sh(cmd, cwd=None, timeout=3600):
    """run in its own process group; on timeout the whole group (torchrun and its workers) is killed; rc='timeout'."""
    import os
    import signal
    import subprocess
    t = time.time(); p = subprocess.Popen(cmd, cwd=cwd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, start_new_session=True)
    try:
        out, err = p.communicate(timeout=timeout); rc = p.returncode
    except subprocess.TimeoutExpired:
        try: os.killpg(p.pid, signal.SIGKILL)
        except ProcessLookupError: pass
        out, err = p.communicate(); rc = "timeout"
    return dict(rc=rc, sec=round(time.time() - t, 2), out=(out or "")[-4000:], err=(err or "")[-4000:])


def _rows(list_name="pilot"):
    import pandas as pd
    return pd.read_csv(f"/root/s15/{LISTS[list_name][0]}")


import threading
_COMMIT_LOCK = threading.RLock()     # review B (1 Dec): held across every /vol write AND the commit (prep threads)


def _commit():
    with _COMMIT_LOCK: vol.commit()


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
    import shutil
    import urllib.parse
    import urllib.request
    from concurrent.futures import ThreadPoolExecutor
    keys = [(k, s) for k, s in _s3_keys(url) if not k.endswith("/") and s > 0]; os.makedirs(d, exist_ok=True)
    if not keys: raise RuntimeError(f"no files under {url}")

    def get(ks):
        k, size = ks; p = os.path.join(d, k.split("/")[-1])
        for attempt in range(3):
            try:
                with urllib.request.urlopen("https://idc-open-data.s3.amazonaws.com/" + urllib.parse.quote(k), timeout=60) as r, open(p, "wb") as f:
                    shutil.copyfileobj(r, f)
                if os.path.getsize(p) == size: return p
            except Exception:
                if attempt == 2: raise
            time.sleep(2)
        raise RuntimeError(f"size mismatch {k}")
    with ThreadPoolExecutor(16) as ex: return sorted(ex.map(get, keys))


def _wjson(obj, path):
    with open(path, "w") as f: json.dump(obj, f)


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
             "--workers", "1", "--stop-on-error"], cwd="/opt/rave", timeout=900)
    mp = os.path.join(out_root, "mapping.csv")
    tail = f"rc={r['rc']} stdout: {r['out'][-1200:]} stderr: {r['err'][-1200:]}"
    if r["rc"] != 0 or not os.path.exists(mp) or os.path.getsize(mp) == 0: raise RuntimeError(f"RAVE failed {tail}")
    import pandas as pd
    try: m = pd.read_csv(mp)
    except pd.errors.EmptyDataError: m = pd.DataFrame()        # RAVE caught a per-series error itself (rc 0, empty mapping): keep its log
    if len(m) != 1 or "output_path" not in m.columns: raise RuntimeError(f"RAVE mapping has {len(m)} rows / columns {list(m.columns)}; {tail}")
    outp = str(m.iloc[0]["output_path"])
    if not os.path.isdir(outp) or not os.path.exists(os.path.join(outp, "metadata.json")): raise RuntimeError(f"RAVE output is not a folder with metadata.json: {outp}; {tail}")
    with open(os.path.join(outp, "metadata.json")) as f: meta = json.load(f)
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
    rs.SetInterpolator(sitk.sitkLinear); v = sitk.GetArrayFromImage(rs.Execute(img)).astype(np.float32)
    if v.shape[0] > 256: s0 = (v.shape[0] - 256) // 2; v = v[s0:s0 + 256]
    pad = float(v.min()); out = np.full((v.shape[0], 256, 256), pad, np.float32)
    def win(n):
        if n >= 256: a = (n - 256) // 2; return slice(a, a + 256), slice(0, 256)
        a = (256 - n) // 2; return slice(0, n), slice(a, a + n)
    (sh, dh), (sw, dw) = win(v.shape[1]), win(v.shape[2]); out[:, dh, dw] = v[:, sh, sw]
    ref = np.clip(out, -1024, 3071)
    dec = rve.load_sample(rve_dir, use_hardware_acceleration=False).numpy().astype(np.float32)
    if dec.shape != ref.shape: return dict(shape_ref=list(ref.shape), shape_dec=list(dec.shape), equal_shape=False)
    d = np.abs(dec - ref); dflip = np.abs(dec - ref[::-1])     # RAVE sorts by InstanceNumber, GDCM by position: report both z orders
    return dict(equal_shape=True, shape=list(ref.shape), mean_abs_hu=float(d.mean()), p99_abs_hu=float(np.percentile(d, 99)),
                max_abs_hu=float(d.max()), mean_abs_hu_zflipped=float(dflip.mean()), dec_min=float(dec.min()), dec_max=float(dec.max()),
                sitk_spacing=list(sp))


def _prep_one(row_group, keep_dicom_for_check=False):
    """one series_uid: download once, then every variant listed for it; each finished variant is saved and committed at once."""
    import os
    import shutil
    uid = row_group.iloc[0].series_uid; url = row_group.iloc[0].url; base = f"/tmp/w/{uid}"
    if all(os.path.exists(f"/vol/rve/{uid}__{v}/prep.json") for v in row_group.variant): return [dict(key=f"{uid}__{v}", skipped=True) for v in row_group.variant]
    shutil.rmtree(base, ignore_errors=True); t0 = time.time(); results = []
    try:
        files = _download(url, f"{base}/dicom"); t_dl = time.time() - t0
        geo = _geometry(files); fbp = geo.pop("files_by_position")
    except Exception as e:                                   # a bad series must not stop the shard: every variant gets an error record
        with _COMMIT_LOCK:
            os.makedirs("/vol/errors", exist_ok=True)
            for v in row_group.variant:
                if os.path.exists(f"/vol/rve/{uid}__{v}/prep.json"): continue
                _wjson(dict(key=f"{uid}__{v}", stage="download_or_geometry", error=repr(e)[-2000:]), f"/vol/errors/{uid}__{v}.json")
                results.append(dict(key=f"{uid}__{v}", error=repr(e)[-500:]))
            try: vol.commit()
            except Exception: pass
        shutil.rmtree(base, ignore_errors=True)
        return results
    for r in row_group.itertuples(index=False):
        key = f"{uid}__{r.variant}"
        if os.path.exists(f"/vol/rve/{key}/prep.json"): results.append(dict(key=key, skipped=True)); continue
        try:
            sdir = f"{base}/dicom"; n_used = geo["n_files"]
            if r.variant == "half": sdir = f"{base}/half"; n_used = _half_dir(fbp, sdir)
            outp, meta, sec_rave = _rave(sdir, key, f"{base}/rve_{r.variant}")
            chk = None
            if keep_dicom_for_check:                               # informational only: a fault here must not fail the variant
                try: chk = _independent_check(sdir, outp)
                except Exception as e: chk = dict(check_error=repr(e)[-800:])
            dst = f"/vol/rve/{key}"; pm = meta.get("processing_metadata", {})
            rec = dict(key=key, series_uid=uid, variant=r.variant, n_files_series=geo["n_files"], n_files_used=n_used,
                       dicom_spacing_pos=geo["spacing_pos"], dicom_spacing_min=geo["spacing_min"], dicom_spacing_max=geo["spacing_max"],
                       dicom_thickness=geo["thickness"], instance_monotonic=geo["instance_monotonic"], manifest_true_spacing=r.true_spacing,
                       rave_original_spacing=pm.get("original_spacing"), rave_original_shape=pm.get("original_shape"),
                       rave_final_shape=pm.get("final_shape"), rave_export=meta.get("export_info"), independent_check=chk,
                       sec_download=round(t_dl, 2), sec_rave=sec_rave, out_dir=f"{dst}/out")
            with _COMMIT_LOCK:                                    # all /vol writes + commit under one lock (threads)
                shutil.rmtree(dst, ignore_errors=True); os.makedirs(dst); shutil.copytree(outp, f"{dst}/out")
                _wjson(rec, f"{dst}/prep.json.tmp"); os.replace(f"{dst}/prep.json.tmp", f"{dst}/prep.json")   # atomic; written last = done
                if os.path.exists(f"/vol/errors/{key}.json"): os.remove(f"/vol/errors/{key}.json")   # an earlier failure is superseded
                vol.commit()
            results.append(rec)
        except Exception as e:
            with _COMMIT_LOCK:
                if os.path.exists(f"/vol/rve/{key}") and not os.path.exists(f"/vol/rve/{key}/prep.json"): shutil.rmtree(f"/vol/rve/{key}", ignore_errors=True)
                os.makedirs("/vol/errors", exist_ok=True)
                _wjson(dict(key=key, stage="rave_or_copy", error=repr(e)[-2000:]), f"/vol/errors/{key}.json")
                try: vol.commit()
                except Exception: pass
            results.append(dict(key=key, error=repr(e)[-500:]))
    shutil.rmtree(base, ignore_errors=True)
    return results


def _score_csv(keys, path):
    """the authors' CSV format; y / time_at_event are DUMMIES (never read by us): alternating y, event at year 0 and censoring at year 5,
    so the authors' metric code (run after the outputs are saved) sees two classes and a valid ordering. Eval mode: labels do not change outputs."""
    import pandas as pd
    y = [i % 2 for i in range(len(keys))]
    pd.DataFrame(dict(accession=keys, image_paths=[json.dumps([f"/vol/rve/{k}/out"]) for k in keys], split="test",
                      y=y, time_at_event=[0 if v else 5 for v in y])).to_csv(path, index=False)


def _score_seed(seed, csv_path, tag, backbone_rev, timeout_s=900):
    """the authors' command (scripts/validate.sh), one seed; outputs copied to /vol/score/<tag>/<seed>/."""
    import os
    import shutil
    import math
    import pandas as pd
    run_root = f"/tmp/run_{tag}"; shutil.rmtree(f"{run_root}/{seed}", ignore_errors=True)
    dst = f"/vol/score/{tag}/{seed}"; shutil.rmtree(dst, ignore_errors=True); os.makedirs(dst)   # no stale output can look like a success
    _c = pd.read_csv(csv_path if csv_path.startswith("/") else f"/opt/pf/{csv_path}"); n_expected = int((_c["split"] == "test").sum())
    shm = os.statvfs("/dev/shm"); shm_gib = shm.f_frsize * shm.f_blocks / 2 ** 30
    cmd = ["torchrun", "--nproc_per_node=1", "--master_port=29531", "scripts/train.py", "configs/csv_dataset.yaml",
           "--resume", f"/vol/hf/sybil15/{seed}/epoch=2.ckpt", "--evaluate", "--opts",
           "experiment.name", seed, "engine.max_epochs", "3", "dataset.shared_dataset_kwargs.csv_path", csv_path,
           "main.checkpoints_dir", run_root, "model.kwargs.backbone_kwargs.model_revision", backbone_rev]
    if shm_gib < 3:   # 4 loader workers x prefetch of ~0.15 GB samples need ~1.3 GB of /dev/shm; the outputs do not depend on the worker count
        cmd += ["dataloader.num_workers", "0"]
    r = _sh(cmd, cwd="/opt/pf", timeout=timeout_s)
    src = f"{run_root}/{seed}/checkpoints/3"
    found = {f: os.path.exists(f"{src}/{f}") for f in ("test.csv", "test.pth")}
    for f, ok in found.items():
        if ok: shutil.copy2(f"{src}/{f}", f"{dst}/{f}")
    try:
        _sv = _read_survival(f"{dst}/test.csv") if found["test.csv"] else {}
    except Exception as e:
        _sv = {}; r["err"] = (r["err"] + f" | parse error: {e!r}")[-4000:]
    n_rows = len(_sv) if all(len(v) == 6 and all(math.isfinite(x) for x in v) for v in _sv.values()) else -1
    ok = bool(found["test.csv"] and n_rows == n_expected)       # rc is recorded: the authors' metric code runs after the outputs are saved
    rec = dict(seed=seed, ok=ok, rc=r["rc"], sec=r["sec"], found=found, n_rows=n_rows, n_expected=n_expected, shm_gib=round(shm_gib, 2),
               err_tail=r["err"][-3000:], out_tail=r["out"][-1500:], cmd=cmd)
    _wjson(rec, f"{dst}/run.json"); vol.commit()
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
    return dict(torch=str(torch.__version__), cuda=str(torch.version.cuda), cxx11abi=bool(torch._C._GLIBCXX_USE_CXX11_ABI), flash_attn=str(flash_attn.__version__),
                gpu=torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
                ffmpeg=subprocess.run(["ffmpeg", "-version"], capture_output=True, text=True).stdout.splitlines()[0],
                libx265_10bit=("yuv420p10le" in enc), pf_commit=PF_COMMIT, rave_commit=RAVE_COMMIT)


def _hf_fetch():
    """weights to /vol/hf/sybil15 (local dir), backbone repo into the HF cache; revisions and SHA-256 recorded."""
    import hashlib
    import os
    from huggingface_hub import HfApi, snapshot_download
    api = HfApi(); info = {}
    for repo in (HF_REPO, HF_BACKBONE):
        info[repo] = api.model_info(repo, revision=HF_PINNED[repo]).sha
        if info[repo] != HF_PINNED[repo]: raise RuntimeError(f"{repo}: revision {info[repo]} differs from the pinned {HF_PINNED[repo]}")
    snapshot_download(HF_REPO, revision=info[HF_REPO], local_dir="/vol/hf/sybil15")
    snapshot_download(HF_BACKBONE, revision=info[HF_BACKBONE])
    sha, md5 = {}, {}
    for s in SEEDS:
        h, m = hashlib.sha256(), hashlib.md5()
        with open(f"/vol/hf/sybil15/{s}/epoch=2.ckpt", "rb") as f:
            for b in iter(lambda: f.read(1 << 24), b""): h.update(b); m.update(b)
        sha[s], md5[s] = h.hexdigest(), m.hexdigest()
    ex = {}
    for p in ("/vol/hf/sybil15/rve-example/volume.mp4", "/opt/pf/examples/rve_example/volume.mp4"):
        if os.path.exists(p):
            with open(p, "rb") as f: ex[p] = hashlib.sha256(f.read()).hexdigest()
        else: ex[p] = None
    vol.commit()
    return dict(revisions=info, ckpt_sha256=sha, ckpt_md5=md5, seed0_md5_matches_issue3=(md5["seed0"] == REF_SEED0_MD5), example_sha256=ex)


# ----------------------------------------------------------------------------------------------------------------- functions
def _test_cmd(s, dst, csv, run_root, backbone_rev, port, tokens, mods):
    """the test-scoring command: hooked wrapper (logits = the authors' command), offline, private module cache (review B)."""
    import os
    shm = os.statvfs("/dev/shm"); low_shm = shm.f_frsize * shm.f_blocks / 2 ** 30 < 3
    return ["env", f"HOOK_OUT={dst}", "HOOK_NMAP=0", f"HOOK_TOKENS={tokens}", "HF_HUB_OFFLINE=1", f"HF_MODULES_CACHE={mods}",
            "torchrun", "--nproc_per_node=1", f"--master_port={port}", "/root/s15_hooked_eval.py", "configs/csv_dataset.yaml",
            "--resume", f"/vol/hf/sybil15/{s}/epoch=2.ckpt", "--evaluate", "--opts",
            "experiment.name", s, "engine.max_epochs", "3", "dataset.shared_dataset_kwargs.csv_path", csv,
            "main.checkpoints_dir", run_root, "model.kwargs.backbone_kwargs.model_revision", backbone_rev] + (["dataloader.num_workers", "0"] if low_shm else [])


SMOKE_TIMEOUT_MIN = 50


@app.function(gpu="L4", cpu=4, memory=32 * 1024, timeout=SMOKE_TIMEOUT_MIN * 60, retries=0, volumes={"/vol": vol}, secrets=[hf_secret])
def smoke(list_name: str = "pilot"):
    """P1 (the authors' own check) + the whole chain on the first 2 'full' rows of `list_name` (with the independent HU check); for a
    test list also the exact test path once (hooked wrapper offline, private module cache, tokens) compared with the authors' logits."""
    import os
    import shutil
    import numpy as np
    t_start = time.time(); os.makedirs("/vol/run_info", exist_ok=True)
    out = dict(versions=_versions(), t0=time.strftime("%Y-%m-%dT%H:%M:%S"))
    out["hf"] = _hf_fetch(); rev = out["hf"]["revisions"][HF_BACKBONE]
    # P1: seed0 on the authors' example, their own CSV (examples/nlst.csv -> examples/rve_example)
    p1 = _score_seed("seed0", "examples/nlst.csv", "p1_example", rev)
    surv = _read_survival("/vol/score/p1_example/seed0/test.csv") if p1["ok"] else {}
    v = surv.get("example") if "example" in surv else (next(iter(surv.values())) if len(surv) == 1 else None)   # examples/nlst.csv: "example"
    out["P1"] = dict(run=p1, survival=v, accessions=list(surv), reference=REF_EXAMPLE, tolerance=REF_TOL, readme_value_old_checkpoint=REF_README_OLD,
                     pass_=bool(v is not None and len(v) == 6 and all(abs(x - REF_EXAMPLE) <= REF_TOL for x in v)))
    if not out["P1"]["pass_"]:
        out["STOPPED"] = "P1 failed"; out["container_min"] = round((time.time() - t_start) / 60, 4)
        _wjson(out, "/vol/run_info/smoke.json"); vol.commit(); return out
    # chain: first 2 'full' rows of the list of this account
    R = _rows(list_name); first = R[R.variant == "full"].series_uid.drop_duplicates().iloc[:2].tolist()
    chain = []
    for uid in first: chain += _prep_one(R[(R.series_uid == uid) & (R.variant == "full")], keep_dicom_for_check=True)
    keys = [c["key"] for c in chain if "error" not in c]
    import math
    if not keys:
        out["chain"] = dict(prep=chain, score=None, note="no series prepared; scoring skipped"); out["STOPPED"] = "chain prep failed"
    else:
        _score_csv(keys, "/tmp/smoke.csv"); s0 = _score_seed("seed0", "/tmp/smoke.csv", "smoke_chain", rev)
        surv = _read_survival("/vol/score/smoke_chain/seed0/test.csv") if s0["ok"] else {}
        out["chain"] = dict(prep=chain, score=s0, survival=surv, finite=bool(surv) and all(math.isfinite(x) for s in surv.values() for x in s))
        if list_name != "pilot":                           # the exact test path once, before any paid test chunk
            tp = dict(ok=False)
            if s0["ok"] and set(surv) == set(keys):
                with open("/root/s15_hooked_eval.py", "w") as f: f.write(HOOK_WRAPPER)
                dst, tok, rr = f"/vol/hooked/smoke_{list_name}/seed0", "/tmp/tokens_smoke", "/tmp/trun_smoke"
                for d in (dst, tok, rr): shutil.rmtree(d, ignore_errors=True)
                os.makedirs(dst); os.makedirs(tok)
                r = _sh(_test_cmd("seed0", dst, "/tmp/smoke.csv", rr, rev, 29590, tok, "/tmp/hf_modules_smoke"), cwd="/opt/pf", timeout=SEED_TIMEOUT_S)
                tp.update(rc=r["rc"], sec=r["sec"], err_tail=r["err"][-1500:])
                src = f"{rr}/seed0/checkpoints/3/test.csv"
                if os.path.exists(src):
                    sh = _read_survival(src); tp["keys_match"] = bool(set(sh) == set(keys))
                    if tp["keys_match"]:
                        tp["max_abs_diff_vs_authors"] = float(np.abs(np.array([surv[k] for k in keys], float) - np.array([sh[k] for k in keys], float)).max())
                tk = {}
                for k in keys:
                    p = f"{tok}/{k}.npz"
                    if os.path.exists(p):
                        with np.load(p) as z: tk[k] = {n: list(z[n].shape) for n in z.files} | dict(finite=bool(all(np.isfinite(z[n]).all() for n in ("fine", "mid", "coarse"))))
                tp["tokens"] = tk
                if os.path.exists(f"{dst}/hooked.npz"):
                    with np.load(f"{dst}/hooked.npz") as z:
                        tp["hidden"] = dict(acc_match=bool(sorted(z["acc"].tolist()) == sorted(keys)), shape=list(z["hidden"].shape),
                                            finite=bool(np.isfinite(z["hidden"]).all() and np.isfinite(z["bb_pooled"]).all()))
                want = dict(fine=[512, 384], fine_pos=[512, 3], mid=[1024, 384], coarse=[16, 384])
                tp["tokens_ok"] = bool(len(tk) == len(keys) and all(all(t.get(n) == v for n, v in want.items()) and t["finite"] for t in tk.values()))
                hd = tp.get("hidden", {})
                tp["ok"] = bool(tp.get("keys_match") and tp.get("max_abs_diff_vs_authors", 1.0) <= 1e-4 and tp["tokens_ok"]
                                and hd.get("acc_match") and hd.get("finite") and hd.get("shape") == [len(keys), 1152])
            out["test_path"] = tp
            if not tp["ok"]: out["STOPPED"] = "test path check failed"
    out["container_min"] = round((time.time() - t_start) / 60, 4)
    _wjson(out, "/vol/run_info/smoke.json"); vol.commit()
    return out


@app.function(cpu=4, memory=16 * 1024, timeout=45 * 60, retries=0, volumes={"/vol": vol})
def prep(shard: int, nshard: int, limit_min: float, list_name: str = "pilot", threads: int = 1):
    """download + RAVE for the rows of this shard of `list_name` (by series_uid); skips variants already done; soft stop at limit_min
    (no new series is started after it). threads > 1: that many series at once (download overlaps RAVE); commits are serialised."""
    from concurrent.futures import ThreadPoolExecutor
    t0 = time.time(); vol.reload(); R = _rows(list_name); uids = sorted(R.series_uid.unique())
    mine = [u for i, u in enumerate(uids) if i % nshard == shard]; res, stopped = [], []

    def one(u):
        if (time.time() - t0) / 60 > limit_min: stopped.append(u); return []
        return _prep_one(R[R.series_uid == u])
    if threads <= 1:
        for u in mine: res += one(u)
    else:
        with ThreadPoolExecutor(threads) as ex:
            for r in ex.map(one, mine): res += r
    return dict(shard=shard, list=list_name, n_uids=len(mine), n_not_started=len(stopped), results=res,
                container_min=round((time.time() - t0) / 60, 4))


@app.function(gpu="L4", cpu=8, memory=32 * 1024, timeout=TEST_TIMEOUT_MIN * 60, retries=0, volumes={"/vol": vol}, secrets=[hf_secret])
def score_test(backbone_rev: str, list_name: str, chunk: int, nchunk: int):
    """TEST_PLAN.md: hooked scoring (logits identical to the authors' command, pilot run 062) of chunk `chunk` of the prepared rows of
    `list_name`; seeds 0-2; 'hidden' for every seed; tokens (seed 0) to /vol/tokens/<key>.npz; test.csv per seed and chunk."""
    import os
    import shutil
    import numpy as np
    t0 = time.time(); vol.reload()
    with open("/root/s15_hooked_eval.py", "w") as f: f.write(HOOK_WRAPPER)
    R = _rows(list_name); want = sorted(set(R.series_uid + "__" + R.variant))
    chunk_all = want[chunk::nchunk]                       # review B: the chunk is fixed by the list, not by what is prepared
    keys = [k for k in chunk_all if os.path.exists(f"/vol/rve/{k}/prep.json")]
    out = dict(list=list_name, chunk=chunk, nchunk=nchunk, n_keys=len(keys), n_missing_prep=len(chunk_all) - len(keys), seeds={})
    if not keys: out["container_min"] = round((time.time() - t0) / 60, 4); return out
    csv = f"/tmp/{list_name}_c{chunk}.csv"; _score_csv(keys, csv); os.makedirs("/vol/tokens", exist_ok=True); os.makedirs("/tmp/tokens", exist_ok=True)
    precs = []
    for k in keys:
        with open(f"/vol/rve/{k}/prep.json") as f: precs.append(json.load(f))
    os.makedirs(f"/vol/hooked/{list_name}", exist_ok=True); _wjson(precs, f"/vol/hooked/{list_name}/prep_c{chunk}.json"); vol.commit()
    for i_s, s in enumerate(SEEDS):
        left = TEST_TIMEOUT_MIN * 60 - (time.time() - t0) - 240
        if left < 300: out["seeds"][s] = dict(skipped="not enough time left"); break
        dst = f"/vol/hooked/{list_name}/{s}/c{chunk}"
        if os.path.exists(f"{dst}/done.json"):
            with open(f"{dst}/done.json") as f: dj = json.load(f)
            if dj.get("keys") == keys: out["seeds"][s] = dict(skipped="done for exactly these keys"); continue
        shutil.rmtree(dst, ignore_errors=True); os.makedirs(dst); run_root = f"/tmp/trun_{chunk}"; shutil.rmtree(f"{run_root}/{s}", ignore_errors=True)
        cmd = _test_cmd(s, dst, csv, run_root, backbone_rev, 29600 + chunk * 10 + i_s, "/tmp/tokens" if s == "seed0" else "", f"/tmp/hf_modules_{chunk}")
        r = _sh(cmd, cwd="/opt/pf", timeout=int(min(TEST_SEED_TIMEOUT_S, left)))
        src = f"{run_root}/{s}/checkpoints/3/test.csv"; rec = dict(rc=r["rc"], sec=r["sec"], err_tail=r["err"][-1500:])
        if os.path.exists(src): shutil.copy2(src, f"{dst}/test.csv")
        try:
            sv = _read_survival(f"{dst}/test.csv")
            arr = np.array([sv[k] for k in keys if k in sv], dtype=float)
            rec.update(n_rows=len(sv), all_keys=bool(set(sv) == set(keys)), finite=bool(arr.size and np.isfinite(arr).all()), shape_ok=bool(arr.shape == (len(keys), 6)))
        except Exception as e:
            rec["parse_error"] = repr(e)[-500:]
        if os.path.exists(f"{dst}/hooked.npz"):
            with np.load(f"{dst}/hooked.npz") as z:
                rec["hidden_rows"] = int(len(z["acc"])); rec["acc_match"] = bool(sorted(z["acc"].tolist()) == sorted(keys))
                rec["hidden_finite"] = bool(np.isfinite(z["hidden"]).all() and np.isfinite(z["bb_pooled"]).all())
        if s == "seed0": rec["tokens_present"] = bool(all(os.path.exists(f"/tmp/tokens/{k}.npz") for k in keys))
        rec["ok"] = bool(rec.get("all_keys") and rec.get("finite") and rec.get("shape_ok") and rec.get("hidden_rows") == len(keys) and rec.get("acc_match")
                         and rec.get("hidden_finite") and (s != "seed0" or rec.get("tokens_present")))
        if s == "seed0" and rec["ok"]:                     # tokens were written to /tmp; copy the finished files to the volume
            for fn in os.listdir("/tmp/tokens"): shutil.copy2(f"/tmp/tokens/{fn}", f"/vol/tokens/{fn}")
            rec["tokens_copied"] = len(os.listdir("/tmp/tokens"))
        if rec["ok"]: _wjson(dict(n=len(keys), sec=r["sec"], keys=keys), f"{dst}/done.json")
        vol.commit(); out["seeds"][s] = rec
        if not rec["ok"]: break
    out["n_token_files_chunk"] = int(sum(os.path.exists(f"/vol/tokens/{k}.npz") for k in keys)); out["container_min"] = round((time.time() - t0) / 60, 4)
    return out

@app.function(gpu="L4", cpu=8, memory=32 * 1024, timeout=SCORE_TIMEOUT_MIN * 60, retries=0, volumes={"/vol": vol}, secrets=[hf_secret])
def score(backbone_rev: str, tag: str = "pilot"):
    """the authors' evaluate command for seeds 0-2 on every prepared row (prep.json present)."""
    import os
    t0 = time.time(); vol.reload()
    keys = sorted(k for k in os.listdir("/vol/rve") if os.path.exists(f"/vol/rve/{k}/prep.json")) if os.path.isdir("/vol/rve") else []
    if not keys: return dict(n_keys=0, runs=[], note="nothing prepared; model not loaded", container_min=round((time.time() - t0) / 60, 4))
    _score_csv(keys, f"/tmp/{tag}.csv"); runs = []
    for s in SEEDS:
        done = f"/vol/score/{tag}/{s}/run.json"
        if os.path.exists(done):
            with open(done) as f: prev = json.load(f)
            if prev.get("ok") and set(_read_survival(f"/vol/score/{tag}/{s}/test.csv")) == set(keys):
                runs.append(dict(seed=s, skipped="complete for these keys")); continue
        r = _score_seed(s, f"/tmp/{tag}.csv", tag, backbone_rev, timeout_s=SEED_TIMEOUT_S); runs.append(r)
        if not r["ok"]: break                                 # a failing seed would fail the same way for the next seeds: stop
    return dict(n_keys=len(keys), runs=[{k: v for k, v in r.items() if k != "cmd"} for r in runs], versions=_versions(),
                container_min=round((time.time() - t0) / 60, 4))


HOOK_WRAPPER = r'''
"""Runs the authors' scripts/train.py UNCHANGED (their parse_args + train(args)), with passive capture added after their build_model
and a recorder around their Classifier.step. Nothing in the forward pass is modified. Per test scan it stores: the 1152-d 'hidden'
vector of their pooling layer (input of the survival head), the backbone 'pooled' vector, the shapes of every captured output (once),
and the full backbone 'activ' map for the first HOOK_NMAP scans only (fp16), to measure its size.
Review round (AI Studio, 1 Dec): MultiStage.forward calls backbone_model.forward() directly, so a forward hook would never fire: the
backbone's forward is wrapped instead; Atlas stages give shapes only (no GPU tensors kept); results are saved in `finally`."""
import json, os, sys
import numpy as np
import torch
sys.path.insert(0, "/opt/pf"); sys.path.insert(0, "/opt/pf/scripts")
import train as T                                   # the authors' script; importing it does not run main()
from pillar.engines.classifier import Classifier
OUT = os.environ["HOOK_OUT"]; NMAP = int(os.environ.get("HOOK_NMAP", "2")); TOK = os.environ.get("HOOK_TOKENS", ""); os.makedirs(OUT, exist_ok=True)
# A2 fidelity test (3 Dec; dev pilot only): HOOK_FLIP = a JSON list of image paths whose depth axis is reversed when loaded (the authors'
# orientation rule: the model expects superior -> inferior). Without HOOK_FLIP nothing changes.
FLIP = set()
if os.environ.get("HOOK_FLIP"):
    with open(os.environ["HOOK_FLIP"]) as _f: FLIP = {os.path.normpath(p) for p in json.load(_f)}
if FLIP:
    import rve as _rve
    _ls = _rve.load_sample
    FLIP_SEEN = set()
    def _load_flip(path, *a, **kw):
        v = _ls(path, *a, **kw)
        if os.path.normpath(str(path)) in FLIP:
            v = torch.flip(v, dims=[0]) if torch.is_tensor(v) else np.ascontiguousarray(np.asarray(v)[::-1]); FLIP_SEEN.add(os.path.normpath(str(path)))
        return v
    _rve.load_sample = _load_flip
    import atexit
    atexit.register(lambda: json.dump(dict(n_flip_listed=len(FLIP), n_flip_seen=len(FLIP_SEEN)), open(os.path.join(OUT, "flip_seen.json"), "w")))
# Fine-map pilot (FINE_PILOT_PLAN.md, 3 Dec; dev only). HOOK_PERTURB = JSON {image path: [d0, d1, h0, h1, w0, w1, delta_hu]} adds delta_hu to
# that box of the loaded volume (smoke check C2); HOOK_FULL = folder for the full native maps of every test scan (batch size 1, workers 0).
# Without these variables nothing changes.
PERT = {}
if os.environ.get("HOOK_PERTURB"):
    with open(os.environ["HOOK_PERTURB"]) as _f: PERT = {os.path.normpath(k): v for k, v in json.load(_f).items()}
FULL = os.environ.get("HOOK_FULL", ""); LAST = {}; MODEL = {}; IDS = {}; FULLREC = []
# B1 (TEST_PLAN.md amendment A2): HOOK_CLIP = "lo,hi" clips every loaded volume to [lo, hi] HU (RAVE's video-export range); the patch is
# made before the data loader starts, so forked loader workers inherit it (checked: clip_check.json, and the smoke compares workers).
# HOOK_B1 = folder for the seed-0 token selection (finder top 256, 512 random, all middle/coarse); HOOK_FINDER = finder weights (.npz).
CLIP = tuple(int(x) for x in os.environ["HOOK_CLIP"].split(",")) if os.environ.get("HOOK_CLIP") else None; CLIPMIN, CLIPMAX = [], []
B1 = os.environ.get("HOOK_B1", ""); FINDER = {}
B1POS = os.environ.get("HOOK_B1POS", "")              # B1 addendum 3: seeds 1-2 take seed 0's positions from this folder (no finder)
NOD = os.environ.get("HOOK_NOD", "")                  # LIDC test (LIDC_PLAN.md): folder of RAVE-frame nodule voxels per scan
if B1 and not B1POS:
    _fz = np.load(os.environ["HOOK_FINDER"]); FINDER.update(w=torch.tensor(_fz["w"], dtype=torch.float64).reshape(-1), b=float(np.asarray(_fz["b"]).item()))
if PERT or FULL or CLIP:
    import rve as _rve2
    _ls2 = _rve2.load_sample
    PERT_SEEN = set()
    def _load_full(path, *a, **kw):
        v = _ls2(path, *a, **kw); p = os.path.normpath(str(path)); LAST.update(path=p, depth=int(v.shape[0]))
        if CLIP:
            if torch.is_tensor(v): v = v.clamp(CLIP[0], CLIP[1])
            else: a_ = np.asarray(v); v = np.clip(a_, CLIP[0], CLIP[1]).astype(a_.dtype, copy=False)
        if p in PERT:
            d0, d1, h0, h1, w0, w1, dv = PERT[p]
            v = v.clone() if torch.is_tensor(v) else np.array(v, copy=True)
            v[d0:d1, h0:h1, w0:w1] += dv; PERT_SEEN.add(p)
        return v
    _rve2.load_sample = _load_full
    if PERT:                                            # only perturbation runs (workers 0) write the counter; forked workers never race on it
        import atexit
        atexit.register(lambda: json.dump(dict(n_pert_listed=len(PERT), n_pert_seen=len(PERT_SEEN)), open(os.path.join(OUT, "pert_seen.json"), "w")))
def _h16(x):
    x = x.detach().float().cpu(); assert torch.isfinite(x).all(), "non-finite values"; y = x.to(torch.float16)
    return (y if torch.isfinite(y).all() else x).numpy()
def _id_maps(vis, modality, native):
    """traces every token and every activ position to its true (native) position with the authors' own functions: an ID volume (native
    linear index) goes through visual._build_multiscale_tokens (window order; coarser scales are max-pooled, so a block's ID = its last
    voxel), then through the final steps of MultimodalAtlas.forward in pillar/models/backbones/mmatlas.py (commit 47506d5, copied below:
    feats_for_head, the layout rearrange and the nearest resize). Check C1 compares the result with the real activ of every scan."""
    import math
    import torch.nn.functional as F
    from einops import rearrange
    mc = vis.model_config["modalities"][modality]
    ids = torch.arange(native[0] * native[1] * native[2], dtype=torch.float64).reshape(1, 1, *native)
    stages, _ = vis._build_multiscale_tokens(ids, merge_ratio=mc["merge_ratio"], local2global=mc["local2global"])
    layout = vis.prepare_multiscale_layout(img_size=mc["image_size"], merge_ratio=mc["merge_ratio"], local2global=mc["local2global"], patch_size=mc["patch_size"])
    res = [mc["image_size"][i] // mc["patch_size"][i] for i in range(3)]
    tok, act, blk, k = [], [], [], [1, 1, 1]
    for i, st in enumerate(stages):
        tok.append(st[..., 0].reshape(-1).round().long())
        gs = layout[i]["grid_size"]
        if math.prod(gs) > 1 and len(st.shape) == 3: sc = rearrange(st, "(b nw) k c -> b (nw k) c", b=1)
        elif len(st.shape) == 3 and st.shape[0] == 1: sc = st
        else: raise RuntimeError(f"scale {i}: unexpected token shape {tuple(st.shape)}")
        m0, m1, m2 = layout[i]["window_dims"]; g0, g1, g2 = gs
        sc = rearrange(sc, "b (g2 g0 g1 m2 m0 m1) c -> b c (g2 m2) (g0 m0) (g1 m1)", g2=g2, g1=g1, g0=g0, m2=m2, m1=m1, m0=m0)
        sc = F.interpolate(sc, size=res, mode="nearest")
        act.append(sc[0, 0].round().long()); blk.append(list(k)); k = [a * b for a, b in zip(k, mc["local2global"])]
    return dict(tok=tok, act=act, blk=blk, native=list(native), res=res, layout=layout, n_scales=len(stages))
def _native(bb, i, key):
    """the three scales in their true positions from the backbone's stage outputs, with check C1 (fine-map pilot code, moved here
    unchanged for B1); returns (record, {"fine"|"mid"|"coarse": float32 tensor (C, *grid)}, activ)."""
    assert bb["activ"].shape[0] == 1, "needs batch size 1"
    if not IDS: IDS.update(_id_maps(MODEL["visual"], "chest_ct", CUR["pe_shape"]))
    assert list(CUR["pe_shape"]) == IDS["native"], f"patch grid {CUR['pe_shape']} differs from {IDS['native']}"
    activ = bb["activ"][i].detach(); n = IDS["native"]; rec = dict(key=key); nats = {}
    C = activ.shape[0] // IDS["n_scales"]
    for s in range(IDS["n_scales"]):
        t = CUR[f"atlas{s}"]; x = t.reshape(-1, t.shape[-1])                    # tokens in window order
        tid = IDS["tok"][s].to(x.device)
        assert x.shape[0] == tid.numel() and x.shape[1] == C, f"scale {s}: tokens {tuple(x.shape)} vs {tid.numel()} ids"
        order = torch.argsort(tid); sid = tid[order]; aid = IDS["act"][s].to(x.device).reshape(-1)
        pos = torch.searchsorted(sid, aid).clamp(max=sid.numel() - 1)
        assert bool((sid[pos] == aid).all()), f"scale {s}: an activ position is not traced to a token"
        g = x[order[pos]].T.reshape(C, *activ.shape[1:]).float()
        rec[f"c1_maxdiff_s{s}"] = float((activ[s * C:(s + 1) * C].float() - g).abs().max())
        f = IDS["blk"][s]; sh = [n[0] // f[0], n[1] // f[1], n[2] // f[2]]
        b0 = (tid // (n[1] * n[2])) // f[0]; b1 = ((tid // n[2]) % n[1]) // f[1]; b2 = (tid % n[2]) // f[2]
        lin = (b0 * sh[1] + b1) * sh[2] + b2
        rec[f"blocks_complete_s{s}"] = bool(torch.unique(lin).numel() == lin.numel() == sh[0] * sh[1] * sh[2])
        nat = torch.zeros(C, sh[0] * sh[1] * sh[2], dtype=torch.float32, device=x.device); nat[:, lin] = x.T.float()
        nats[("fine", "mid", "coarse")[s]] = nat.reshape(C, *sh)
    return rec, nats, activ
B1_TOP, B1_RAND, B1_CAP = 1024, 512, 16
def _nodtok(key, fine, pe, nats, n, k, d0, depth, xin, sc, body, maps, rec):
    """LIDC (LIDC_PLAN.md): the nodule voxels (RAVE frame, from the mask copy of the series; HOOK_NOD/<key>.npz) are shifted by the input's
    own depth offset d0 and pooled with the patch kernel k. Saved per scan (<key>.nod.npz next to the B1 file): every fine cell a nodule
    group touches plus the 3 x 3 x 3 block around each group's centroid cell, with final and early tokens, input maps and (seed 0) the
    finder score and rank among body cells; the middle tokens of those cells; per group the touched cells, coverage weights and centroid
    cell. Fingerprint: per-slice, per-row and per-column sums of the clipped CT (from preparation) must equal the model input."""
    with np.load(f"{NOD}/{key}.npz", allow_pickle=False) as z: Z = {f: z[f] for f in z.files}
    # the depth offset is found by matching the per-slice sums (all-zero RAVE edge slices make the non-zero-slice offset d0 wrong; chunk 0, 4 Dec)
    X = xin.reshape(xin.shape[-3:]).double().cpu(); shp = tuple(int(a) for a in Z["shape"]); D = shp[0]; sd = X.sum(dim=(1, 2)).numpy()
    offs = [o for o in range(0, X.shape[0] - D + 1) if np.allclose(sd[o:o + D], Z["fp_d"], rtol=1e-6, atol=1.0)]
    rec.update(nod_d0_nonzero=int(d0), nod_offsets=offs[:4], nod_depth_nonzero=int(depth))
    fp = len(offs) == 1 and shp[1:] == tuple(X.shape[1:]) and all(np.allclose(X[offs[0]:offs[0] + D].sum(dim=dims).numpy(), Z[f], rtol=1e-6, atol=1.0) for dims, f in (((0, 2), "fp_h"), ((0, 1), "fp_w")))
    rec["nod_ok"] = bool(fp); rec["nod_groups"] = 0
    if not fp: return
    d0 = offs[0]; rec["nod_d0"] = int(d0)
    f1 = IDS["blk"][1]; sh1 = [n[a] // f1[a] for a in range(3)]; out = dict(groups=Z["groups"]); allc = set()
    for j in range(int(Z["n_groups"])):
        if f"vox_{j}" not in Z: continue
        vx = Z[f"vox_{j}"].astype(np.int64); cell = np.stack([(vx[:, 0] + d0) // k[0], vx[:, 1] // k[1], vx[:, 2] // k[2]])
        u, c = np.unique(np.ravel_multi_index(cell, n), return_counts=True); cv = vx.mean(0)
        cc = np.array([int((cv[0] + d0) // k[0]), int(cv[1] // k[1]), int(cv[2] // k[2])], np.int64)
        nb = np.stack(np.meshgrid(*[np.clip(np.arange(cc[a] - 1, cc[a] + 2), 0, n[a] - 1) for a in range(3)], indexing="ij")).reshape(3, -1)
        out[f"cells_{j}"] = u; out[f"w_{j}"] = (c / c.sum()).astype(np.float32); out[f"cen_{j}"] = cc
        allc |= set(u.tolist()) | set(np.ravel_multi_index(nb, n).tolist()); rec["nod_groups"] += 1
    pos = np.array(sorted(allc), np.int64); t = torch.as_tensor(pos, device=fine.device)
    out.update(pos_nod=pos, fine_nod=_h16(fine[:, t].T), early_nod=_h16(pe[:, t].T), **{f"{m}_nod": _h16(v.reshape(-1)[t.to(v.device)]) for m, v in maps.items()})
    if len(pos):
        a0, a1, a2 = np.unravel_index(pos, n); ml = np.unique(np.ravel_multi_index((a0 // f1[0], a1 // f1[1], a2 // f1[2]), sh1)); md = nats["mid"]
        assert tuple(md.shape[1:]) == tuple(sh1), f"middle grid {tuple(md.shape[1:])} vs {sh1}"
        out.update(pos_mid=ml, mid_f=np.array(f1), mid_nod=_h16(md.reshape(md.shape[0], -1)[:, torch.as_tensor(ml, device=md.device)].T))
    if sc is not None:                                   # seed 0: rank = number of body cells with a higher finder score
        sb = np.sort(sc[body])[::-1]; s_ = sc[pos]
        out.update(score_nod=s_.astype(np.float32), rank_nod=np.searchsorted(-sb, -s_, side="left").astype(np.int64), n_body=np.array(int(body.sum())),
                   top20=np.argsort(-sc, kind="stable")[:20].astype(np.int64))
    np.savez(f"{B1}/{key}.nod.tmp.npz", **out); os.replace(f"{B1}/{key}.nod.tmp.npz", f"{B1}/{key}.nod.npz")
def _place(t, s, i=0, B=1):
    """tokens of scale s in window order ((b nw) or b leading, last dim C) -> native grid (C, *grid) float32 for batch item i
    (same tracing as _native)."""
    n = IDS["native"]; x = t.reshape(B, -1, t.shape[-1])[i]; tid = IDS["tok"][s].to(x.device); C = x.shape[1]
    assert x.shape[0] == tid.numel(), f"scale {s}: {x.shape[0]} tokens vs {tid.numel()} ids"
    f = IDS["blk"][s]; sh = [n[0] // f[0], n[1] // f[1], n[2] // f[2]]
    lin = ((tid // (n[1] * n[2])) // f[0] * sh[1] + ((tid // n[2]) % n[1]) // f[1]) * sh[2] + (tid % n[2]) // f[2]
    nat = torch.zeros(C, sh[0] * sh[1] * sh[2], dtype=torch.float32, device=x.device); nat[:, lin] = x.T.float()
    return nat.reshape(C, *sh)
def _b1tok(bb, pool, xin, i, key):
    """B1, seed 0, per scan (amendment A2 + addendum 2): the finder's top 1,024 native fine positions among real-slice body positions
    (at most 16 per 4 x 4 x 4 middle block) and 512 UID-seeded random real-slice body positions, each with its final fine token AND its
    early-layer token (patch embedding, before any attention); all middle and coarse tokens after the last stage, after the first stage and
    at the input (max-pooled patch embedding); attention maps, channel maxima; maps of finder score, mean HU, HU SD, lung-like and soft-
    tissue fraction. Real slices = depth slices not exactly 0 (the dataset pads with 0 HU; clipped real slices are never all 0)."""
    import torch.nn.functional as F
    rec, nats, activ = _native(bb, i, key); n = IDS["native"]
    v = xin.to(activ.device, dtype=torch.float32).reshape(1, 1, *xin.shape[-3:]); k = tuple(v.shape[2 + j] // n[j] for j in range(3))
    assert all(v.shape[2 + j] == k[j] * n[j] for j in range(3)), "input is not a multiple of the native grid"
    real = (v[0, 0] != 0).flatten(1).any(1).cpu(); depth = int(real.sum()); d0 = int(torch.nonzero(real).flatten()[0]) if depth else 0
    rec["real_contiguous"] = bool(depth > 0 and real[d0:d0 + depth].all())   # recorded, never fatal; a blank slice only drops its slab below
    mu = F.avg_pool3d(v, k)[0, 0]; lung = F.avg_pool3d(((v > -950) & (v < -500)).float(), k)[0, 0]
    sd = (F.avg_pool3d(v * v, k)[0, 0] - mu * mu).clamp(min=0).sqrt(); soft = F.avg_pool3d((v > -300).float(), k)[0, 0]
    ggo = F.avg_pool3d(((v > -500) & (v <= -300)).float(), k)[0, 0]; calc = F.avg_pool3d((v > 200).float(), k)[0, 0]   # review: GGO band, calcium
    hmax = F.max_pool3d(v, k)[0, 0]; del v
    slab = torch.tensor([bool(real[a * k[0]:(a + 1) * k[0]].all()) for a in range(n[0])])
    body = (slab[:, None, None].expand(*n).reshape(-1) & (mu.reshape(-1).cpu() > -950)).numpy()
    fine = nats["fine"].reshape(nats["fine"].shape[0], -1)
    f1 = IDS["blk"][1]; assert all(n[j] % f1[j] == 0 for j in range(3)), "middle block does not tile the fine grid"
    if B1POS:                                            # seeds 1-2 (addendum 3): exactly seed 0's positions, no finder
        with np.load(f"{B1POS}/{key}.npz") as zp:
            keep = np.ravel_multi_index(zp["pos_top"].T.astype(np.int64), n); rnd = np.ravel_multi_index(zp["pos_rand"].T.astype(np.int64), n)
        sc = None; rec["positions_from"] = B1POS
    else:
        sc = ((fine.T.double() @ FINDER["w"].to(fine.device)) + FINDER["b"]).cpu().numpy()
        rec["scores_finite"] = bool(np.isfinite(sc[body]).all()); sc[~body] = -np.inf; sc[~np.isfinite(sc)] = -np.inf
        a0, a1, a2 = np.unravel_index(np.arange(sc.size), n); blk = (a0 // f1[0]) * ((n[1] // f1[1]) * (n[2] // f1[2])) + (a1 // f1[1]) * (n[2] // f1[2]) + a2 // f1[2]
        keep, cnt = [], {}
        for t in np.argsort(-sc, kind="stable"):
            if len(keep) == B1_TOP or not np.isfinite(sc[t]): break
            if cnt.get(blk[t], 0) < B1_CAP: keep.append(int(t)); cnt[blk[t]] = cnt.get(blk[t], 0) + 1
        keep = np.array(keep, np.int64); cand = np.flatnonzero(body)
        rng = np.random.default_rng(int(hashlib.md5(key.split("__", 1)[0].encode()).hexdigest()[:8], 16))
        rnd = np.sort(rng.choice(cand, min(B1_RAND, len(cand)), replace=False)) if len(cand) else np.array([], np.int64)
    assert tuple(CUR["pe_out"].shape[2:]) == tuple(n), f"early layer grid {tuple(CUR['pe_out'].shape)} vs native {n}"
    pe = CUR["pe_out"][i].reshape(CUR["pe_out"].shape[1], -1).float()           # early layer, native order (C, 32*32*64)
    def take(m, ix): return _h16(m[:, torch.as_tensor(ix, device=m.device)].T.float()) if len(ix) else np.zeros((0, m.shape[0]), np.float16)
    Bn = CUR["pe_out"].shape[0]; a0s, a1s = CUR["atlas0_all"], CUR["atlas1_all"]
    pe_grid = CUR["pe_out"][i:i + 1].float(); f2 = IDS["blk"][2]
    bodyt = torch.as_tensor(body, device=fine.device)
    fine_body_mean = fine[:, bodyt].mean(1) if bool(bodyt.any()) else torch.zeros(fine.shape[0], device=fine.device)
    arrs = dict(fine_top=take(fine, keep), early_top=take(pe, keep), pos_top=np.stack(np.unravel_index(keep, n), 1).astype(np.int16),
                fine_rand=take(fine, rnd), early_rand=take(pe, rnd), pos_rand=np.stack(np.unravel_index(rnd, n), 1).astype(np.int16),
                mid=_h16(nats["mid"]), coarse=_h16(nats["coarse"]),
                mid_stage0=_h16(_place(a0s[1], 1, i, Bn)), coarse_stage0=_h16(_place(a0s[2], 2, i, Bn)), coarse_stage1=_h16(_place(a1s[1], 2, i, Bn)),
                mid_input=_h16(F.max_pool3d(pe_grid, tuple(int(x) for x in f1))[0]), coarse_input=_h16(F.max_pool3d(pe_grid, tuple(int(x) for x in f2))[0]),
                fine_norm=_h16(fine.norm(dim=0).reshape(n)), early_norm=_h16(pe.norm(dim=0).reshape(n)), fine_body_mean=fine_body_mean.float().cpu().numpy(),
                att_img1=pool["image_attention_softmax_1"][i].detach().float().reshape(activ.shape[1:]).cpu().numpy(),
                att_vol1=pool["volume_attention_softmax_1"][i].detach().float().reshape(-1).cpu().numpy(),
                att_vol2=pool["volume_attention_softmax_2"][i].detach().float().reshape(-1).cpu().numpy(),
                max_arg=activ.reshape(activ.shape[0], -1).float().argmax(1).int().cpu().numpy(),
                depth_real=np.array(depth, np.int32), d0=np.array(d0, np.int32), kernel=np.array(k, np.int32))
    if sc is not None:                                   # seed 0 only: finder scores and the input maps (identical input for every seed)
        arrs.update(score_top=sc[keep].astype(np.float32), score_map=np.where(np.isfinite(sc), np.clip(sc, -65504, 65504), -np.inf).astype(np.float16).reshape(n),
                    hu_mean=_h16(mu), hu_sd=_h16(sd), hu_max=_h16(hmax), frac_lung=_h16(lung), frac_soft=_h16(soft), frac_ggo=_h16(ggo), frac_calc=_h16(calc),
                    real_slices=real.numpy(), slab_real=slab.numpy(), xin_shape=np.array(xin.shape[-3:], np.int16))
    rec.update(depth_real=depth, d0=d0, n_top=int(len(keep)), n_rand=int(len(rnd)), n_body=int(body.sum()),
               top_score=float(sc[keep[0]]) if (sc is not None and len(keep)) else None)
    if NOD: _nodtok(key, fine, pe, nats, n, k, d0, depth, xin, sc, body, dict(hu_mean=mu, hu_sd=sd, hu_max=hmax, frac_lung=lung, frac_soft=soft, frac_ggo=ggo, frac_calc=calc), rec)
    np.savez(f"{B1}/{key}.tmp.npz", **arrs); os.replace(f"{B1}/{key}.tmp.npz", f"{B1}/{key}.npz"); FULLREC.append(rec)
    for k_ in ("pe_out", "atlas0_all", "atlas1_all"): CUR.pop(k_, None)      # free the copies after each scan
def _full(bb, pool, xin, i, key):
    """per scan: the three scales in their true positions (from the backbone's stage outputs), check C1, the pool's attention, the
    position of every channel's global maximum, the hidden vector and per-token input statistics; one .npz per scan in HOOK_FULL."""
    import torch.nn.functional as F
    assert bb["activ"].shape[0] == 1, "HOOK_FULL needs batch size 1"
    assert LAST.get("path") and key in LAST["path"], f"last loaded volume {LAST.get('path')} is not {key}"   # batch 1, workers 0: load precedes step
    rec, nats, activ = _native(bb, i, key); n = IDS["native"]; rec.update(path=LAST.get("path"), depth_rve=LAST.get("depth"))
    arrs = {name: _h16(t) for name, t in nats.items()}
    v = xin.float().reshape(1, 1, *xin.shape[-3:]); k = tuple(v.shape[2 + j] // n[j] for j in range(3))
    assert all(v.shape[2 + j] == k[j] * n[j] for j in range(3)), "input is not a multiple of the native grid"
    mu = F.avg_pool3d(v, k); sd = (F.avg_pool3d(v * v, k) - mu * mu).clamp(min=0).sqrt()
    arrs.update(hu_mean=_h16(mu[0, 0]), hu_sd=_h16(sd[0, 0]), frac_lung=_h16(F.avg_pool3d(((v > -950) & (v < -500)).float(), k)[0, 0]),
                frac_soft=_h16(F.avg_pool3d((v > -300).float(), k)[0, 0]))
    arrs["att_img1"] = pool["image_attention_softmax_1"][i].detach().float().reshape(activ.shape[1:]).cpu().numpy()
    arrs["att_vol1"] = pool["volume_attention_softmax_1"][i].detach().float().reshape(-1).cpu().numpy()
    arrs["att_vol2"] = pool["volume_attention_softmax_2"][i].detach().float().reshape(-1).cpu().numpy()
    arrs["max_arg"] = activ.reshape(activ.shape[0], -1).float().argmax(1).int().cpu().numpy()
    arrs["hidden"] = pool["hidden"][i].detach().float().cpu().numpy()
    arrs["depth_rve"] = np.array(LAST.get("depth", -1), np.int32); arrs["kernel"] = np.array(k, np.int32)
    np.savez(f"{FULL}/{key}.tmp.npz", **arrs); os.replace(f"{FULL}/{key}.tmp.npz", f"{FULL}/{key}.npz"); FULLREC.append(rec); LAST.clear()
import hashlib
_CHECKED = []
# layout MEASURED on both saved pilot maps (1 Dec, exact equality): channels 0-383 = finest scale on a 32x32x32 grid stored twice along
# the last axis; 384-767 = middle scale on 16x8x8 (blocks 2x4x8); 768-1151 = coarsest on 4x2x2 (blocks 8x16x32). (name, first channel, block)
_LAYOUT = (("fine", 0, (1, 1, 2)), ("mid", 384, (2, 4, 8)), ("coarse", 768, (8, 16, 32)))
def _rep(x, k): return x.repeat_interleave(k[0], 1).repeat_interleave(k[1], 2).repeat_interleave(k[2], 3)
def _tokens(activ, key):
    """TEST_PLAN.md section 4 + A1: activ = (1152, 32, 32, 64) = 3 Atlas scales x 384, nearest-upsampled to one grid. Saved: 512 finest
    tokens at positions seeded by the series UID (no outcome) on the 32x32x32 finest grid, all 1,024 middle and all 16 coarsest tokens."""
    assert tuple(activ.shape) == (1152, 32, 32, 64), f"unexpected activ shape {tuple(activ.shape)}"   # as measured in run 062
    sc = {}
    for name, c0, k in _LAYOUT:
        full = activ[c0:c0 + 384]; sc[name] = full[:, ::k[0], ::k[1], ::k[2]]
        if not _CHECKED:                                   # once per process: the layout must hold exactly, else stop
            assert torch.equal(_rep(sc[name], k), full), f"{name}: not exact {k} copies: token layout assumption wrong"
    if not _CHECKED:
        f = sc["fine"]
        for kk in ((2, 1, 1), (1, 2, 1), (1, 1, 2)):
            assert not torch.equal(_rep(f[:, ::kk[0], ::kk[1], ::kk[2]], kk), f), "finest scale upsampled further: layout assumption wrong"
        _CHECKED.append(True)
    g = tuple(sc["fine"].shape[1:]); n = g[0] * g[1] * g[2]; uid = key.split("__", 1)[0]
    rng = np.random.default_rng(int(hashlib.md5(uid.encode()).hexdigest()[:8], 16))           # seeded by the series UID (plan)
    idx = np.sort(rng.choice(n, 512, replace=False))
    fine = sc["fine"].reshape(384, -1)[:, torch.as_tensor(idx, device=activ.device)].T
    mid = sc["mid"].reshape(384, -1).T; coarse = sc["coarse"].reshape(384, -1).T
    def h(x):                                              # fp16 unless a value would overflow (then fp32)
        x = x.detach().float().cpu(); assert torch.isfinite(x).all(), "non-finite token values"; y = x.to(torch.float16)
        return (y if torch.isfinite(y).all() else x).numpy()
    np.savez(f"{TOK}/{key}.npz", fine=h(fine), fine_pos=np.stack(np.unravel_index(idx, g), 1).astype(np.int16), mid=h(mid), coarse=h(coarse),
             grid_fine=np.array(g, np.int16), grid_mid=np.array(sc["mid"].shape[1:], np.int16), grid_coarse=np.array(sc["coarse"].shape[1:], np.int16))
CUR, SHAPES, REC = {}, {}, dict(acc=[], hidden=[], bb_pooled=[], shapes=None, n_maps=0)

def _desc(o):
    if torch.is_tensor(o): return dict(shape=list(o.shape), dtype=str(o.dtype))
    if isinstance(o, dict): return {k: _desc(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)): return [_desc(v) for v in o]
    return str(type(o).__name__)

_build_model = T.build_model
def build_model(args):
    m = _build_model(args)
    _bb_fwd = m.backbone_model.forward                  # called directly by MultiStage.forward: wrap it (a hook would not fire)
    def bb_fwd(*a, **kw):
        out = _bb_fwd(*a, **kw); CUR["backbone"] = out; return out
    m.backbone_model.forward = bb_fwd
    def pool_hk(mod, inp, out): CUR["pool"] = out       # pool is called through __call__: a forward hook fires
    m.pool.register_forward_hook(pool_hk)
    for i, a in enumerate(m.backbone_model.visual.atlas_models):
        def st_hk(mod, inp, out, i=i):
            if f"atlas{i}" not in SHAPES: SHAPES[f"atlas{i}"] = _desc(out)   # shapes only, once; no tensor kept
        a.register_forward_hook(st_hk)
    if FULL or B1:                                      # fine-map pilot / B1: keep each scale's finished tokens and the patch grid shape
        vis = m.backbone_model.visual; MODEL["visual"] = vis
        for pe in vis.patch_embeds.values():
            def pe_hk(mod, inp, out):
                CUR["pe_shape"] = tuple(out.shape[2:])
                if B1: CUR["pe_out"] = out.detach().clone()   # B1: the early layer (patch embedding, before attention); a copy, so no later in-place op changes it
            pe.register_forward_hook(pe_hk)
        for i, a in enumerate(vis.atlas_models):
            def cap_hk(mod, inp, out, i=i):
                CUR[f"atlas{i}"] = out[0].detach()
                if B1 and i < 2: CUR[f"atlas{i}_all"] = [None] + [t.detach().clone() for t in out[1:]]   # B1: coarser scales after stages 0, 1 (copies)
            a.register_forward_hook(cap_hk)
    return m
T.build_model = build_model

_build_engine = T.build_engine
def build_engine(*a, **kw):
    e = _build_engine(*a, **kw)
    assert type(e).step is step, f"engine {type(e).__name__} does not use the patched Classifier.step"
    return e
T.build_engine = build_engine

_step = Classifier.step
def step(self, model, batch, batch_idx, epoch=None, split="train", device="cuda"):
    CUR.clear()
    xin = batch["x"].clone() if (FULL or B1) else None  # the dataset's HU volume (after its depth padding), before the engine's windowing
    if CLIP and split == "test": CLIPMIN.append(float(batch["x"].min())); CLIPMAX.append(float(batch["x"].max()))   # B1: clipping reached every scan
    try:
        r = _step(self, model, batch, batch_idx, epoch=epoch, split=split, device=device)
        if split == "test":
            pool, bb = CUR["pool"], CUR["backbone"]
            for i, a in enumerate(batch["accession"]):
                acc_i = str(a.item() if torch.is_tensor(a) else a)                 # compute all three first: the record stays atomic
                hid_i = pool["hidden"][i].detach().float().cpu().numpy(); bbp_i = bb["pooled"][i].detach().float().cpu().numpy()
                REC["acc"].append(acc_i); REC["hidden"].append(hid_i); REC["bb_pooled"].append(bbp_i)
                if TOK: _tokens(bb["activ"][i].detach(), acc_i)
                if FULL: _full(bb, pool, xin[i], i, acc_i)
                if B1: _b1tok(bb, pool, xin[i], i, acc_i)
                if REC["n_maps"] < NMAP:
                    np.save(f"{OUT}/activ_{REC['n_maps']}.npy", bb["activ"][i].detach().cpu().to(torch.float16).numpy()); REC["n_maps"] += 1
            if REC["shapes"] is None: REC["shapes"] = dict(backbone=_desc(bb), pool=_desc(pool))
        return r
    finally:
        CUR.clear()
Classifier.step = step

def _save():
    if REC["acc"]:
        np.savez(f"{OUT}/hooked.npz", acc=np.array(REC["acc"]), hidden=np.stack(REC["hidden"]), bb_pooled=np.stack(REC["bb_pooled"]))
    with open(f"{OUT}/shapes.json", "w") as f:
        json.dump(dict(shapes=REC["shapes"], atlas_stages=SHAPES, n=len(REC["acc"]), n_maps=REC["n_maps"]), f)
    if CLIP:
        with open(f"{OUT}/clip_check.json", "w") as f:
            json.dump(dict(clip=list(CLIP), n=len(CLIPMIN), min_input=min(CLIPMIN) if CLIPMIN else None, max_input=max(CLIPMAX) if CLIPMAX else None,
                           num_workers=os.environ.get("HOOK_WORKERS")), f)
    if FULL or B1:
        with open(f"{OUT}/full_rec.json", "w") as f: json.dump(FULLREC, f)
        if IDS:
            np.savez(f"{OUT}/ids.npz", native=np.array(IDS["native"]), res=np.array(IDS["res"]), blk=np.array(IDS["blk"]),
                     **{f"tok_s{s}": IDS["tok"][s].numpy() for s in range(IDS["n_scales"])}, **{f"act_s{s}": IDS["act"][s].numpy() for s in range(IDS["n_scales"])})
            with open(f"{OUT}/layout.json", "w") as f: json.dump(IDS["layout"], f)

if __name__ == "__main__":
    args = T.parse_args()
    try:
        T.train(args)
    finally:
        _save()
'''


@app.function(gpu="L4", cpu=8, memory=32 * 1024, timeout=50 * 60, retries=0, volumes={"/vol": vol}, secrets=[hf_secret])
def hooked(backbone_rev: str, tag: str = "pilot", n_maps: int = 2):
    """the authors' evaluate command through HOOK_WRAPPER on the same CSV as `score` (tag), seeds 0-2; fidelity = max |logit difference|
    against the official run's test.csv per seed; inner-layer shapes and sizes recorded; outputs in /vol/hooked/<tag>/<seed>/."""
    import os
    import shutil
    import numpy as np
    t0 = time.time(); vol.reload()
    with open("/root/s15_hooked_eval.py", "w") as f: f.write(HOOK_WRAPPER)
    keys = sorted(k for k in os.listdir("/vol/rve") if os.path.exists(f"/vol/rve/{k}/prep.json"))
    _score_csv(keys, f"/tmp/{tag}_h.csv"); out = dict(n_keys=len(keys), seeds={}, versions=_versions())
    for s in SEEDS:
        dst = f"/vol/hooked/{tag}/{s}"; shutil.rmtree(dst, ignore_errors=True); os.makedirs(dst)
        run_root = f"/tmp/hrun_{tag}"; shutil.rmtree(f"{run_root}/{s}", ignore_errors=True)
        env_cmd = ["env", f"HOOK_OUT={dst}", f"HOOK_NMAP={n_maps if s == 'seed0' else 0}",
                   "torchrun", "--nproc_per_node=1", "--master_port=29532", "/root/s15_hooked_eval.py", "configs/csv_dataset.yaml",
                   "--resume", f"/vol/hf/sybil15/{s}/epoch=2.ckpt", "--evaluate", "--opts",
                   "experiment.name", s, "engine.max_epochs", "3", "dataset.shared_dataset_kwargs.csv_path", f"/tmp/{tag}_h.csv",
                   "main.checkpoints_dir", run_root, "model.kwargs.backbone_kwargs.model_revision", backbone_rev]
        shm = os.statvfs("/dev/shm")
        if shm.f_frsize * shm.f_blocks / 2 ** 30 < 3: env_cmd += ["dataloader.num_workers", "0"]   # same guard as _score_seed
        r = _sh(env_cmd, cwd="/opt/pf", timeout=SEED_TIMEOUT_S)
        rec = dict(rc=r["rc"], sec=r["sec"], err_tail=r["err"][-2500:])
        src = f"{run_root}/{s}/checkpoints/3/test.csv"
        if os.path.exists(src): shutil.copy2(src, f"{dst}/test.csv")
        try:
            new, old = _read_survival(f"{dst}/test.csv"), _read_survival(f"/vol/score/{tag}/{s}/test.csv")
            common = sorted(set(new) & set(old))
            a_new = np.array([new[k] for k in common], dtype=float); a_old = np.array([old[k] for k in common], dtype=float)
            finite = bool(np.isfinite(a_new).all() and np.isfinite(a_old).all())
            d = np.abs(a_new - a_old).max(axis=1) if len(common) else np.array([])
            rec.update(n_new=len(new), n_official=len(old), n_common=len(common), finite=finite,
                       max_abs_diff=float(d.max()) if d.size and finite else None, n_diff_gt_0=int((d > 0).sum()) if d.size and finite else None,
                       same_rows=bool(len(new) == len(old) == len(common) == len(keys)))
        except Exception as e:
            rec["compare_error"] = repr(e)[-800:]
        if os.path.exists(f"{dst}/shapes.json"):
            with open(f"{dst}/shapes.json") as f: rec["shapes"] = json.load(f)
        if os.path.exists(f"{dst}/hooked.npz"):
            z = np.load(f"{dst}/hooked.npz"); rec["hooked_npz"] = {k: list(z[k].shape) for k in z.files}
            rec["acc_match_csv_rows"] = bool(len(z["acc"]) == len(keys) and set(z["acc"].tolist()) == set(keys))
            rec["hidden_finite"] = bool(np.isfinite(z["hidden"]).all())
        maps = sorted(p for p in os.listdir(dst) if p.startswith("activ_"))
        rec["maps"] = {}
        for mp in maps:
            try: rec["maps"][mp] = dict(bytes=os.path.getsize(f"{dst}/{mp}"), shape=list(np.load(f"{dst}/{mp}", mmap_mode="r").shape))
            except Exception as e: rec["maps"][mp] = dict(error=repr(e)[-300:])
        vol.commit(); out["seeds"][s] = rec
        if not (rec.get("acc_match_csv_rows") and os.path.exists(f"{dst}/test.csv")): break   # a broken seed would fail again
    out["container_min"] = round((time.time() - t0) / 60, 4)
    return out


@app.function(cpu=2, memory=8 * 1024, timeout=15 * 60, retries=0, volumes={"/vol": vol})
def diag():
    """HU round-trip check (smoke 058: decoded air about -843 HU, mean |decoded - independent rebuild| about 390 HU).
    (1) decode the AUTHORS' example volume (encoded in their environment) with their loader: is air near -1024 (full range kept)?
    (2) a synthetic NIfTI ramp (-1024..3071 HU in 1-HU steps along x) through their exact CLI (vision-engine process) in OUR image,
        decoded with their loader: the mapping decoded = f(true) in our ffmpeg; (3) the raw 10-bit codes of both videos via ffmpeg.
    Nothing here changes any pilot file; it only measures."""
    import os
    import subprocess
    import numpy as np
    import nibabel as nib
    import rve
    t0 = time.time(); vol.reload(); out = dict(versions=_versions())
    def q(a):
        a = np.asarray(a, np.float32).ravel(); return {f"p{p}": float(np.percentile(a, p)) for p in (0, 0.1, 1, 5, 50, 95, 99, 99.9, 100)}
    def raw10(video):
        """raw 10-bit Y-plane codes of the first frame, read as yuv420p10le (no pixel-format conversion), plus the stream tags."""
        pr = json.loads(subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
                                        "stream=width,height,pix_fmt,color_range,color_space", "-of", "json", video], capture_output=True, text=True).stdout)
        s = pr["streams"][0]; w, h = int(s["width"]), int(s["height"])
        p = subprocess.run(["ffmpeg", "-v", "error", "-i", video, "-frames:v", "1", "-f", "rawvideo", "-pix_fmt", "yuv420p10le", "-"], capture_output=True)
        y = np.frombuffer(p.stdout, dtype="<u2")[: w * h]
        return dict(stream=s, y_min=int(y.min()) if y.size else None, y_max=int(y.max()) if y.size else None,
                    y_p1=float(np.percentile(y, 1)) if y.size else None, y_p99=float(np.percentile(y, 99)) if y.size else None)
    ex = "/opt/pf/examples/rve_example"
    v_ex = rve.load_sample(ex, use_hardware_acceleration=False).numpy()
    out["authors_example"] = dict(shape=list(v_ex.shape), hu=q(v_ex), raw10=raw10(f"{ex}/volume.mp4"))
    # synthetic ramp through the authors' CLI in our image
    d = "/tmp/ramp"; os.makedirs(d, exist_ok=True)
    x = np.arange(-1024, 3072, dtype=np.float32)                          # 4096 values
    ramp = np.tile(x[:256 * 16].reshape(16, 256), (1, 1))                 # 16 rows x 256 cols covering -1024..3071
    vol3 = np.zeros((256, 256, 24), np.int16)                              # (X, Y, Z) for NIfTI
    for zi in range(24):
        vol3[:, :, zi] = np.repeat(ramp, 16, axis=0)[:256, :256].T.astype(np.int16)
    img = nib.Nifti1Image(vol3, affine=np.diag([1.25, 1.25, 1.25, 1.0])); nib.save(img, f"{d}/ramp.nii.gz")
    outp, meta, sec = _rave(f"{d}/ramp.nii.gz", "ramp", f"{d}/out")
    dec = rve.load_sample(outp, use_hardware_acceleration=False).numpy().astype(np.float32)
    true_v = np.transpose(vol3, (2, 1, 0)).astype(np.float32)             # NIfTI (X,Y,Z) -> SimpleITK array (Z,Y,X)
    if dec.shape == true_v.shape:
        err = dec - true_v
        lo, mid, hi = true_v <= -900, (true_v > -900) & (true_v < 1000), true_v >= 2500
        fit = np.polyfit(true_v.ravel()[::97], dec.ravel()[::97], 1)
        sd, st = np.sort(dec.ravel()), np.sort(true_v.ravel()); sfit = np.polyfit(st[::97], sd[::97], 1)   # alignment-free
        out["ramp_sorted"] = dict(slope=float(sfit[0]), intercept=float(sfit[1]), q_dec=q(dec), q_true=q(true_v))
        out["ramp"] = dict(shape=list(dec.shape), mean_err=float(err.mean()), mean_abs_err=float(np.abs(err).mean()),
                           err_air=float(err[lo].mean()), err_soft=float(err[mid].mean()), err_bone=float(err[hi].mean()),
                           dec_min=float(dec.min()), dec_max=float(dec.max()), linear_fit_slope=float(fit[0]), linear_fit_intercept=float(fit[1]),
                           raw10=raw10(f"{outp}/volume.mp4"))
    else:
        out["ramp"] = dict(shape_true=list(true_v.shape), shape_dec=list(dec.shape), dec_q=q(dec))
    # one pilot series already on the volume (smoke chain), decoded quantiles and raw codes
    ks = sorted(k for k in os.listdir("/vol/rve")) if os.path.isdir("/vol/rve") else []
    if ks:
        o = f"/vol/rve/{ks[0]}/out"; v1 = rve.load_sample(o, use_hardware_acceleration=False).numpy()
        out["pilot_series"] = dict(key=ks[0], hu=q(v1), raw10=raw10(f"{o}/volume.mp4"))
    out["container_min"] = round((time.time() - t0) / 60, 4)
    return out


@app.function(cpu=1, memory=2048, timeout=10 * 60, retries=0, volumes={"/vol": vol})
def count(list_name: str = "pilot"):
    import os
    t0 = time.time(); vol.reload(); R = _rows(list_name); want = sorted(set(R.series_uid + "__" + R.variant))
    done = [k for k in want if os.path.exists(f"/vol/rve/{k}/prep.json")]
    errs = [k for k in want if os.path.exists(f"/vol/errors/{k}.json")]
    return dict(list=list_name, n_want=len(want), n_done=len(done), n_errors=len(errs), errors=errs, container_min=round((time.time() - t0) / 60, 4))


# ----------------------------------------------------------------------------------------------------------------- A2 fidelity test
FID_TASK = "s15_fidelity"
FID_VARIANTS = ("V0_hevc", "V1_hevc_orient", "V2_lz4", "V3_lz4_orient", "V4_hevc_flip_all")


def _orient(files):
    """the authors' rule (Hugging Face YalaLab/Pillar0-AbdomenCT discussion 2, 12 Oct 2025; demo README): the model expects slices
    superior -> inferior; RAVE keeps the InstanceNumber order. Read the series in RAVE's order with SimpleITK: direction[2,2] > 0 means the
    slices run inferior -> superior, so the volume must be flipped. Also recorded: z of the first and last file in InstanceNumber order."""
    import numpy as np
    import pydicom
    import SimpleITK as sitk
    hdr = []
    for p in files:
        try: h = pydicom.dcmread(p, stop_before_pixels=True)
        except Exception: continue
        if hasattr(h, "InstanceNumber") and hasattr(h, "ImagePositionPatient"): hdr.append((int(h.InstanceNumber), float(h.ImagePositionPatient[2]), p))
    if len(hdr) < 2: raise RuntimeError("fewer than 2 slices with InstanceNumber and position")
    hdr.sort(key=lambda t: t[0])
    r = sitk.ImageSeriesReader(); r.SetFileNames([t[2] for t in hdr]); img = r.Execute()
    d22 = float(np.array(img.GetDirection()).reshape(3, 3)[2, 2])
    return dict(sitk_dir22=d22, flip=bool(d22 > 0), z_first_by_instance=hdr[0][1], z_last_by_instance=hdr[-1][1],
                z_rule_flip=bool(hdr[-1][1] > hdr[0][1]), n_slices=len(hdr), sitk_spacing_instance_order=[float(x) for x in img.GetSpacing()])


def _lz4_meta(path):
    """metadata.json inside RAVE's lossless file (an LZ4 frame around a tar; read as a stream)."""
    import tarfile
    import lz4.frame
    with lz4.frame.open(path, "rb") as f, tarfile.open(fileobj=f, mode="r|") as t:
        for m in t:
            if m.name.endswith("metadata.json"): return json.load(t.extractfile(m))
    raise RuntimeError("no metadata.json in the lossless file")


def _rave_lz4(series_dir, key, out_root):
    """the authors' CLI with their ct_chest.yaml, only the exporter changed to lossless LZ4 (their README: 'LZ4 ... for training')."""
    import csv
    import os
    import pandas as pd
    cfg = "/opt/rave/configs/ct_chest_lz4.yaml"
    if not os.path.exists(cfg):
        src = open("/opt/rave/configs/ct_chest.yaml").read()
        if 'exporter_config: "video_hevc"' not in src: raise RuntimeError("ct_chest.yaml: exporter line not found")
        open(cfg, "w").write(src.replace('exporter_config: "video_hevc"', 'exporter_config: "lz4_fast"'))
    if not os.path.exists("/opt/rave/configs/exporters/lz4_fast.yaml"): raise RuntimeError("RAVE has no configs/exporters/lz4_fast.yaml")
    os.makedirs(out_root, exist_ok=True); lst = os.path.join(out_root, "series.csv")
    with open(lst, "w", newline="") as f:
        w = csv.writer(f); w.writerow(["series_path", "accession", "series_number"]); w.writerow([series_dir, key, 1])
    r = _sh(["vision-engine", "process", "--config", cfg, "--input-series-csv", lst, "--output", out_root, "--workers", "1", "--stop-on-error"],
            cwd="/opt/rave", timeout=900)
    mp = os.path.join(out_root, "mapping.csv")
    try: m = pd.read_csv(mp)
    except Exception: m = pd.DataFrame()
    if r["rc"] != 0 or len(m) != 1 or "output_path" not in m.columns:
        raise RuntimeError(f"RAVE lz4 failed rc={r['rc']} rows={len(m)} out: {r['out'][-800:]} err: {r['err'][-800:]}")
    return str(m.iloc[0]["output_path"])


@app.function(cpu=4, memory=16 * 1024, timeout=45 * 60, retries=0, volumes={"/vol": vol})
def fid_prep(shard: int, nshard: int, limit_min: float):
    """dev pilot 'full' series of this shard: orientation flag (authors' rule) and a lossless LZ4 copy made with the authors' CLI."""
    import os
    import shutil
    t0 = time.time(); vol.reload(); R = _rows("pilot"); R = R[R.variant == "full"]
    uids = sorted(R.series_uid.unique())[shard::nshard]; out = dict(shard=shard, n=len(uids), done=[], errors={}, skipped=0)
    for d in ("/vol/fid/orient", "/vol/fid/errors", "/vol/rve_lz4"): os.makedirs(d, exist_ok=True)
    for uid in uids:
        key = f"{uid}__full"
        if os.path.exists(f"/vol/fid/orient/{key}.json"): out["skipped"] += 1; continue
        if (time.time() - t0) / 60 > limit_min: break
        base = f"/tmp/fid/{uid}"; shutil.rmtree(base, ignore_errors=True)
        try:
            files = _download(R[R.series_uid == uid].iloc[0].url, f"{base}/dicom")
            o = _orient(files); outp = _rave_lz4(f"{base}/dicom", key, f"{base}/lz4")
            dst = f"/vol/rve_lz4/{key}"; shutil.rmtree(dst, ignore_errors=True); os.makedirs(dst)
            target = os.path.join(dst, os.path.basename(outp.rstrip("/")))
            (shutil.copytree if os.path.isdir(outp) else shutil.copy2)(outp, target)
            o.update(key=key, lz4_path=target, hevc_path=f"/vol/rve/{key}/out")
            _wjson(o, f"/vol/fid/orient/{key}.json.tmp"); os.replace(f"/vol/fid/orient/{key}.json.tmp", f"/vol/fid/orient/{key}.json")
            vol.commit(); out["done"].append(dict(key=key, flip=o["flip"], z_rule_flip=o["z_rule_flip"]))
        except Exception as e:
            out["errors"][key] = repr(e)[-600:]; _wjson(dict(key=key, error=repr(e)[-2000:]), f"/vol/fid/errors/{key}.json"); vol.commit()
        finally:
            shutil.rmtree(base, ignore_errors=True)
    out["container_min"] = round((time.time() - t0) / 60, 4)
    return out


@app.function(gpu="L4", cpu=8, memory=32 * 1024, timeout=60 * 60, retries=0, volumes={"/vol": vol}, secrets=[hf_secret])
def fid_score(backbone_rev: str):
    """4 variants x 3 seeds on the same dev pilot keys with the hooked wrapper (= the authors' command): V0 video files as in step 2,
    V1 video + the authors' orientation rule, V2 lossless LZ4, V3 LZ4 + orientation. Outputs /vol/fid/score/<variant>/<seed>/test.csv."""
    import os
    import shutil
    import numpy as np
    import pandas as pd
    t0 = time.time(); vol.reload()
    with open("/root/s15_hooked_eval.py", "w") as f: f.write(HOOK_WRAPPER)
    keys = sorted(k[:-5] for k in os.listdir("/vol/fid/orient") if k.endswith(".json") and os.path.exists(f"/vol/rve/{k[:-5]}/prep.json"))
    O = {k: json.load(open(f"/vol/fid/orient/{k}.json")) for k in keys}
    hevc = {k: f"/vol/rve/{k}/out" for k in keys}; lz4 = {k: O[k]["lz4_path"] for k in keys}
    # orientation rule = the z check (z rises with InstanceNumber = inferior -> superior). The SimpleITK direction[2,2] rule flagged all
    # 100 pilot scans (ITK takes the slice normal, not the file order, after RAVE's InstanceNumber sort), while the smoke rebuilds showed
    # RAVE volumes are superior -> inferior for most scans; V4 flips every scan as a sensitivity check.
    flipk = [k for k in keys if O[k]["z_rule_flip"]]
    V = {"V0_hevc": (hevc, []), "V1_hevc_orient": (hevc, [hevc[k] for k in flipk]), "V2_lz4": (lz4, []), "V3_lz4_orient": (lz4, [lz4[k] for k in flipk]),
         "V4_hevc_flip_all": (hevc, [hevc[k] for k in keys])}
    out = dict(n_keys=len(keys), n_flip=len(flipk), n_flip_z_rule=sum(O[k]["z_rule_flip"] for k in keys),
               flip_rules_agree=sum(O[k]["flip"] == O[k]["z_rule_flip"] for k in keys), variants={})
    import rve
    t = rve.load_sample(lz4[keys[0]], use_hardware_acceleration=False); t = t.numpy() if hasattr(t, "numpy") else np.asarray(t)
    out["lz4_load_check"] = dict(shape=list(t.shape), finite=bool(np.isfinite(t).all()), min=float(t.min()), p1=float(np.percentile(t, 1)), max=float(t.max()))
    t = rve.load_sample(hevc[keys[0]], use_hardware_acceleration=False); t = t.numpy() if hasattr(t, "numpy") else np.asarray(t)
    out["hevc_load_check"] = dict(shape=list(t.shape), min=float(t.min()), p1=float(np.percentile(t, 1)), max=float(t.max()))
    y = [i % 2 for i in range(len(keys))]
    for i_v, (v, (paths, flips)) in enumerate(V.items()):
        csv = f"/tmp/fid_{v}.csv"
        pd.DataFrame(dict(accession=keys, image_paths=[json.dumps([paths[k]]) for k in keys], split="test", y=y,
                          time_at_event=[0 if t else 5 for t in y])).to_csv(csv, index=False)
        fj = f"/tmp/flip_{v}.json"; _wjson(flips, fj); out["variants"][v] = dict(n_flip=len(flips), seeds={})
        for i_s, s in enumerate(SEEDS):
            dst = f"/vol/fid/score/{v}/{s}"
            if os.path.exists(f"{dst}/test.csv") and os.path.exists(f"{dst}/done.json"): out["variants"][v]["seeds"][s] = "done before"; continue
            shutil.rmtree(dst, ignore_errors=True); os.makedirs(dst); rr = f"/tmp/frun_{v}"; shutil.rmtree(f"{rr}/{s}", ignore_errors=True)
            cmd = _test_cmd(s, dst, csv, rr, backbone_rev, 29700 + 10 * i_v + i_s, "", "/tmp/hf_modules_fid")
            cmd = cmd[:1] + ([f"HOOK_FLIP={fj}"] if flips else []) + cmd[1:]
            if "dataloader.num_workers" not in cmd: cmd += ["dataloader.num_workers", "0"]   # review: the flip patch must run in this process
            r = _sh(cmd, cwd="/opt/pf", timeout=SEED_TIMEOUT_S); rec = dict(rc=r["rc"], sec=r["sec"], err_tail=r["err"][-1200:])
            src = f"{rr}/{s}/checkpoints/3/test.csv"
            if os.path.exists(src): shutil.copy2(src, f"{dst}/test.csv")
            try:
                sv = _read_survival(f"{dst}/test.csv"); arr = np.array([sv[k] for k in keys if k in sv], float)
                rec.update(all_keys=bool(set(sv) == set(keys)), finite=bool(arr.size and np.isfinite(arr).all()))
            except Exception as e: rec["parse_error"] = repr(e)[-400:]
            if os.path.exists(f"{dst}/flip_seen.json"):
                with open(f"{dst}/flip_seen.json") as fh: rec["flip_seen"] = json.load(fh)
            if flips and (rec.get("flip_seen") or {}).get("n_flip_seen") != len(flips): rec["flip_error"] = "not every listed scan was flipped"
            if rec.get("all_keys") and rec.get("finite") and "flip_error" not in rec: _wjson(dict(n=len(keys)), f"{dst}/done.json")
            vol.commit(); out["variants"][v]["seeds"][s] = rec
    out["container_min"] = round((time.time() - t0) / 60, 4)
    return out


# ----------------------------------------------------------------------------------------------------------------- fine-map pilot
FINE_TASK = "s15_fine_pilot"
FINE_PERT_HU = 800
FINE_PERT = ((16, 12, 40), (17, 20, 10), (10, 16, 33))   # native fine tokens (depth, row, column) perturbed in smoke scan 1; scan 2: the first
FINE_STRIDE = (8, 8, 4)                                   # ChestCTEmbed3D strides (depth, rows, columns); check C2 tests this


def _mask_series(files, dst, boxes):
    """a copy of the series whose pixels are +1000 HU inside the tumour boxes and -1000 HU elsewhere, every other tag unchanged, so RAVE
    puts the boxes through exactly the scan's own preprocessing. Box = DICOM SCOORD (x = column, y = row; (0,0) = top-left corner of the
    top-left pixel): pixels [floor(y0), ceil(y1)) x [floor(x0), ceil(x1))."""
    import os
    import numpy as np
    import pydicom
    os.makedirs(dst, exist_ok=True); B = {}
    for sop, x0, y0, x1, y1 in boxes: B.setdefault(sop, []).append((x0, y0, x1, y1))
    hit, area_mm2 = set(), 0.0
    for p in files:
        ds = pydicom.dcmread(p)
        if ds.file_meta.TransferSyntaxUID.is_compressed: ds.decompress()
        if not ds.file_meta.TransferSyntaxUID.is_little_endian: raise RuntimeError("big-endian pixel data is not handled")
        for tag in ((0x0028, 0x0120), (0x0028, 0x0121)):        # PixelPaddingValue / range limit: no reader may treat mask pixels as padding
            if tag in ds: del ds[tag]
        a = ds.pixel_array; m = np.zeros(a.shape, bool)
        for (x0, y0, x1, y1) in B.get(ds.SOPInstanceUID, []):
            m[max(int(np.floor(y0)), 0):min(int(np.ceil(y1)), a.shape[0]), max(int(np.floor(x0)), 0):min(int(np.ceil(x1)), a.shape[1])] = True
            ps = [float(v) for v in ds.PixelSpacing]; area_mm2 += (x1 - x0) * ps[1] * (y1 - y0) * ps[0]; hit.add(ds.SOPInstanceUID)
        slope = float(getattr(ds, "RescaleSlope", 1) or 1); icpt = float(getattr(ds, "RescaleIntercept", 0) or 0)
        hi, lo = round((1000 - icpt) / slope), round((-1000 - icpt) / slope)
        bits = int(getattr(ds, "BitsStored", a.dtype.itemsize * 8)); signed = int(getattr(ds, "PixelRepresentation", 0)) == 1
        vmin, vmax = (-(2 ** (bits - 1)), 2 ** (bits - 1) - 1) if signed else (0, 2 ** bits - 1)
        if not (vmin <= lo <= vmax and vmin <= hi <= vmax): raise RuntimeError(f"mask values {lo}/{hi} do not fit {bits} bits (signed {signed})")
        ds.PixelData = np.where(m, hi, lo).astype(a.dtype).tobytes()
        if a.dtype.itemsize == 2: ds["PixelData"].VR = "OW"
        ds.save_as(os.path.join(dst, os.path.basename(p)))
    missing = sorted(set(B) - hit)
    if missing: raise RuntimeError(f"{len(missing)} boxed images not found in the series")
    return dict(n_box_images=len(hit), box_area_mm2_sum=area_mm2)


def _rebuild_sitk(series_dir):
    """the independent rebuild of _independent_check (SimpleITK GDCM order, 1.25 mm linear, middle 256 slices, centre crop/pad 256, HU
    clip), returned as an array (smoke only: with lossless files it should equal RAVE's volume in one of the two z orders)."""
    import numpy as np
    import SimpleITK as sitk
    r = sitk.ImageSeriesReader(); r.SetFileNames(r.GetGDCMSeriesFileNames(series_dir)); img = r.Execute()
    sp = img.GetSpacing(); sz = img.GetSize(); t = [1.25, 1.25, 1.25]
    rs = sitk.ResampleImageFilter(); rs.SetOutputSpacing(t); rs.SetSize([int(round(sz[i] * sp[i] / t[i])) for i in range(3)])
    rs.SetOutputDirection(img.GetDirection()); rs.SetOutputOrigin(img.GetOrigin()); rs.SetTransform(sitk.Transform()); rs.SetDefaultPixelValue(0)
    rs.SetInterpolator(sitk.sitkLinear); v = sitk.GetArrayFromImage(rs.Execute(img)).astype(np.float32)
    if v.shape[0] > 256: s0 = (v.shape[0] - 256) // 2; v = v[s0:s0 + 256]
    pad = float(v.min()); out = np.full((v.shape[0], 256, 256), pad, np.float32)
    def win(n):
        if n >= 256: a = (n - 256) // 2; return slice(a, a + 256), slice(0, 256)
        a = (256 - n) // 2; return slice(0, n), slice(a, a + n)
    (sh, dh), (sw, dw) = win(v.shape[1]), win(v.shape[2]); out[:, dh, dw] = v[:, sh, sw]
    return np.clip(out, -1024, 3071)


def _commit_retry(n=3):
    for i in range(n):
        try: vol.commit(); return
        except Exception:
            if i == n - 1: raise
            time.sleep(3 * (i + 1))


def _fine_prep_one(r, independent=False):
    """one box scan: download; RAVE (lossless) of the CT and of the box-mask copy; mask = decoded > 0; checks; QC slices; saved at once."""
    import os
    import shutil
    import numpy as np
    import rve
    key = r.key; base = f"/tmp/fine/{r.series_uid}"; shutil.rmtree(base, ignore_errors=True)
    try:
        files = _download(r.url, f"{base}/dicom"); geo = _geometry(files); geo.pop("files_by_position"); o = _orient(files)
        ct = _rave_lz4(f"{base}/dicom", key, f"{base}/lz4")
        ms = _mask_series(files, f"{base}/mask", json.loads(r.boxes))
        mk = _rave_lz4(f"{base}/mask", key, f"{base}/lz4m")
        def ld(p):
            t = rve.load_sample(p, use_hardware_acceleration=False); return (t.numpy() if hasattr(t, "numpy") else np.asarray(t)).astype(np.float32)
        v, mv = ld(ct), ld(mk)
        if v.shape != mv.shape: raise RuntimeError(f"CT {v.shape} and mask {mv.shape} differ")
        if not (v.ndim == 3 and v.shape[0] <= 256 and v.shape[1:] == (256, 256)): raise RuntimeError(f"unexpected RAVE shape {v.shape}")
        mask = mv > 0
        if not mask.any(): raise RuntimeError("empty mask after preprocessing")
        exp = ms["box_area_mm2_sum"] * geo["spacing_pos"] / 1.25 ** 3
        rec = dict(key=key, series_uid=r.series_uid, pid=int(r.pid), shape=list(v.shape), n_mask_vox=int(mask.sum()), exp_mask_vox=float(exp),
                   mask_ratio=float(mask.sum() / exp) if exp > 0 else None, ct_hu_in_mask_mean=float(v[mask].mean()),
                   ct_frac_soft_in_mask=float((v[mask] > -300).mean()), ct_min=float(v.min()), ct_p1=float(np.percentile(v, 1)),
                   mask_values=dict(min=float(mv.min()), max=float(mv.max())), **ms, **geo, **{f"orient_{k}": vv for k, vv in o.items()})
        try:
            from scipy import ndimage
            rec["n_components"] = int(ndimage.label(mask)[1])
        except Exception as e: rec["n_components"] = None; rec["components_error"] = repr(e)[-200:]
        if independent:
            try:
                ref = _rebuild_sitk(f"{base}/dicom"); refm = _rebuild_sitk(f"{base}/mask") > 0
                if ref.shape == v.shape:
                    d0, d1 = float(np.abs(v - ref).mean()), float(np.abs(v - ref[::-1]).mean()); flip = d1 < d0
                    rm = refm[::-1] if flip else refm
                    rec["independent"] = dict(mean_abs_hu=d0, mean_abs_hu_zflipped=d1, mask_dice=float(2 * (rm & mask).sum() / (rm.sum() + mask.sum())))
                else: rec["independent"] = dict(shape_ref=list(ref.shape))
            except Exception as e: rec["independent"] = dict(error=repr(e)[-400:])
        c = [int(np.argmax(mask.sum((1, 2)))), int(np.argmax(mask.sum((0, 2)))), int(np.argmax(mask.sum((0, 1))))]   # max-area slice per axis
        with _COMMIT_LOCK:
            for d in ("/vol/fine/prep", "/vol/fine/mask", "/vol/fine/qc"): os.makedirs(d, exist_ok=True)
            dst = f"/vol/fine/rve_lz4/{key}"; shutil.rmtree(dst, ignore_errors=True); os.makedirs(dst)   # own folder: A2's files are never touched
            target = os.path.join(dst, os.path.basename(ct.rstrip("/"))); (shutil.copytree if os.path.isdir(ct) else shutil.copy2)(ct, target)
            np.savez_compressed(f"/vol/fine/mask/{key}.npz", packed=np.packbits(mask.ravel()), shape=np.array(mask.shape))
            np.savez_compressed(f"/vol/fine/qc/{key}.npz", centroid=np.array(c), ax_ct=v[c[0]].astype(np.int16), ax_m=mask[c[0]], co_ct=v[:, c[1]].astype(np.int16), co_m=mask[:, c[1]])
            rec["lz4_path"] = target
            _wjson(rec, f"/vol/fine/prep/{key}.json.tmp"); os.replace(f"/vol/fine/prep/{key}.json.tmp", f"/vol/fine/prep/{key}.json")
            if os.path.exists(f"/vol/fine/errors/{key}.json"): os.remove(f"/vol/fine/errors/{key}.json")
            _commit_retry()
        return rec
    except Exception as e:
        with _COMMIT_LOCK:
            os.makedirs("/vol/fine/errors", exist_ok=True); _wjson(dict(key=key, error=repr(e)[-2000:]), f"/vol/fine/errors/{key}.json")
            try: vol.commit()
            except Exception: pass
        return dict(key=key, error=repr(e)[-600:])
    finally:
        shutil.rmtree(base, ignore_errors=True)


@app.function(cpu=4, memory=16 * 1024, timeout=45 * 60, retries=0, volumes={"/vol": vol})
def fine_prep(shard: int, nshard: int, limit_min: float):
    import os
    t0 = time.time(); vol.reload(); R = _rows("fine"); R = R[R.group == "box"].sort_values("key")
    rows = list(R.itertuples(index=False))[shard::nshard]; out = dict(shard=shard, n=len(rows), done=[], errors={}, skipped=0)
    for r in rows:
        if os.path.exists(f"/vol/fine/prep/{r.key}.json"): out["skipped"] += 1; continue
        if (time.time() - t0) / 60 > limit_min: break
        rec = _fine_prep_one(r)
        if "error" in rec: out["errors"][r.key] = rec["error"]
        else: out["done"].append(dict(key=r.key, mask_ratio=rec["mask_ratio"], n_components=rec.get("n_components")))
    out["container_min"] = round((time.time() - t0) / 60, 4)
    return out


def _fine_paths(keys):
    """lossless file per key: box scans from their prep record, controls from A2 (/vol/fid/orient/<key>.json)."""
    import os
    P = {}
    for k in keys:
        f = f"/vol/fine/prep/{k}.json" if os.path.exists(f"/vol/fine/prep/{k}.json") else f"/vol/fid/orient/{k}.json"
        with open(f) as h: P[k] = json.load(h)["lz4_path"]
    return P


def _link(name, target, root):
    """root/<name>/<basename of target> -> target (keeps the RAVE folder's own name; the accession appears in the path)."""
    import os
    d = os.path.join(root, name); os.makedirs(d, exist_ok=True); lp = os.path.join(d, os.path.basename(target.rstrip("/")))
    if not os.path.lexists(lp): os.symlink(target, lp)
    return lp


def _fine_run(rows, dst, run_root, backbone_rev, port, maps_dir, pert=None):
    """rows = [(accession, image path)]; the hooked wrapper (= the authors' command), seed 0, batch 1, workers 0, HOOK_FULL (+ HOOK_PERTURB).
    A single row gets a second (padding) row so the authors' metric code sees two rows; its map is not used."""
    import os
    import shutil
    import pandas as pd
    if len(rows) == 1: rows = rows + [(rows[0][0] + "__pad", _link(rows[0][0] + "__pad", rows[0][1], "/tmp/padrow"))]
    os.makedirs(dst, exist_ok=True); os.makedirs(maps_dir, exist_ok=True); shutil.rmtree(f"{run_root}/seed0", ignore_errors=True)
    y = [i % 2 for i in range(len(rows))]; csv = f"/tmp/{os.path.basename(dst)}.csv"
    pd.DataFrame(dict(accession=[a for a, _ in rows], image_paths=[json.dumps([p]) for _, p in rows], split="test", y=y,
                      time_at_event=[0 if t else 5 for t in y])).to_csv(csv, index=False)
    cmd = _test_cmd("seed0", dst, csv, run_root, backbone_rev, port, "", "/tmp/hf_modules_fine")
    extra = [f"HOOK_FULL={maps_dir}"]
    if pert: pj = f"/tmp/{os.path.basename(dst)}_pert.json"; _wjson(pert, pj); extra.append(f"HOOK_PERTURB={pj}")
    cmd = cmd[:1] + extra + cmd[1:] + ["dataloader.batch_size", "1", "dataloader.eval_batch_size", "1"]   # as the config; stated explicitly
    if "dataloader.num_workers" not in cmd: cmd += ["dataloader.num_workers", "0"]          # the load patch must run in this process
    r = _sh(cmd, cwd="/opt/pf", timeout=SEED_TIMEOUT_S); rec = dict(rc=r["rc"], sec=r["sec"], err_tail=r["err"][-1500:])
    src = f"{run_root}/seed0/checkpoints/3/test.csv"
    if os.path.exists(src): shutil.copy2(src, f"{dst}/test.csv")
    for f in ("full_rec.json", "pert_seen.json"):
        if os.path.exists(f"{dst}/{f}"):
            with open(f"{dst}/{f}") as h: rec[f[:-5]] = json.load(h)
    try: rec["logits"] = {k: v[0] for k, v in _read_survival(f"{dst}/test.csv").items()}
    except Exception as e: rec["logits_error"] = repr(e)[-300:]
    fr = rec.get("full_rec") or []
    rec["n_maps"] = sum(os.path.exists(f"{maps_dir}/{a}.npz") for a, _ in rows)
    rec["c1_max"] = max([max(v for kk, v in x.items() if kk.startswith("c1_maxdiff")) for x in fr], default=None)
    rec["blocks_complete"] = all(all(v for kk, v in x.items() if kk.startswith("blocks_complete")) for x in fr) if fr else None
    return rec


@app.function(gpu="L4", cpu=8, memory=32 * 1024, timeout=40 * 60, retries=0, volumes={"/vol": vol}, secrets=[hf_secret])
def fine_smoke(backbone_rev: str):
    """smoke: prepare the first 2 box scans (with the independent rebuild), then score them, 4 perturbed copies (check C2) and 1 control
    (check C3: equals A2's V2_lz4 seed-0 logit); check C1 on every row. Maps go to /vol/fine/smoke/maps (not used by the analysis)."""
    import os
    import shutil
    import numpy as np
    t0 = time.time(); vol.reload()
    with open("/root/s15_hooked_eval.py", "w") as f: f.write(HOOK_WRAPPER)
    R = _rows("fine"); box = R[R.group == "box"].sort_values("key").iloc[:2]; ctrl = R[R.group == "ctrl"].sort_values("key").iloc[:1]
    out = dict(versions=_versions(), prep={})
    for r in box.itertuples(index=False):
        rec = json.load(open(f"/vol/fine/prep/{r.key}.json")) if os.path.exists(f"/vol/fine/prep/{r.key}.json") else _fine_prep_one(r, independent=True)
        out["prep"][r.key] = rec
        if "error" in rec: out["container_min"] = round((time.time() - t0) / 60, 4); return out
    keys = list(box.key); ck = ctrl.key.iloc[0]; P = _fine_paths(keys + [ck])
    rows = [(k, P[k]) for k in keys]; pert = {}; expect = {}
    for i_k, k in enumerate(keys):
        D = out["prep"][k]["shape"][0]; pad = (256 - D) // 2
        for j, (a0, a1, a2) in enumerate(FINE_PERT if i_k == 0 else FINE_PERT[:1]):
            d0 = FINE_STRIDE[0] * a0 - pad
            if not (0 <= d0 and d0 + FINE_STRIDE[0] <= D): continue
            name = f"{k}__P{j}"; lp = _link(name, P[k], "/tmp/pert")
            pert[lp] = [d0, d0 + FINE_STRIDE[0], FINE_STRIDE[1] * a1, FINE_STRIDE[1] * (a1 + 1), FINE_STRIDE[2] * a2, FINE_STRIDE[2] * (a2 + 1), FINE_PERT_HU]
            rows.append((name, lp)); expect[name] = (k, [a0, a1, a2])
    rows.append((ck, P[ck]))
    maps = "/vol/fine/smoke/maps"; shutil.rmtree(maps, ignore_errors=True)
    rec = _fine_run(rows, "/vol/fine/smoke/run", "/tmp/fsmoke", backbone_rev, 29801, maps, pert=pert)
    out["run"] = {k: v for k, v in rec.items() if k != "full_rec"}
    c2 = {}
    def most_changed(a, b):
        d = np.sqrt(((a.astype(np.float32) - b.astype(np.float32)) ** 2).sum(0)); top = np.argsort(d.ravel())[::-1][:3]
        return [int(x) for x in np.unravel_index(top[0], d.shape)], [[int(x) for x in np.unravel_index(t, d.shape)] for t in top], float(d.ravel()[top[0]] / max(d.ravel()[top[1]], 1e-12))
    for name, (k, e) in expect.items():
        try:
            A, B = np.load(f"{maps}/{name}.npz"), np.load(f"{maps}/{k}.npz"); r = dict(expected=e)
            for sc, f in (("fine", 1), ("mid", 4), ("coarse", 16)):
                am, t3, ratio = most_changed(A[sc], B[sc]); want = [x // f for x in e]
                r[sc] = dict(argmax=am, top3=t3, ratio_1st_2nd=ratio, want=want, ok=bool(am == want))
            dh = A["hu_mean"].astype(np.float32) - B["hu_mean"].astype(np.float32); at = float(dh[tuple(e)]); dh[tuple(e)] = 0
            r["hu_delta"] = dict(at_target=at, max_abs_elsewhere=float(np.abs(dh).max()), ok=bool(abs(at - FINE_PERT_HU) <= 2 and np.abs(dh).max() <= 1e-3))
            r["ok"] = bool(r["fine"]["ok"] and r["hu_delta"]["ok"]); c2[name] = r
        except Exception as ex: c2[name] = dict(error=repr(ex)[-300:])
    out["c2"] = c2
    try:
        a2 = _read_survival(f"/vol/fid/score/V2_lz4/seed0/test.csv")[ck][0]; out["c3"] = dict(logit=rec["logits"][ck], a2_v2_lz4=a2, diff=abs(rec["logits"][ck] - a2))
    except Exception as ex: out["c3"] = dict(error=repr(ex)[-300:])
    out["ok"] = bool(rec.get("rc") == 0 and rec.get("c1_max") == 0 and rec.get("blocks_complete") and len(c2) >= 3 and all(x.get("ok") for x in c2.values())
                     and (rec.get("pert_seen") or {}).get("n_pert_seen") == len(pert) and out["c3"].get("diff", 1) <= 0.02 and rec["n_maps"] == len(rows))
    vol.commit(); out["container_min"] = round((time.time() - t0) / 60, 4)
    return out


@app.function(gpu="L4", cpu=8, memory=32 * 1024, timeout=60 * 60, retries=0, volumes={"/vol": vol}, secrets=[hf_secret])
def fine_score(backbone_rev: str, nchunk: int = 4):
    """all prepared box scans + the 40 controls, seed 0, full native maps; per chunk the maps are written to a staging folder and moved
    to /vol/fine/maps (then committed) only if the run ended with rc 0 and its test.csv holds every scan of the chunk, so a broken chunk
    cannot leave maps without logits; keys already in /vol/fine/maps are not redone."""
    import os
    import shutil
    t0 = time.time(); vol.reload()
    with open("/root/s15_hooked_eval.py", "w") as f: f.write(HOOK_WRAPPER)
    R = _rows("fine")
    box = sorted(k for k in R[R.group == "box"].key if os.path.exists(f"/vol/fine/prep/{k}.json"))
    ctrl = sorted(k for k in R[R.group == "ctrl"].key if os.path.exists(f"/vol/fid/orient/{k}.json"))
    keys = box + ctrl; P = _fine_paths(keys); out = dict(n_box=len(box), n_ctrl=len(ctrl), chunks={})
    for c in range(nchunk):
        todo = [k for k in keys[c::nchunk] if not os.path.exists(f"/vol/fine/maps/{k}.npz")]
        if not todo: out["chunks"][c] = "done before"; continue
        tag = f"c{c}_{int(time.time())}"; stage = f"/vol/fine/stage/{tag}"
        rec = _fine_run([(k, P[k]) for k in todo], f"/vol/fine/score/{tag}", f"/tmp/frun_{c}", backbone_rev, 29810 + c, stage)
        good = rec.get("rc") == 0 and set(todo) <= set(rec.get("logits") or {}) and all(os.path.exists(f"{stage}/{k}.npz") for k in todo)
        if good:
            os.makedirs("/vol/fine/maps", exist_ok=True)
            for k in todo: shutil.move(f"{stage}/{k}.npz", f"/vol/fine/maps/{k}.npz")
        else:                                   # a failed chunk's records must not be read by the analysis (it globs score/*/)
            os.makedirs("/vol/fine/score_failed", exist_ok=True); shutil.move(f"/vol/fine/score/{tag}", f"/vol/fine/score_failed/{tag}")
        shutil.rmtree(stage, ignore_errors=True)
        rec.pop("full_rec", None); rec.update(n_todo=len(todo), moved=bool(good)); out["chunks"][c] = rec; _commit_retry()
    out["n_maps_total"] = sum(os.path.exists(f"/vol/fine/maps/{k}.npz") for k in keys)
    out["container_min"] = round((time.time() - t0) / 60, 4)
    return out


@app.function(cpu=1, memory=2048, timeout=10 * 60, retries=0, volumes={"/vol": vol})
def fine_count():
    import os
    t0 = time.time(); vol.reload(); R = _rows("fine"); box = list(R[R.group == "box"].key)
    return dict(n_box=len(box), prepared=sum(os.path.exists(f"/vol/fine/prep/{k}.json") for k in box),
                errors={k: json.load(open(f"/vol/fine/errors/{k}.json"))["error"][-300:] for k in box if os.path.exists(f"/vol/fine/errors/{k}.json")},
                maps=sum(os.path.exists(f"/vol/fine/maps/{k}.npz") for k in R.key), container_min=round((time.time() - t0) / 60, 4))


# ----------------------------------------------------------------------------------------------------------------- B1 (TEST_PLAN.md A2)
B1_TASK = "s15_b1"
B1_CLIP = "-1024,3071"                                    # RAVE configs/exporters/video_hevc.yaml hu_min, hu_max
B1_LISTS = ("test_A", "test_B")
B1_SCORE_TIMEOUT_MIN = 45                              # 3 seeds of about 555 scans: about 25 min (smaller worst case for the money guard)
B1_FLIP_TIMEOUT_MIN = 25                               # S1: about 400 flagged scans x 3 seeds with loader workers: about 15 min
B1_ACCOUNT = {"test_A": "armanfo", "test_B": "shforghani2002"}   # half B moved off forghanishayan (project room 7.5 < about 8 needed); operational only


def _b1_prep_one(rg):
    """one test series: download, geometry, orientation flag (z rule), RAVE with the lossless exporter; record written last = done."""
    import os
    import shutil
    import numpy as np
    import rve
    uid = rg.iloc[0].series_uid; base = f"/tmp/b1/{uid}"; out = []
    if all(os.path.exists(f"/vol/b1/prep/{uid}__{v}.json") for v in rg.variant): return [dict(key=f"{uid}__{v}", skipped=True) for v in rg.variant]
    shutil.rmtree(base, ignore_errors=True)
    try:
        files = _download(rg.iloc[0].url, f"{base}/dicom"); geo = _geometry(files); geo.pop("files_by_position"); o = _orient(files)
        for r in rg.itertuples(index=False):
            key = f"{uid}__{r.variant}"
            if r.variant != "full": raise RuntimeError(f"variant {r.variant} not expected in a test list")
            outp = _rave_lz4(f"{base}/dicom", key, f"{base}/lz4")
            try:
                meta = json.load(open(os.path.join(outp, "metadata.json"))) if os.path.isdir(outp) else _lz4_meta(outp); meta_src = "rave_metadata"
            except Exception as e:
                meta = {}; meta_src = f"unreadable: {repr(e)[-200:]}"
            pm = meta.get("processing_metadata", {})
            if not pm.get("original_spacing"):                # recorded fallback: the spacing SimpleITK gives in InstanceNumber order (RAVE's reader)
                pm = dict(pm, original_spacing=o["sitk_spacing_instance_order"]); meta_src += "; spacing from SimpleITK (InstanceNumber order)"
            t = rve.load_sample(outp, use_hardware_acceleration=False); t = t.numpy() if hasattr(t, "numpy") else np.asarray(t)
            rec = dict(key=key, series_uid=uid, variant=r.variant, n_files_series=geo["n_files"], dicom_spacing_pos=geo["spacing_pos"], dicom_spacing_min=geo["spacing_min"],
                       dicom_spacing_max=geo["spacing_max"], dicom_thickness=geo["thickness"], instance_monotonic=geo["instance_monotonic"], manifest_true_spacing=r.true_spacing,
                       rave_original_spacing=pm.get("original_spacing"), rave_original_shape=pm.get("original_shape"), rave_final_shape=pm.get("final_shape"),
                       lz4_shape=list(t.shape), lz4_min=float(t.min()), lz4_max=float(t.max()), lz4_frac_below_clip=float((t < -1024).mean()),
                       z_rule_flip=o["z_rule_flip"], sitk_dir22=o["sitk_dir22"], sitk_spacing_instance_order=o["sitk_spacing_instance_order"], meta_source=meta_src)
            with _COMMIT_LOCK:
                dst = f"/vol/b1/rve/{key}"; shutil.rmtree(dst, ignore_errors=True); os.makedirs(dst)
                target = os.path.join(dst, os.path.basename(outp.rstrip("/"))); (shutil.copytree if os.path.isdir(outp) else shutil.copy2)(outp, target)
                rec["lz4_path"] = target; os.makedirs("/vol/b1/prep", exist_ok=True)
                _wjson(rec, f"/vol/b1/prep/{key}.json.tmp"); os.replace(f"/vol/b1/prep/{key}.json.tmp", f"/vol/b1/prep/{key}.json")
                if os.path.exists(f"/vol/b1/errors/{key}.json"): os.remove(f"/vol/b1/errors/{key}.json")
                _commit_retry()
            out.append(dict(key=key, shape=rec["lz4_shape"], below=rec["lz4_frac_below_clip"]))
    except Exception as e:
        with _COMMIT_LOCK:
            os.makedirs("/vol/b1/errors", exist_ok=True)
            for v in rg.variant:
                k = f"{uid}__{v}"
                if not os.path.exists(f"/vol/b1/prep/{k}.json"): _wjson(dict(key=k, error=repr(e)[-2000:]), f"/vol/b1/errors/{k}.json"); out.append(dict(key=k, error=repr(e)[-400:]))
            try: vol.commit()
            except Exception: pass
    finally:
        shutil.rmtree(base, ignore_errors=True)
    return out


@app.function(cpu=4, memory=16 * 1024, timeout=45 * 60, retries=0, volumes={"/vol": vol})
def b1_prep(shard: int, nshard: int, limit_min: float, list_name: str, threads: int = 3):
    from concurrent.futures import ThreadPoolExecutor
    t0 = time.time(); vol.reload(); R = _rows(list_name); uids = sorted(R.series_uid.unique()); mine = uids[shard::nshard]; res, stopped = [], []
    def one(u):
        if (time.time() - t0) / 60 > limit_min: stopped.append(u); return []
        return _b1_prep_one(R[R.series_uid == u])
    with ThreadPoolExecutor(threads) as ex:
        for r in ex.map(one, mine): res += r
    return dict(shard=shard, list=list_name, n_uids=len(mine), n_not_started=len(stopped), n_done=sum(1 for r in res if "shape" in r),
                n_skipped=sum(1 for r in res if r.get("skipped")), errors={r["key"]: r["error"] for r in res if "error" in r}, container_min=round((time.time() - t0) / 60, 4))


def _b1_csv(keys, P, path, flip_paths=None):
    import pandas as pd
    y = [i % 2 for i in range(len(keys))]
    pd.DataFrame(dict(accession=keys, image_paths=[json.dumps([P[k]["lz4_path"]]) for k in keys], split="test", y=y,
                      time_at_event=[0 if v else 5 for v in y])).to_csv(path, index=False)


def _b1_seed(s, keys, csv, dst, run_root, backbone_rev, port, mods, timeout_s, tok_dir=None, flip_json=None, workers0=False, pos_dir=None, nod_dir=None):
    """one seed of the authors' command through the hooked wrapper with clipping (+ seed-0 tokens, + flips); returns the check record."""
    import os
    import shutil
    import numpy as np
    shutil.rmtree(dst, ignore_errors=True); os.makedirs(dst); shutil.rmtree(f"{run_root}/{s}", ignore_errors=True)
    if tok_dir: shutil.rmtree(tok_dir, ignore_errors=True); os.makedirs(tok_dir)
    cmd = _test_cmd(s, dst, csv, run_root, backbone_rev, port, "", mods)
    def set_opt(c, key, val):                            # replace an existing --opts value or append it (never a duplicate key)
        if key in c: i = c.index(key); c[i + 1] = str(val)
        else: c += [key, str(val)]
    nw = 0 if workers0 else (int(cmd[cmd.index("dataloader.num_workers") + 1]) if "dataloader.num_workers" in cmd else 4)   # 4 = config default (flips too: the patch reaches forked workers)
    tok_env = ([f"HOOK_B1={tok_dir}"] + ([f"HOOK_B1POS={pos_dir}"] if pos_dir else ["HOOK_FINDER=/root/s15/finder_v1.npz"])) if tok_dir else []
    extra = [f"HOOK_CLIP={B1_CLIP}", f"HOOK_WORKERS={nw}"] + tok_env + ([f"HOOK_FLIP={flip_json}"] if flip_json else []) + ([f"HOOK_NOD={nod_dir}"] if (nod_dir and tok_dir) else [])
    cmd = cmd[:1] + extra + cmd[1:]
    for key, val in (("dataloader.batch_size", 1), ("dataloader.eval_batch_size", 1), ("dataloader.num_workers", nw)): set_opt(cmd, key, val)
    r = _sh(cmd, cwd="/opt/pf", timeout=int(timeout_s)); rec = dict(rc=r["rc"], sec=r["sec"], err_tail=r["err"][-1500:], num_workers=nw)
    src = f"{run_root}/{s}/checkpoints/3/test.csv"
    if os.path.exists(src): shutil.copy2(src, f"{dst}/test.csv")
    try:
        sv = _read_survival(f"{dst}/test.csv"); arr = np.array([sv[k] for k in keys if k in sv], dtype=float); rec["logits"] = {k: list(v) for k, v in sv.items()}
        rec.update(n_rows=len(sv), all_keys=bool(set(sv) == set(keys)), finite=bool(arr.size and np.isfinite(arr).all()), shape_ok=bool(arr.shape == (len(keys), 6)))
    except Exception as e: rec["parse_error"] = repr(e)[-500:]
    if os.path.exists(f"{dst}/hooked.npz"):
        with np.load(f"{dst}/hooked.npz") as z:
            rec["hidden_rows"] = int(len(z["acc"])); rec["acc_match"] = bool(sorted(z["acc"].tolist()) == sorted(keys)); rec["hidden_finite"] = bool(np.isfinite(z["hidden"]).all())
    for f in ("clip_check.json", "full_rec.json", "flip_seen.json"):
        if os.path.exists(f"{dst}/{f}"):
            with open(f"{dst}/{f}") as h: rec[f[:-5]] = json.load(h)
    cc = rec.get("clip_check") or {}; lo, hi = (int(x) for x in B1_CLIP.split(","))
    rec["clip_ok"] = bool(cc.get("n") == len(keys) and cc.get("min_input") is not None and cc["min_input"] >= lo and cc["max_input"] <= hi
                          and str(cc.get("num_workers")) == str(nw))
    if tok_dir:
        fr = rec.get("full_rec") or []
        rec["tokens_present"] = bool(all(os.path.exists(f"{tok_dir}/{k}.npz") for k in keys)); rec["n_records"] = len(fr)
        rec["c1_max"] = max([max(v for kk, v in x.items() if kk.startswith("c1_maxdiff")) for x in fr], default=None)
        rec["blocks_complete"] = bool(fr and all(x.get(f"blocks_complete_s{s_}") for x in fr for s_ in range(3)))
        rec["n_top_min"] = min([x["n_top"] for x in fr], default=None); rec["n_rand_min"] = min([x["n_rand"] for x in fr], default=None)
        rec["n_not_contiguous"] = sum(1 for x in fr if not x.get("real_contiguous")); rec["n_scores_not_finite"] = sum(1 for x in fr if not x.get("scores_finite"))
        if nod_dir:                                       # LIDC: fingerprint passed and nodule file written for >= 98% of the scans
            rec["n_nod_ok"] = sum(1 for x in fr if x.get("nod_ok")); rec["n_nod_files"] = sum(1 for k in keys if os.path.exists(f"{tok_dir}/{k}.nod.npz"))
            rec["n_nod_groups"] = sum(x.get("nod_groups", 0) for x in fr)
            rec["nod_ok_all"] = bool(rec["n_nod_ok"] == rec["n_nod_files"] and rec["n_nod_ok"] >= 0.98 * len(keys))
    rec["ok"] = bool(rec["rc"] == 0 and rec.get("all_keys") and rec.get("finite") and rec.get("shape_ok") and rec.get("hidden_rows") == len(keys) and rec.get("acc_match")
                     and rec.get("hidden_finite") and rec["clip_ok"]
                     and (not tok_dir or (rec["tokens_present"] and rec["n_records"] == len(keys) and rec["c1_max"] == 0 and rec["blocks_complete"]))
                     and (not (nod_dir and tok_dir) or rec["nod_ok_all"]))
    return rec


@app.function(gpu="L4", cpu=8, memory=32 * 1024, timeout=45 * 60, retries=0, volumes={"/vol": vol}, secrets=[hf_secret])
def b1_smoke(backbone_rev: str, list_name: str):
    """B1 smoke on this account: prepare the first 2 series of the list; seed 0 with tokens (configured workers), then seed 0 again with
    workers 0: logits must be identical (the clipping patch reaches forked workers); clipping applied; C1 = 0; tokens shaped."""
    import os
    import numpy as np
    t0 = time.time(); vol.reload()
    with open("/root/s15_hooked_eval.py", "w") as f: f.write(HOOK_WRAPPER)
    import hashlib
    R = _rows(list_name); out = dict(versions=_versions(), prep=[], finder_sha256=hashlib.sha256(open("/root/s15/finder_v1.npz", "rb").read()).hexdigest())
    keys, out_of_range = [], False                       # the first series of the list, until 2 are prepared and >= 1 has values outside the clip range
    for u in R.series_uid.drop_duplicates().tolist()[:10]:
        out["prep"] += _b1_prep_one(R[R.series_uid == u]); k = f"{u}__full"
        if not os.path.exists(f"/vol/b1/prep/{k}.json"): continue
        p = json.load(open(f"/vol/b1/prep/{k}.json")); oor = p["lz4_min"] < -1024 or p["lz4_max"] > 3071
        if len(keys) < 1 or oor or out_of_range: keys.append(k); out_of_range = out_of_range or oor
        if len(keys) == 2 and out_of_range: break
        if len(keys) == 2 and not out_of_range: keys = keys[:1]
    out["smoke_keys_out_of_clip_range"] = out_of_range
    if len(keys) < 2: out["container_min"] = round((time.time() - t0) / 60, 4); return out
    P = {k: json.load(open(f"/vol/b1/prep/{k}.json")) for k in keys}; csv = "/tmp/b1_smoke.csv"; _b1_csv(keys, P, csv)
    a = _b1_seed("seed0", keys, csv, "/vol/b1/smoke/w", "/tmp/b1s_w", backbone_rev, 29901, "/tmp/hf_modules_b1s", 17 * 60, tok_dir="/vol/b1/smoke/tok")
    b = _b1_seed("seed0", keys, csv, "/vol/b1/smoke/w0", "/tmp/b1s_w0", backbone_rev, 29902, "/tmp/hf_modules_b1s", 17 * 60, workers0=True)
    c = _b1_seed("seed1", keys, csv, "/vol/b1/smoke/s1", "/tmp/b1s_s1", backbone_rev, 29903, "/tmp/hf_modules_b1s", 17 * 60, tok_dir="/vol/b1/smoke/tok_seed1",
                 pos_dir="/vol/b1/smoke/tok")                                   # addendum 3: seed 1 at seed 0's positions
    s1chk = {}
    for k in keys:
        try:
            with np.load(f"/vol/b1/smoke/tok/{k}.npz") as z0, np.load(f"/vol/b1/smoke/tok_seed1/{k}.npz") as z1:
                s1chk[k] = dict(same_pos=bool(np.array_equal(z0["pos_top"], z1["pos_top"]) and np.array_equal(z0["pos_rand"], z1["pos_rand"])),
                                features_differ=bool(not np.allclose(z0["fine_top"], z1["fine_top"])), shapes_ok=bool(z1["fine_top"].shape == z0["fine_top"].shape
                                and z1["early_top"].shape == z0["early_top"].shape and z1["mid"].shape == z0["mid"].shape), finite=all(bool(np.isfinite(z1[n]).all()) for n in z1.files))
        except Exception as e: s1chk[k] = dict(error=repr(e)[-200:])
    out["seed1_tokens"] = s1chk; out["run_seed1"] = {k: v for k, v in c.items() if k not in ("full_rec", "logits")}
    out["run_workers"] = {k: v for k, v in a.items() if k not in ("full_rec",)}; out["run_workers0"] = {k: v for k, v in b.items() if k not in ("full_rec",)}
    la, lb = a.get("logits", {}), b.get("logits", {})
    out["same_logits_workers_vs_0"] = bool(la and set(la) == set(lb) and all(la[k] == lb[k] for k in la))   # all 6 years
    out["workers_test_real"] = bool(a.get("num_workers", 0) > 0 and b.get("num_workers") == 0)
    fr = {x["key"]: x for x in (a.get("full_rec") or [])}
    out["depth_check"] = {k: dict(depth_real=fr.get(k, {}).get("depth_real"), lz4_depth=P[k]["lz4_shape"][0]) for k in keys}
    out["depth_ok"] = bool(all(v["depth_real"] == min(v["lz4_depth"], 256) for v in out["depth_check"].values()))
    out["meta"] = {k: dict(source=P[k].get("meta_source"), rave_original_spacing=P[k].get("rave_original_spacing"), sitk=P[k].get("sitk_spacing_instance_order")) for k in keys}
    out["meta_ok"] = bool(all(v["source"] == "rave_metadata" for v in out["meta"].values()))
    shapes, vals = {}, {}
    rng = np.random.default_rng(0)
    def cos_matched_vs_shuffled(a, b):                   # live spatial alignment: same position across stages vs shuffled positions
        A = a.reshape(a.shape[0], -1).astype(np.float32); Bm = b.reshape(b.shape[0], -1).astype(np.float32)
        A /= np.linalg.norm(A, axis=0, keepdims=True) + 1e-6; Bm /= np.linalg.norm(Bm, axis=0, keepdims=True) + 1e-6
        return float((A * Bm).sum(0).mean()), float((A * Bm[:, rng.permutation(Bm.shape[1])]).sum(0).mean())
    for k in keys:
        try:
            with np.load(f"/vol/b1/smoke/tok/{k}.npz") as z:
                shapes[k] = {n: list(z[n].shape) for n in z.files}
                finite = all(bool(np.isfinite(z[n]).all()) for n in z.files if n not in ("score_map",)) and not np.isnan(z["score_map"]).any()
                differ = dict(mid_vs_mid_stage0=not np.allclose(z["mid"], z["mid_stage0"]), mid_input_vs_stage0=not np.allclose(z["mid_input"], z["mid_stage0"]),
                              early_vs_fine=not np.allclose(z["early_top"], z["fine_top"]), coarse_stage0_vs_1=not np.allclose(z["coarse_stage0"], z["coarse_stage1"]))
                al = dict(input_vs_stage0=cos_matched_vs_shuffled(z["mid_input"], z["mid_stage0"]), stage0_vs_final=cos_matched_vs_shuffled(z["mid_stage0"], z["mid"]))
                ranges = bool(0 <= z["frac_soft"].min() and z["frac_soft"].max() <= 1 and z["hu_sd"].min() >= 0 and z["frac_ggo"].max() <= 1)
                vals[k] = dict(finite=finite, differ=differ, alignment=al, ranges=ranges,
                               ok=bool(finite and all(differ.values()) and ranges and all(m > s for m, s in al.values())))
        except Exception as e: shapes[k] = dict(error=repr(e)[-200:]); vals[k] = dict(ok=False)
    out["token_shapes"] = shapes; out["token_values"] = vals; out["full_rec"] = a.get("full_rec")
    out["ok"] = bool(a["ok"] and b["ok"] and out["same_logits_workers_vs_0"] and out["workers_test_real"] and out["smoke_keys_out_of_clip_range"] and out["depth_ok"] and out["meta_ok"]
                     and all(s.get("fine_top", [0])[0] == 1024 and s.get("early_top", [0])[0] == 1024 and s.get("fine_rand", [0])[0] == 512
                             and s.get("early_rand", [0])[0] == 512 and s.get("mid_stage0") == s.get("mid") for s in shapes.values())
                     and all(v.get("ok") for v in vals.values()) and c["ok"] and all(all(v.get(x) for x in ("same_pos", "features_differ", "shapes_ok", "finite")) for v in s1chk.values()))
    out["bytes_per_scan"] = {k: os.path.getsize(f"/vol/b1/smoke/tok/{k}.npz") for k in keys if os.path.exists(f"/vol/b1/smoke/tok/{k}.npz")}
    vol.commit(); out["container_min"] = round((time.time() - t0) / 60, 4)
    return out


@app.function(gpu="L4", cpu=8, memory=32 * 1024, timeout=B1_SCORE_TIMEOUT_MIN * 60, retries=0, volumes={"/vol": vol}, secrets=[hf_secret])
def b1_score(backbone_rev: str, list_name: str, chunk: int, nchunk: int):
    """B1 scoring of chunk `chunk` (fixed by the list) of `list_name`: 3 seeds with clipping; seed 0 also saves the B1 tokens (written to
    /tmp, copied to /vol/b1/tokens only when the seed's checks pass); outputs in /vol/b1/hooked/<list>/<seed>/c<chunk>/ as in step 2."""
    import os
    import shutil
    t0 = time.time(); vol.reload()
    with open("/root/s15_hooked_eval.py", "w") as f: f.write(HOOK_WRAPPER)
    R = _rows(list_name); want = sorted(set(R.series_uid + "__" + R.variant)); chunk_all = want[chunk::nchunk]
    keys = [k for k in chunk_all if os.path.exists(f"/vol/b1/prep/{k}.json")]
    out = dict(list=list_name, chunk=chunk, nchunk=nchunk, n_keys=len(keys), n_missing_prep=len(chunk_all) - len(keys), seeds={})
    if not keys or out["n_missing_prep"] > 0.05 * len(chunk_all):     # review: never score a half-prepared chunk
        out["refused"] = "no keys or more than 5% of the chunk not prepared"; out["container_min"] = round((time.time() - t0) / 60, 4); return out
    P = {k: json.load(open(f"/vol/b1/prep/{k}.json")) for k in keys}; csv = f"/tmp/b1_{list_name}_c{chunk}.csv"; _b1_csv(keys, P, csv)
    os.makedirs(f"/vol/b1/hooked/{list_name}", exist_ok=True); _wjson([P[k] for k in keys], f"/vol/b1/hooked/{list_name}/prep_c{chunk}.json"); _commit_retry()
    for i_s, s in enumerate(SEEDS):
        left = B1_SCORE_TIMEOUT_MIN * 60 - (time.time() - t0) - 180
        if left < 300: out["seeds"][s] = dict(skipped="not enough time left"); break
        dst = f"/vol/b1/hooked/{list_name}/{s}/c{chunk}"
        if os.path.exists(f"{dst}/done.json") and json.load(open(f"{dst}/done.json")).get("keys") == keys: out["seeds"][s] = dict(skipped="done for exactly these keys"); continue
        tok = f"/tmp/b1tok_{s}_c{chunk}"                 # addendum 3: every seed saves tokens; seeds 1-2 at seed 0's positions
        tok_vol = "/vol/b1/tokens" if s == "seed0" else f"/vol/b1/tokens_{s}"
        rec = _b1_seed(s, keys, csv, dst, f"/tmp/b1run_{chunk}", backbone_rev, 29700 + chunk * 10 + i_s, f"/tmp/hf_modules_b1_{chunk}", min(25 * 60, left),
                       tok_dir=tok, pos_dir=None if s == "seed0" else "/vol/b1/tokens")
        if rec["ok"]:
            os.makedirs(tok_vol, exist_ok=True)
            for fn in os.listdir(tok): shutil.copy2(f"{tok}/{fn}", f"{tok_vol}/{fn}")
            rec["tokens_copied"] = len(os.listdir(tok)); shutil.rmtree(tok, ignore_errors=True)
        if rec["ok"]: _wjson(dict(n=len(keys), sec=rec["sec"], keys=keys), f"{dst}/done.json")
        rec.pop("full_rec", None); rec.pop("logits", None); _commit_retry(); out["seeds"][s] = rec
        if not rec["ok"]: break
    out["container_min"] = round((time.time() - t0) / 60, 4)
    return out


@app.function(gpu="L4", cpu=8, memory=32 * 1024, timeout=B1_FLIP_TIMEOUT_MIN * 60, retries=0, volumes={"/vol": vol}, secrets=[hf_secret])
def b1_flip(backbone_rev: str, list_name: str):
    """sensitivity S1: the prepared series of this list flagged by the z rule, depth reversed at load (HOOK_FLIP) + clipping, 3 seeds,
    configured loader workers (the patch reaches forked workers, as the clip check showed); the flip is verified per scan by its logit
    differing from the scan's unflipped B1 logit (A2: flipped scans changed by >= 0.30); outputs /vol/b1/flip/<list>/<seed>/test.csv."""
    import glob
    import os
    import numpy as np
    t0 = time.time(); vol.reload()
    with open("/root/s15_hooked_eval.py", "w") as f: f.write(HOOK_WRAPPER)
    P = {}
    for fn in sorted(os.listdir("/vol/b1/prep")):
        if fn.endswith(".json"): P[fn[:-5]] = json.load(open(f"/vol/b1/prep/{fn}"))
    R = _rows(list_name); mine = set(R.series_uid + "__" + R.variant)
    keys = sorted(k for k, p in P.items() if k in mine and p.get("z_rule_flip"))
    out = dict(list=list_name, n_flip=len(keys), seeds={})
    if not keys: return out
    csv = f"/tmp/b1flip_{list_name}.csv"; _b1_csv(keys, P, csv); fj = f"/tmp/b1flip_{list_name}.json"; _wjson([P[k]["lz4_path"] for k in keys], fj)
    for i_s, s in enumerate(SEEDS):
        left = B1_FLIP_TIMEOUT_MIN * 60 - (time.time() - t0) - 120
        if left < 300: out["seeds"][s] = dict(skipped="not enough time left"); break
        dst = f"/vol/b1/flip/{list_name}/{s}"
        if os.path.exists(f"{dst}/done.json") and json.load(open(f"{dst}/done.json")).get("keys") == keys: out["seeds"][s] = dict(skipped="done for exactly these keys"); continue
        rec = _b1_seed(s, keys, csv, dst, f"/tmp/b1flip_{s}", backbone_rev, 29800 + i_s, "/tmp/hf_modules_b1f", min(25 * 60, left), flip_json=fj)
        base = {}
        for f in sorted(glob.glob(f"/vol/b1/hooked/{list_name}/{s}/c*/test.csv")): base.update(_read_survival(f))
        lg = rec.get("logits") or {}; d = [abs(lg[k][0] - base[k][0]) for k in keys if k in lg and k in base]
        rec.update(n_compared=len(d), flip_min_abs_diff=min(d) if d else None, flip_median_abs_diff=float(np.median(d)) if d else None)
        rec["n_unchanged"] = int(sum(x <= 1e-6 for x in d))      # logits are bf16 (step 0.0156 near |logit| 2-4): a real flip can round to the same value
        rec["flip_ok"] = bool(len(d) == len(keys) and rec["n_unchanged"] <= 0.03 * len(keys)); rec["ok"] = bool(rec["ok"] and rec["flip_ok"])
        if rec["ok"]: _wjson(dict(n=len(keys), keys=keys), f"{dst}/done.json")
        rec.pop("logits", None); _commit_retry(); out["seeds"][s] = rec
        if not rec["ok"]: break
    out["container_min"] = round((time.time() - t0) / 60, 4)
    return out


@app.function(cpu=1, memory=2048, timeout=10 * 60, retries=0, volumes={"/vol": vol})
def b1_count(list_name: str):
    import os
    t0 = time.time(); vol.reload(); R = _rows(list_name); want = sorted(set(R.series_uid + "__" + R.variant))
    errs = {k: json.load(open(f"/vol/b1/errors/{k}.json"))["error"][-300:] for k in want if os.path.exists(f"/vol/b1/errors/{k}.json")}
    return dict(list=list_name, n_want=len(want), n_prepared=sum(os.path.exists(f"/vol/b1/prep/{k}.json") for k in want), n_errors=len(errs), errors=errs,
                n_tokens=sum(os.path.exists(f"/vol/b1/tokens/{k}.npz") for k in want), container_min=round((time.time() - t0) / 60, 4))


@app.function(gpu="L4", cpu=8, memory=32 * 1024, timeout=60 * 60, retries=0, volumes={"/vol": vol}, secrets=[hf_secret])
def d1_score(backbone_rev: str):
    """B1 dev check D1 (pilot account, A2 files): the 100 dev pilot scans with the A2 lossless copies clipped to the video range, seeds 0-2;
    outputs /vol/fid/score/V5_lz4_clip/<seed>/test.csv (read by s15_fidelity_analysis.py next to A2's variants)."""
    import os
    t0 = time.time(); vol.reload()
    with open("/root/s15_hooked_eval.py", "w") as f: f.write(HOOK_WRAPPER)
    keys = sorted(k[:-5] for k in os.listdir("/vol/fid/orient") if k.endswith(".json") and os.path.exists(f"/vol/rve/{k[:-5]}/prep.json"))
    P = {k: json.load(open(f"/vol/fid/orient/{k}.json")) for k in keys}; csv = "/tmp/d1.csv"; _b1_csv(keys, P, csv); out = dict(n_keys=len(keys), seeds={})
    for i_s, s in enumerate(SEEDS):
        dst = f"/vol/fid/score/V5_lz4_clip/{s}"
        if os.path.exists(f"{dst}/done.json"): out["seeds"][s] = "done before"; continue
        rec = _b1_seed(s, keys, csv, dst, f"/tmp/d1run_{s}", backbone_rev, 29750 + i_s, "/tmp/hf_modules_d1", SEED_TIMEOUT_S)
        if rec["ok"]: _wjson(dict(n=len(keys)), f"{dst}/done.json")
        rec.pop("logits", None); vol.commit(); out["seeds"][s] = rec
        if not rec["ok"]: break
    out["container_min"] = round((time.time() - t0) / 60, 4)
    return out


# ----------------------------------------------------------------------------------------------------------------- local entrypoint
# ------------------------------------------------------------------ LIDC test (LIDC_PLAN.md, 4 Dec 2026): Sybil-1.5 tokens at LIDC-IDRI nodules
LIDC_TASK, LIDC_ACCOUNT, LIDC_GZ = "s15_lidc", "forghanishayan", "lidc_cloud.csv.gz"
LIDC_CONS_FRAC = 0.5                                     # step 3: consensus = pixels marked by >= half of the group's readers
LIDC_SCORE_TIMEOUT_MIN = 30                             # chunk 0 seed 0: 5.6 min for 442 scans -> 3 seeds about 19 min


def _lidc_rows():
    import pandas as pd
    return pd.read_csv(f"/root/s15/{LIDC_GZ}")


def _lidc_seg(path, want_sop, ct_uid, sop, ipp, RC):
    """step 3's reader (lung_p3/cloud/p3_lidc_modal.py _seg, unchanged): one reader outline {slice index: (R, C) bool}; SOP UID,
    referenced series and frame positions are checked."""
    import numpy as np
    import pydicom
    d = pydicom.dcmread(path)
    if d.SOPInstanceUID != want_sop: raise RuntimeError(f"SEG SOP {d.SOPInstanceUID} != SR reference {want_sop}")
    if d.ReferencedSeriesSequence[0].SeriesInstanceUID != ct_uid: raise RuntimeError("SEG references another CT series")
    if len(d.SegmentSequence) != 1: raise RuntimeError(f"SEG has {len(d.SegmentSequence)} segments")
    arr = d.pixel_array; arr = arr[None] if arr.ndim == 2 else arr
    if tuple(arr.shape[1:]) != tuple(RC): raise RuntimeError(f"SEG frame size {arr.shape[1:]} != CT {RC}")
    if len(d.PerFrameFunctionalGroupsSequence) != arr.shape[0]: raise RuntimeError("SEG frame count mismatch")
    out = {}
    for f, fg in enumerate(d.PerFrameFunctionalGroupsSequence):
        pos = np.array([float(v) for v in fg.PlanePositionSequence[0].ImagePositionPatient])
        if "DerivationImageSequence" in fg and len(fg.DerivationImageSequence) and len(getattr(fg.DerivationImageSequence[0], "SourceImageSequence", [])):
            ref = fg.DerivationImageSequence[0].SourceImageSequence[0].ReferencedSOPInstanceUID
            if ref not in sop: raise RuntimeError("SEG frame references a slice not in the series")
            k = sop[ref]
        else:
            hit = np.where(np.abs(ipp - pos).max(1) <= 0.01)[0]
            if len(hit) != 1: raise RuntimeError(f"SEG frame without reference matches {len(hit)} slices")
            k = int(hit[0])
        if np.abs(pos - ipp[k]).max() > 0.01: raise RuntimeError(f"SEG frame position {pos} != CT slice position {ipp[k]}")
        out[k] = out.get(k, np.zeros(arr.shape[1:], bool)) | (arr[f] > 0)
    return out


def _mask_series_px(files, dst, masks):
    """as _mask_series (fine pilot), with per-pixel masks {SOPInstanceUID: bool (rows, columns)} instead of boxes."""
    import os
    import numpy as np
    import pydicom
    os.makedirs(dst, exist_ok=True); hit = set()
    for p in files:
        ds = pydicom.dcmread(p)
        if ds.file_meta.TransferSyntaxUID.is_compressed: ds.decompress()
        if not ds.file_meta.TransferSyntaxUID.is_little_endian: raise RuntimeError("big-endian pixel data is not handled")
        for tag in ((0x0028, 0x0120), (0x0028, 0x0121)):
            if tag in ds: del ds[tag]
        a = ds.pixel_array; m = masks.get(ds.SOPInstanceUID)
        if m is None: m = np.zeros(a.shape, bool)
        elif m.shape != a.shape: raise RuntimeError(f"mask {m.shape} and image {a.shape} differ")
        else: hit.add(ds.SOPInstanceUID)
        slope = float(getattr(ds, "RescaleSlope", 1) or 1); icpt = float(getattr(ds, "RescaleIntercept", 0) or 0)
        hi, lo = round((1000 - icpt) / slope), round((-1000 - icpt) / slope)
        bits = int(getattr(ds, "BitsStored", a.dtype.itemsize * 8)); signed = int(getattr(ds, "PixelRepresentation", 0)) == 1
        vmin, vmax = (-(2 ** (bits - 1)), 2 ** (bits - 1) - 1) if signed else (0, 2 ** bits - 1)
        if not (vmin <= lo <= vmax and vmin <= hi <= vmax): raise RuntimeError(f"mask values {lo}/{hi} do not fit {bits} bits (signed {signed})")
        ds.PixelData = np.where(m, hi, lo).astype(a.dtype).tobytes()
        if a.dtype.itemsize == 2: ds["PixelData"].VR = "OW"
        ds.save_as(os.path.join(dst, os.path.basename(p)))
    if set(masks) - hit: raise RuntimeError(f"{len(set(masks) - hit)} masked images not found in the series")


def _lidc_prep_one(uid, rows):
    """one LIDC series: download; RAVE (lossless) of the CT; per nodule group the consensus outline -> mask copy -> the same RAVE ->
    voxels in the model's frame; fingerprint of the clipped CT; record written last = done."""
    import os
    import shutil
    import numpy as np
    import pydicom
    import rve
    key = f"{uid}__full"; base = f"/tmp/lidc/{uid}"
    if os.path.exists(f"/vol/lidc/prep/{key}.json"): return dict(key=key, skipped=True)
    shutil.rmtree(base, ignore_errors=True)
    def ld(p):
        t = rve.load_sample(p, use_hardware_acceleration=False); return (t.numpy() if hasattr(t, "numpy") else np.asarray(t)).astype(np.float32)
    try:
        files = _download(rows.iloc[0].ct_url, f"{base}/dicom"); geo = _geometry(files); geo.pop("files_by_position"); o = _orient(files)
        ct = _rave_lz4(f"{base}/dicom", key, f"{base}/lz4"); v = ld(ct)
        if not (v.ndim == 3 and v.shape[0] <= 256 and v.shape[1:] == (256, 256)): raise RuntimeError(f"unexpected RAVE shape {v.shape}")
        H = [pydicom.dcmread(p, stop_before_pixels=True) for p in files]; sop = {}
        for i, h in enumerate(H):
            if h.SOPInstanceUID in sop: raise RuntimeError("duplicate SOP UID in the CT series")
            sop[h.SOPInstanceUID] = i
        ipp = np.array([[float(x) for x in h.ImagePositionPatient] for h in H]); RC = (int(H[0].Rows), int(H[0].Columns)); ps = [float(x) for x in H[0].PixelSpacing]
        groups, vox = [], {}
        for j, (tid, g) in enumerate(rows.groupby("tracking_id", sort=True)):
            n_ann = int(g.n_annotations.iloc[0]); masks = []
            for r in g.itertuples(index=False):
                fs = _download(r.seg_url, f"{base}/seg/{r.seg_series_uid}")
                if len(fs) != 1: raise RuntimeError(f"SEG series {r.seg_series_uid}: {len(fs)} files")
                masks.append(_lidc_seg(fs[0], r.seg_sop_uid, uid, sop, ipp, RC))
            if len(masks) != n_ann: raise RuntimeError(f"{tid}: {len(masks)} outlines, list says {n_ann}")
            cons = {}
            for kk in sorted(set().union(*[m.keys() for m in masks])):
                c = sum(m.get(kk, np.zeros(RC, bool)).astype(np.int16) for m in masks) >= LIDC_CONS_FRAC * n_ann
                if c.any(): cons[kk] = c
            gr = dict(tracking_id=str(tid), n_annotations=n_ann, cons_vox=int(sum(int(c.sum()) for c in cons.values())))
            if cons:
                _mask_series_px(files, f"{base}/m{j}", {H[kk].SOPInstanceUID: c for kk, c in cons.items()})
                mv = ld(_rave_lz4(f"{base}/m{j}", f"{key}_m{j}", f"{base}/lz4m{j}"))
                if mv.shape != v.shape: raise RuntimeError(f"CT {v.shape} and mask {mv.shape} differ")
                m = mv > 0; idx = np.argwhere(m).astype(np.int16); exp = gr["cons_vox"] * ps[0] * ps[1] * geo["spacing_pos"] / 1.25 ** 3
                gr.update(n_vox=int(len(idx)), exp_vox=float(exp), kept_frac=float(len(idx) / exp) if exp > 0 else None,
                          hu_in_mask=float(np.clip(v[m], -1024, 3071).mean()) if len(idx) else None)
                if len(idx): vox[f"vox_{j}"] = idx
                shutil.rmtree(f"{base}/m{j}", ignore_errors=True); shutil.rmtree(f"{base}/lz4m{j}", ignore_errors=True)
            groups.append(gr)
        vc = np.clip(v, -1024, 3071).astype(np.float64)
        rec = dict(key=key, series_uid=uid, patient_id=str(rows.iloc[0].patient_id), lz4_shape=list(v.shape), n_groups=len(groups), groups=groups, pixel_spacing=ps,
                   n_files_series=geo["n_files"], dicom_spacing_pos=geo["spacing_pos"], dicom_spacing_min=geo["spacing_min"], dicom_thickness=geo["thickness"],
                   z_rule_flip=o["z_rule_flip"], lz4_min=float(v.min()), lz4_max=float(v.max()))
        with _COMMIT_LOCK:
            for d in ("/vol/lidc/prep", "/vol/lidc/nod"): os.makedirs(d, exist_ok=True)
            dst = f"/vol/lidc/rve/{key}"; shutil.rmtree(dst, ignore_errors=True); os.makedirs(dst)
            target = os.path.join(dst, os.path.basename(ct.rstrip("/"))); (shutil.copytree if os.path.isdir(ct) else shutil.copy2)(ct, target)
            np.savez(f"/vol/lidc/nod/{key}.tmp.npz", shape=np.array(v.shape), n_groups=np.array(len(groups)), groups=np.array([gr["tracking_id"] for gr in groups]),
                     fp_d=vc.sum((1, 2)), fp_h=vc.sum((0, 2)), fp_w=vc.sum((0, 1)), **vox)
            os.replace(f"/vol/lidc/nod/{key}.tmp.npz", f"/vol/lidc/nod/{key}.npz"); rec["lz4_path"] = target
            _wjson(rec, f"/vol/lidc/prep/{key}.json.tmp"); os.replace(f"/vol/lidc/prep/{key}.json.tmp", f"/vol/lidc/prep/{key}.json")
            if os.path.exists(f"/vol/lidc/errors/{key}.json"): os.remove(f"/vol/lidc/errors/{key}.json")
            _commit_retry()
        return dict(key=key, n_groups=len(groups), n_placed=len(vox))
    except Exception as e:
        with _COMMIT_LOCK:
            os.makedirs("/vol/lidc/errors", exist_ok=True); _wjson(dict(key=key, error=repr(e)[-2000:]), f"/vol/lidc/errors/{key}.json")
            try: vol.commit()
            except Exception: pass
        return dict(key=key, error=repr(e)[-600:])
    finally:
        shutil.rmtree(base, ignore_errors=True)


@app.function(cpu=4, memory=16 * 1024, timeout=45 * 60, retries=0, volumes={"/vol": vol})
def lidc_prep(shard: int, nshard: int, limit_min: float, threads: int = 3):
    from concurrent.futures import ThreadPoolExecutor
    t0 = time.time(); vol.reload(); R = _lidc_rows(); uids = sorted(R.ct_series_uid.unique()); mine = uids[shard::nshard]; stopped = []
    def one(u):
        if (time.time() - t0) / 60 > limit_min: stopped.append(u); return dict(key=u, not_started=True)
        return _lidc_prep_one(u, R[R.ct_series_uid == u])
    with ThreadPoolExecutor(threads) as ex: res = list(ex.map(one, mine))
    return dict(shard=shard, n_uids=len(mine), n_not_started=len(stopped), n_done=sum(1 for r in res if "n_groups" in r), n_skipped=sum(1 for r in res if r.get("skipped")),
                errors={r["key"]: r["error"] for r in res if "error" in r}, container_min=round((time.time() - t0) / 60, 4))


@app.function(gpu="L4", cpu=8, memory=32 * 1024, timeout=40 * 60, retries=0, volumes={"/vol": vol}, secrets=[hf_secret])
def lidc_smoke(backbone_rev: str):
    """3 series (the first 3 by series UID with >= 2 nodule groups): preparation (kept on the volume: the same code as the full run), then
    seed 0 (finder) and seed 1 (seed 0's positions) with the nodule hook into /tmp; returns the checks, timing and per-group mask HU."""
    import os
    import numpy as np
    t0 = time.time(); vol.reload()
    with open("/root/s15_hooked_eval.py", "w") as f: f.write(HOOK_WRAPPER)
    R = _lidc_rows(); ng = R.groupby("ct_series_uid").tracking_id.nunique(); uids = sorted(ng[ng >= 2].index)[:3]; out = dict(uids=uids, prep=[])
    for u in uids:
        t1 = time.time(); r = _lidc_prep_one(u, R[R.ct_series_uid == u]); r["sec"] = round(time.time() - t1, 1); out["prep"].append(r)
    keys = [f"{u}__full" for u in uids if os.path.exists(f"/vol/lidc/prep/{u}__full.json")]
    P = {k: json.load(open(f"/vol/lidc/prep/{k}.json")) for k in keys}; out["groups"] = {k: P[k]["groups"] for k in keys}
    if not keys: return out
    csv = "/tmp/lidc_smoke.csv"; _b1_csv(keys, P, csv)
    for i_s, s in enumerate(("seed0", "seed1")):
        tok = f"/tmp/lidc_smoke_tok_{s}"
        rec = _b1_seed(s, keys, csv, f"/tmp/lidc_smoke_{s}", "/tmp/lidc_smoke_run", backbone_rev, 29900 + i_s, "/tmp/hf_modules_lidc_smoke", 12 * 60,
                       tok_dir=tok, pos_dir=None if s == "seed0" else "/tmp/lidc_smoke_tok_seed0", nod_dir="/vol/lidc/nod")
        nods = {}
        for k in keys:
            if os.path.exists(f"{tok}/{k}.nod.npz"):
                with np.load(f"{tok}/{k}.nod.npz") as z:
                    nods[k] = dict(n_pos=int(len(z["pos_nod"])), n_mid=int(len(z["pos_mid"])) if "pos_mid" in z.files else 0, finite=bool(np.isfinite(z["fine_nod"].astype(np.float32)).all()),
                                   cen={str(g): z[f"cen_{j}"].tolist() for j, g in enumerate(z["groups"]) if f"cen_{j}" in z.files},
                                   rank_best={str(g): int(z["rank_nod"][np.isin(z["pos_nod"], z[f"cells_{j}"])].min()) for j, g in enumerate(z["groups"]) if f"cells_{j}" in z.files} if "rank_nod" in z.files else None,
                                   tok0=z["fine_nod"][0, :4].astype(float).tolist() if len(z["pos_nod"]) else None)
        rec["nod"] = nods; rec.pop("logits", None); out[s] = rec
    out["container_min"] = round((time.time() - t0) / 60, 4)
    return out


@app.function(gpu="L4", cpu=8, memory=32 * 1024, timeout=LIDC_SCORE_TIMEOUT_MIN * 60, retries=0, volumes={"/vol": vol}, secrets=[hf_secret])
def lidc_score(backbone_rev: str, chunk: int, nchunk: int):
    """chunk `chunk` of the prepared LIDC series: 3 seeds as B1 (seed 0 finder, seeds 1-2 at seed 0's positions) with the nodule hook;
    logits in /vol/lidc/hooked/<seed>/c<chunk>/; B1 token files in /vol/lidc/tokens[_seed1|2]; nodule files in /vol/lidc/nodtok/<seed>/."""
    import os
    import shutil
    t0 = time.time(); vol.reload()
    with open("/root/s15_hooked_eval.py", "w") as f: f.write(HOOK_WRAPPER)
    R = _lidc_rows(); want = sorted(f"{u}__full" for u in R.ct_series_uid.unique()); chunk_all = want[chunk::nchunk]
    keys = [k for k in chunk_all if os.path.exists(f"/vol/lidc/prep/{k}.json")]
    out = dict(chunk=chunk, nchunk=nchunk, n_keys=len(keys), n_missing_prep=len(chunk_all) - len(keys), seeds={})
    if not keys or out["n_missing_prep"] > 0.05 * len(chunk_all):
        out["refused"] = "no keys or more than 5% of the chunk not prepared"; out["container_min"] = round((time.time() - t0) / 60, 4); return out
    P = {k: json.load(open(f"/vol/lidc/prep/{k}.json")) for k in keys}; csv = f"/tmp/lidc_c{chunk}.csv"; _b1_csv(keys, P, csv)
    os.makedirs("/vol/lidc/hooked", exist_ok=True); _wjson([P[k] for k in keys], f"/vol/lidc/hooked/prep_c{chunk}.json"); _commit_retry()
    for i_s, s in enumerate(SEEDS):
        left = LIDC_SCORE_TIMEOUT_MIN * 60 - (time.time() - t0) - 180
        if left < 300: out["seeds"][s] = dict(skipped="not enough time left"); break
        dst = f"/vol/lidc/hooked/{s}/c{chunk}"
        if os.path.exists(f"{dst}/done.json") and json.load(open(f"{dst}/done.json")).get("keys") == keys: out["seeds"][s] = dict(skipped="done for exactly these keys"); continue
        tok = f"/tmp/lidctok_{s}_c{chunk}"
        rec = _b1_seed(s, keys, csv, dst, f"/tmp/lidcrun_{chunk}", backbone_rev, 29600 + chunk * 10 + i_s, f"/tmp/hf_modules_lidc_{chunk}", min(25 * 60, left),
                       tok_dir=tok, pos_dir=None if s == "seed0" else "/vol/lidc/tokens", nod_dir="/vol/lidc/nod")
        if rec["ok"]:
            tv = "/vol/lidc/tokens" if s == "seed0" else f"/vol/lidc/tokens_{s}"; nv = f"/vol/lidc/nodtok/{s}"
            os.makedirs(tv, exist_ok=True); os.makedirs(nv, exist_ok=True)
            for fn in os.listdir(tok): shutil.copy2(f"{tok}/{fn}", f"{nv if fn.endswith('.nod.npz') else tv}/{fn}")
            rec["files_copied"] = len(os.listdir(tok)); shutil.rmtree(tok, ignore_errors=True)
            _wjson(dict(n=len(keys), sec=rec["sec"], keys=keys), f"{dst}/done.json")
        rec.pop("full_rec", None); rec.pop("logits", None); _commit_retry(); out["seeds"][s] = rec
        if not rec["ok"]: break
    out["container_min"] = round((time.time() - t0) / 60, 4)
    return out


@app.function(cpu=1, memory=2048, timeout=10 * 60, retries=0, volumes={"/vol": vol})
def lidc_count():
    import os
    vol.reload(); ds = ("prep", "errors", "nod", "tokens", "tokens_seed1", "tokens_seed2", "nodtok/seed0", "nodtok/seed1", "nodtok/seed2")
    c = {d: len(os.listdir(f"/vol/lidc/{d}")) if os.path.isdir(f"/vol/lidc/{d}") else 0 for d in ds}; errs = {}
    if os.path.isdir("/vol/lidc/errors"):
        for fn in sorted(os.listdir("/vol/lidc/errors"))[:30]: errs[fn] = json.load(open(f"/vol/lidc/errors/{fn}")).get("error", "")[-300:]
    return dict(counts=c, errors=errs)


def _check_gz(list_name, gz=None):
    import gzip
    import hashlib
    gz = gz or LISTS[list_name][0]; csv = (HERE.parent / "results" / "s15" / gz[:-3]).read_bytes().replace(b"\r\n", b"\n")
    if gzip.decompress((HERE.parent / "results" / "s15" / gz).read_bytes()) != csv: raise SystemExit(f"REFUSED: {gz} does not hold the bytes of {gz[:-3]}")
    return hashlib.sha256(csv).hexdigest()


@app.local_entrypoint()
def main(step: str = "smoke", nshard: int = 4, limit_min: float = 35.0, backbone_rev: str = "", list_name: str = "pilot",
         threads: int = 1, nchunk: int = 4, chunk_ids: str = ""):
    """pilot steps (smoke, prep, score, hooked, diag, count) as before; test lists (TEST_PLAN.md): --list-name test_A on armanfo,
    test_B on forghanishayan, booked to task sybil15_test: smoke, prep (--nshard <= 8 --threads 3), score_test (--nchunk <= 4)."""
    sys.path.insert(0, str(L2_CLOUD)); import launch as LN
    profile = LN.client_profile()
    if step.startswith("lidc_"):   # LIDC test (LIDC_PLAN.md, 4 Dec): own account, list and task
        if profile != LIDC_ACCOUNT: raise SystemExit(f"REFUSED: LIDC steps run on {LIDC_ACCOUNT} only (got {profile})")
        print("lidc list sha256 (LF bytes):", _check_gz("lidc", LIDC_GZ))
        if step in ("lidc_smoke", "lidc_score") and backbone_rev != HF_PINNED[HF_BACKBONE]: raise SystemExit(f"REFUSED: --backbone-rev must be the pinned {HF_PINNED[HF_BACKBONE]}")
        if step == "lidc_smoke":
            LN.launch(lidc_smoke, LIDC_TASK, APP, "s15_lidc_smoke", 40, "L4", 8, 32, args=(backbone_rev,), result_name="s15_lidc_smoke", profile=profile)
        elif step == "lidc_prep":
            assert 1 <= nshard <= 8 and 0 < limit_min <= 35 and 1 <= threads <= 3
            LN.launch_many(lidc_prep, [(s, nshard, limit_min, threads) for s in range(nshard)], LIDC_TASK, APP, "s15_lidc_prep", 45, None, 4, 16,
                           result_name="s15_lidc_prep", profile=profile)
        elif step == "lidc_score":
            assert 1 <= nchunk <= 4
            ids = [int(x) for x in chunk_ids.split(",")] if chunk_ids else list(range(nchunk))
            assert ids and all(0 <= c < nchunk for c in ids) and len(set(ids)) == len(ids)
            LN.launch_many(lidc_score, [(backbone_rev, c, nchunk) for c in ids], LIDC_TASK, APP, "s15_lidc_score", LIDC_SCORE_TIMEOUT_MIN, "L4", 8, 32,
                           result_name="s15_lidc_score", profile=profile)
        elif step == "lidc_count":
            LN.launch(lidc_count, LIDC_TASK, APP, "s15_lidc_count", 10, None, 1, 2, result_name="s15_lidc_count", profile=profile)
        else:
            raise SystemExit(f"unknown step {step}")
        return
    if list_name not in LISTS: raise SystemExit(f"REFUSED: unknown list {list_name}")
    want_profile = B1_ACCOUNT[list_name] if (step.startswith("b1_") and list_name in B1_ACCOUNT) else LISTS[list_name][1]
    if profile != want_profile: raise SystemExit(f"REFUSED: list {list_name} (step {step}) runs on {want_profile} only (got {profile})")
    task = LISTS[list_name][2]
    for ln in LISTS: print(f"{ln} list sha256 (LF bytes):", _check_gz(ln))
    def need_rev():
        if backbone_rev != HF_PINNED[HF_BACKBONE]: raise SystemExit(f"REFUSED: --backbone-rev must be the pinned {HF_PINNED[HF_BACKBONE]}")
    if step in ("score", "hooked", "diag") and list_name != "pilot": raise SystemExit(f"REFUSED: step {step} is for the pilot list only")
    if step == "smoke":
        LN.launch(smoke, task, APP, f"s15_smoke_{list_name}", SMOKE_TIMEOUT_MIN, "L4", 4, 32, args=(list_name,), result_name=f"s15_smoke_{list_name}", profile=profile)
    elif step == "prep":   # pilot: one series took <= 36 s; the soft stop at <= 35 min leaves >= 10 min before the 45-min limit
        assert 1 <= nshard <= 8 and 0 < limit_min <= 35 and 1 <= threads <= 3
        LN.launch_many(prep, [(s, nshard, limit_min, list_name, threads) for s in range(nshard)], task, APP, f"s15_prep_{list_name}", 45, None, 4, 16,
                       result_name=f"s15_prep_{list_name}", profile=profile)
    elif step == "score_test":
        need_rev(); assert list_name != "pilot" and 1 <= nchunk <= 4
        LN.launch_many(score_test, [(backbone_rev, list_name, c, nchunk) for c in range(nchunk)], task, APP, f"s15_score_{list_name}",
                       TEST_TIMEOUT_MIN, "L4", 8, 32, result_name=f"s15_score_{list_name}", profile=profile)
    elif step == "score":
        need_rev(); LN.launch(score, task, APP, "s15_score", SCORE_TIMEOUT_MIN, "L4", 8, 32, args=(backbone_rev,), result_name="s15_score", profile=profile)
    elif step == "hooked":
        need_rev(); LN.launch(hooked, task, APP, "s15_hooked", 50, "L4", 8, 32, args=(backbone_rev,), result_name="s15_hooked", profile=profile)
    elif step == "diag":
        LN.launch(diag, task, APP, "s15_diag", 15, None, 2, 8, result_name="s15_diag", profile=profile)
    elif step == "count":
        LN.launch(count, task, APP, f"s15_count_{list_name}", 10, None, 1, 2, args=(list_name,), result_name=f"s15_count_{list_name}", profile=profile)
    elif step == "fid_prep":   # A2 (3 Dec): dev pilot only, own task budget
        assert list_name == "pilot" and 1 <= nshard <= 4 and 0 < limit_min <= 35
        LN.launch_many(fid_prep, [(s, nshard, limit_min) for s in range(nshard)], FID_TASK, APP, "s15_fid_prep", 45, None, 4, 16,
                       result_name="s15_fid_prep", profile=profile)
    elif step == "fid_score":
        need_rev(); assert list_name == "pilot"
        LN.launch(fid_score, FID_TASK, APP, "s15_fid_score", 60, "L4", 8, 32, args=(backbone_rev,), result_name="s15_fid_score", profile=profile)
    elif step == "fine_smoke":   # fine-map pilot (FINE_PILOT_PLAN.md, 3 Dec): dev only, own task budget
        need_rev(); assert list_name == "fine" and task == FINE_TASK
        LN.launch(fine_smoke, FINE_TASK, APP, "s15_fine_smoke", 40, "L4", 8, 32, args=(backbone_rev,), result_name="s15_fine_smoke", profile=profile)
    elif step == "fine_prep":
        assert list_name == "fine" and task == FINE_TASK and 1 <= nshard <= 4 and 0 < limit_min <= 35
        LN.launch_many(fine_prep, [(s, nshard, limit_min) for s in range(nshard)], FINE_TASK, APP, "s15_fine_prep", 45, None, 4, 16,
                       result_name="s15_fine_prep", profile=profile)
    elif step == "fine_score":
        need_rev(); assert list_name == "fine" and task == FINE_TASK and 1 <= nchunk <= 4
        LN.launch(fine_score, FINE_TASK, APP, "s15_fine_score", 60, "L4", 8, 32, args=(backbone_rev, nchunk), result_name="s15_fine_score", profile=profile)
    elif step == "fine_count":
        assert list_name == "fine"
        LN.launch(fine_count, FINE_TASK, APP, "s15_fine_count", 10, None, 1, 2, result_name="s15_fine_count", profile=profile)
    elif step == "d1_score":     # B1 dev check D1 (TEST_PLAN.md A2), pilot account, booked to the A2 fidelity task
        need_rev(); assert list_name == "pilot"
        LN.launch(d1_score, FID_TASK, APP, "s15_d1_score", 60, "L4", 8, 32, args=(backbone_rev,), result_name="s15_d1_score", profile=profile)
    elif step in ("b1_smoke", "b1_prep", "b1_score", "b1_flip", "b1_count"):   # B1 (TEST_PLAN.md amendment A2), test halves only
        assert list_name in B1_LISTS
        if step == "b1_smoke":
            need_rev(); LN.launch(b1_smoke, B1_TASK, APP, f"s15_b1_smoke_{list_name}", 45, "L4", 8, 32, args=(backbone_rev, list_name), result_name=f"s15_b1_smoke_{list_name}", profile=profile)
        elif step == "b1_prep":
            assert 1 <= nshard <= 8 and 0 < limit_min <= 35 and 1 <= threads <= 3
            LN.launch_many(b1_prep, [(s, nshard, limit_min, list_name, threads) for s in range(nshard)], B1_TASK, APP, f"s15_b1_prep_{list_name}", 45, None, 4, 16,
                           result_name=f"s15_b1_prep_{list_name}", profile=profile)
        elif step == "b1_score":
            need_rev(); assert 1 <= nchunk <= 8
            ids = [int(x) for x in chunk_ids.split(",")] if chunk_ids else list(range(nchunk))   # same chunks (fixed by nchunk); launched in groups
            assert ids and all(0 <= c < nchunk for c in ids) and len(set(ids)) == len(ids)
            LN.launch_many(b1_score, [(backbone_rev, list_name, c, nchunk) for c in ids], B1_TASK, APP, f"s15_b1_score_{list_name}", B1_SCORE_TIMEOUT_MIN, "L4", 8, 32,
                           result_name=f"s15_b1_score_{list_name}", profile=profile)
        elif step == "b1_flip":
            need_rev(); LN.launch(b1_flip, B1_TASK, APP, f"s15_b1_flip_{list_name}", B1_FLIP_TIMEOUT_MIN, "L4", 8, 32, args=(backbone_rev, list_name), result_name=f"s15_b1_flip_{list_name}", profile=profile)
        else:
            LN.launch(b1_count, B1_TASK, APP, f"s15_b1_count_{list_name}", 10, None, 1, 2, args=(list_name,), result_name=f"s15_b1_count_{list_name}", profile=profile)
    else:
        raise SystemExit(f"unknown step {step}")