"""Step 3 (imgsae/exploratory/lung_p3/STEP3_PLAN.md): Sybil v1 inner layers at LIDC-IDRI nodules, with a Kinetics-400 r3d_18 control.
Task p3_lidc_probes, app imgsae-p3, volume imgsae-p3, account forghanishayan only.
Per CT series of p3_cloud_list.csv.gz (no rating in it): download CT + the reader outlines (DICOM SEG); Sybil's own input built exactly as
the L2 job (per-slice loading = Sybil's loader, torchio resample + crop/pad; checked equal to Serie.get_volume() in the smoke) with the
z voxel size = the true slice spacing ("z-fixed"); each nodule group's consensus mask (voxels outlined by >= 50% of its annotations) is
pushed through the SAME steps (per-slice cv2 INTER_LINEAR resize, the same torchio Resample and CropOrPad) as a fractional map; its mass
per token cell gives the weights of the coverage-weighted token at layer3 (50x32x32) and layer4 (25x16x16) of the 5 Sybil members and of
r3d_18 (Kinetics-400, Sybil's initialisation) on the same input. Also: HU statistics in the original-resolution consensus mask, position,
distance to a crude lung boundary; Sybil logits; 20 lung tokens per scan (layer4) for later work.
usage (from D:\\Shayan, miniconda python, PYTHONUTF8=1, MODAL_PROFILE=forghanishayan, always --detach):
  modal run --detach --profile forghanishayan imgsae/exploratory/lung_p3/cloud/p3_lidc_modal.py --step smoke
  ... --step run --nshard 4 --limit-min 50
  ... --step count
Outputs: /vol/p3/feat/<uid>.npz + <uid>.json (json written last = done); /vol/p3/errors/<uid>.json; /vol/p3/run_info/smoke.json,
/vol/p3/smoke_png/*.png.
"""
import json
import sys
import time
from pathlib import Path

import modal

TASK, APP, VOL, PROFILE = "p3_lidc_probes", "imgsae-p3", "imgsae-p3", "forghanishayan"
CPU, MEM_GIB = 4, 32
SYBIL_COMMIT = "d9fc81b93c1c6239a570c1c570c1f2a2e6266a4a"
DEMO_URL = "https://www.dropbox.com/scl/fi/covbvo6f547kak4em3cjd/sybil_example.zip?rlkey=7a13nhlc9uwga9x7pmtk1cf1c&dl=1"
DEMO_REF = [0.021628819563619374, 0.03857256315036462, 0.07191945816622261, 0.07926975188037134, 0.09584583525781108, 0.13568094038444453]
SMOKE_UIDS = ("1.3.6.1.4.1.14519.5.2.1.6279.6001.955688628308192728558382581802",   # 23 nodule groups, pixel 0.64 mm (padded in-plane)
              "1.3.6.1.4.1.14519.5.2.1.6279.6001.449780571702869645673186059985",   # pixel 0.98 mm (Sybil crops the in-plane edges)
              "1.3.6.1.4.1.14519.5.2.1.6279.6001.244995725416880806339898556632")   # z-fixed length 256 > 200 (Sybil cuts in z)
N_LUNG_TOK, CONS_FRAC, KEPT_MIN = 20, 0.5, 0.5
LOCAL = modal.is_local()
HERE = Path(__file__).resolve().parent if LOCAL else Path("/root/p3")
P3 = HERE.parent if LOCAL else Path("/root/p3")
REMOTE = "/root/p3"
LIST = "p3_cloud_list.csv.gz"

image = (modal.Image.debian_slim(python_version="3.10")                                       # the L2 image (same pinned versions)
         .apt_install("git", "unzip", "wget", "libgl1", "libglib2.0-0")
         .pip_install("torch==1.13.1", "torchvision==0.14.1", "numpy==1.24.1", "imageio==2.34.1", "opencv-python==4.5.4.60", "opencv-python-headless==4.5.4.60",
                      "pillow>=10.2.0", "pydicom==2.3.0", "pylibjpeg[all]==2.0.0", "torchio==0.18.74", "tqdm==4.62.3", "idc-index", "pandas", "importlib-metadata", "scipy")
         .pip_install(f"git+https://github.com/reginabarzilaygroup/Sybil.git@{SYBIL_COMMIT}", extra_options="--no-deps")
         .run_commands("python -c \"from sybil import Sybil; Sybil('sybil_ensemble')\"")   # checkpoints + r3d_18 Kinetics weights at build time
         .env({"PYTHONUNBUFFERED": "1"})
         .add_local_file(P3 / "results" / LIST, f"{REMOTE}/{LIST}"))
app = modal.App(APP, image=image)
vol = modal.Volume.from_name(VOL, create_if_missing=True)


# ------------------------------------------------------------------ helpers (container side)
def _sha256(p):
    import hashlib
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 24), b""): h.update(b)
    return h.hexdigest()


def _rows():
    import pandas as pd
    return pd.read_csv(f"{REMOTE}/{LIST}")


def _series_list():
    return sorted(_rows().ct_series_uid.unique())


def _slices(s):
    """Sybil's own per-slice loading (window, 8-bit, resize to 256, normalise), as in Serie.get_volume; returns (C, T, H, W). (L2 job)"""
    import torch
    dicts = [s._loader.get_image(p) for p in s._meta.paths]
    return torch.cat([d["input"].unsqueeze(0) for d in dicts], dim=0).permute(1, 0, 2, 3)


def _vs(s, z_spacing=None):
    vs = s._meta.voxel_spacing.clone()
    if z_spacing is not None: vs[2] = float(z_spacing)
    return vs


def _volume(s, x2d, z_spacing=None):
    """Serie.get_volume from the loaded slices; z_spacing replaces the z voxel size (Sybil uses SliceThickness). (L2 job)"""
    import torch
    import torchio as tio
    img = tio.ScalarImage(affine=torch.diag(_vs(s, z_spacing)), tensor=x2d.permute(0, 2, 3, 1))
    img = s.resample_transform(img)
    shp = [int(v) for v in img.shape]
    img = s.padding_transform(img)
    return img.data.permute(0, 3, 1, 2).unsqueeze(0), shp


def _to_grid(s, z_spacing, slices, T, R, C):
    """a mask given per original slice ({slice index: (R, C) float}) through Sybil's geometry: per-slice cv2 INTER_LINEAR resize to
    256 x 256 (as Sybil's loader resizes the image), the same torchio Resample and CropOrPad. Returns ((200, 256, 256) float tensor,
    mass after resample, mass after crop/pad)."""
    import cv2
    import numpy as np
    import torch
    import torchio as tio
    t = torch.zeros((1, T, 256, 256), dtype=torch.float32)
    for k, m in slices.items():
        t[0, k] = torch.from_numpy(cv2.resize(np.ascontiguousarray(m, dtype=np.float32), dsize=(256, 256), interpolation=cv2.INTER_LINEAR))
    img = tio.ScalarImage(affine=torch.diag(_vs(s, z_spacing)), tensor=t.permute(0, 2, 3, 1))
    img = s.resample_transform(img); m_res = float(img.data.sum())
    img = s.padding_transform(img); out = img.data.permute(0, 3, 1, 2)[0]
    return out, m_res, float(out.sum())


def _download(s5, url, d, timeout=180):
    import glob
    import os
    import subprocess
    os.makedirs(d, exist_ok=True)
    r = subprocess.run([s5, "--no-sign-request", "--endpoint-url", "https://s3.amazonaws.com", "cp", url, d + "/"], capture_output=True, text=True, timeout=timeout)
    if r.returncode: raise RuntimeError(f"s5cmd rc={r.returncode}: {r.stderr[-300:]}")
    return sorted(p for p in glob.glob(os.path.join(d, "**", "*"), recursive=True) if os.path.isfile(p))


def _s5():
    import shutil
    p = shutil.which("s5cmd")
    if p: return p
    from idc_index import IDCClient
    return IDCClient().s5cmdPath


def _read_ct(s):
    """HU volume (T, R, C) int16 in Sybil's slice order, SOP UID -> slice index, ImagePositionPatient per slice, acquisition tags (middle slice)."""
    import numpy as np
    import pydicom
    hu, ipp, sop = [], [], {}
    for i, p in enumerate(s._meta.paths):
        d = pydicom.dcmread(p)
        a = d.pixel_array.astype(np.float32) * float(getattr(d, "RescaleSlope", 1)) + float(getattr(d, "RescaleIntercept", 0))
        hu.append(np.clip(np.round(a), -32768, 32767).astype(np.int16)); ipp.append([float(v) for v in d.ImagePositionPatient])
        if d.SOPInstanceUID in sop: raise RuntimeError("duplicate SOP UID in the CT series")
        sop[d.SOPInstanceUID] = i
    if len({a.shape for a in hu}) != 1: raise RuntimeError("slices of different sizes")
    m = pydicom.dcmread(s._meta.paths[len(s._meta.paths) // 2], stop_before_pixels=True)
    tags = {k: (str(getattr(m, k)) if getattr(m, k, None) is not None else None) for k in
            ("Manufacturer", "ManufacturerModelName", "ConvolutionKernel", "SliceThickness", "KVP", "ReconstructionDiameter", "ImageOrientationPatient")}
    return np.stack(hu), sop, np.array(ipp), tags


def _seg(path, want_sop, ct_uid, sop, ipp, RC):
    """one reader outline: {slice index: (R, C) bool}; SOP UID, referenced series and frame positions are checked."""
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
        else:                                                   # no slice reference: the CT slice at the same position
            hit = np.where(np.abs(ipp - pos).max(1) <= 0.01)[0]
            if len(hit) != 1: raise RuntimeError(f"SEG frame without reference matches {len(hit)} slices")
            k = int(hit[0])
        if np.abs(pos - ipp[k]).max() > 0.01: raise RuntimeError(f"SEG frame position {pos} != CT slice position {ipp[k]}")
        out[k] = out.get(k, np.zeros(arr.shape[1:], bool)) | (arr[f] > 0)
    return out


def _lung(hu, ps, dz):
    """crude lung mask at half in-plane resolution: air (< -400 HU) not connected to the in-plane border, components >= 10% of the largest,
    holes filled per axial slice; Euclidean distance (mm) to the nearest voxel outside it."""
    import numpy as np
    from scipy import ndimage as ndi
    h = hu[:, ::2, ::2]; air = h < -400
    lab, n = ndi.label(air)
    if n == 0: return None, None
    border = np.unique(np.concatenate([lab[:, 0, :].ravel(), lab[:, -1, :].ravel(), lab[:, :, 0].ravel(), lab[:, :, -1].ravel()]))
    sizes = np.bincount(lab.ravel()); sizes[0] = 0; sizes[border] = 0
    if sizes.max() == 0: return None, None
    keep = np.where(sizes >= 0.1 * sizes.max())[0]
    lung = np.isin(lab, keep)
    lung = np.stack([ndi.binary_fill_holes(sl) for sl in lung])
    dist = ndi.distance_transform_edt(lung, sampling=(dz, 2 * ps[0], 2 * ps[1]))
    return lung, dist


def _prepare(uid, rows, d, s5, verify=False, png=False):
    """CPU part (prefetch thread): download, volumes, masks, mapped weights, HU features."""
    import hashlib
    import os

    import numpy as np
    import pydicom
    import torch
    import torch.nn.functional as F
    from sybil import Serie
    t0 = time.time(); allf = _download(s5, rows.iloc[0].ct_url, os.path.join(d, "ct")); t1 = time.time()
    paths = []
    for p in allf:
        try: pydicom.dcmread(p, stop_before_pixels=True); paths.append(p)
        except Exception: pass
    s = Serie(paths, file_type="dicom")
    pos = np.array(s._meta.slice_positions, float); dz_all = np.abs(np.diff(pos))
    thick = float(s._meta.thickness); spacing = float(np.median(dz_all)) if len(dz_all) else float("nan")
    if not spacing > 0: raise RuntimeError(f"true slice spacing {spacing}")
    geo = dict(n_files=len(allf), n_images=len(paths), thickness=thick, true_spacing=spacing, ratio=spacing / thick if thick else None,
               n_zero_steps=int((dz_all < 1e-3).sum()), spacing_min=float(dz_all.min()), spacing_max=float(dz_all.max()),
               pixel_spacing=[float(v) for v in s._meta.pixel_spacing])
    hu, sop, ipp, geo["tags"] = _read_ct(s); T, R, C = hu.shape; ps = geo["pixel_spacing"]; geo["matrix"] = [R, C]
    x2d = _slices(s); v, shp = _volume(s, x2d, z_spacing=spacing); geo["resampled_shape"] = shp
    ver = bool(torch.equal(_volume(s, x2d)[0], s.get_volume())) if verify else None
    t2 = time.time()
    # reader outlines -> nodule groups
    nod, union = [], {}
    for tid, g in rows.groupby("tracking_id", sort=True):
        masks = []
        for r in g.itertuples(index=False):
            fs = _download(s5, r.seg_url, os.path.join(d, "seg", r.seg_series_uid), timeout=60)
            if len(fs) != 1: raise RuntimeError(f"SEG series {r.seg_series_uid}: {len(fs)} files")
            masks.append(_seg(fs[0], r.seg_sop_uid, uid, sop, ipp, (R, C)))
        n_ann = int(g.n_annotations.iloc[0])
        if len(masks) != n_ann: raise RuntimeError(f"{tid}: {len(masks)} outlines, list says {n_ann}")
        ks = sorted(set().union(*[m.keys() for m in masks])); cons = {}
        for k in ks:
            cnt = sum(m.get(k, np.zeros((R, C), bool)).astype(np.int16) for m in masks)
            c = cnt >= CONS_FRAC * n_ann
            if c.any(): cons[k] = c
            union[k] = union.get(k, np.zeros((R, C), bool)) | (cnt > 0)
        nod.append(dict(tracking_id=tid, n_annotations=n_ann, cons=cons))
    # lung mask, distance, HU features
    lung, dist = _lung(hu, ps, spacing)
    lz = np.where(lung.any(axis=(1, 2)))[0] if lung is not None else np.array([], int)
    feats, W4, W3 = [], [], []
    for n in nod:
        cons = n.pop("cons"); f = dict(tracking_id=n["tracking_id"], n_annotations=n["n_annotations"])
        if not cons: f.update(error="empty consensus mask"); feats.append(f); W4.append(None); W3.append(None); continue
        idx = np.array([(k, r_, c_) for k, m in cons.items() for r_, c_ in zip(*np.nonzero(m))])
        vals = hu[idx[:, 0], idx[:, 1], idx[:, 2]].astype(np.float32)
        cz, cr, cc = idx.mean(0)
        f.update(cons_vox=int(len(idx)), cons_vol_mm3=float(len(idx) * ps[0] * ps[1] * spacing), hu_mean=float(vals.mean()), hu_std=float(vals.std()),
                 hu_p10=float(np.percentile(vals, 10)), hu_p90=float(np.percentile(vals, 90)), hu_p95=float(np.percentile(vals, 95)),
                 hu_p99=float(np.percentile(vals, 99)), hu_max=float(vals.max()), centroid_vox=[float(cz), float(cr), float(cc)],
                 centroid_z_mm=float(np.interp(cz, np.arange(T), ipp[:, 2])))
        if len(lz):
            ztop, zbot = ipp[lz, 2].max(), ipp[lz, 2].min()
            f["rel_z_from_top"] = float((ztop - f["centroid_z_mm"]) / (ztop - zbot)) if ztop > zbot else None
            iz, ir, ic = int(round(cz)), min(int(round(cr / 2)), dist.shape[1] - 1), min(int(round(cc / 2)), dist.shape[2] - 1)
            f["dist_lung_boundary_mm"] = float(dist[iz, ir, ic]); f["centroid_in_lung"] = bool(lung[iz, ir, ic])
        g3, m_res, m_kept = _to_grid(s, spacing, {k: m.astype(np.float32) for k, m in cons.items()}, T, R, C)
        f.update(kept_frac=m_kept / m_res if m_res > 0 else 0.0, input_mean_in_mask=float((v[0, 0, :, :, :] * g3).sum() / max(m_kept, 1e-9)))
        if f["kept_frac"] < KEPT_MIN or m_kept <= 0: f["excluded"] = f"kept_frac {f['kept_frac']:.3f} < {KEPT_MIN}"; feats.append(f); W4.append(None); W3.append(None); continue
        w4 = F.avg_pool3d(g3[None, None], (8, 16, 16)).flatten(); w3 = F.avg_pool3d(g3[None, None], (4, 8, 8)).flatten()
        w4, w3 = w4 / w4.sum(), w3 / w3.sum()
        f.update(n_cells4=int((w4 > 0).sum()), n_cells3=int((w3 > 0).sum()), maxw4=float(w4.max()), maxw3=float(w3.max()))
        if png: f["_g3"] = g3; oz = int(round(cz)); f["_orig"] = (oz, cons.get(oz))
        feats.append(f); W4.append(w4); W3.append(w3)
    # lung tokens (layer4 cells >= 90% lung, no outline of any reader), fixed by the series UID
    lung_idx = np.array([], int)
    if lung is not None:
        gl, _, _ = _to_grid(s, spacing, {k: lung[k].astype(np.float32) for k in range(T)}, T, R, C)   # half-res slices; resized to 256 as all
        gu, _, _ = _to_grid(s, spacing, {k: m.astype(np.float32) for k, m in union.items()}, T, R, C)
        fl = F.avg_pool3d(gl[None, None], (8, 16, 16)).flatten(); fu = F.avg_pool3d(gu[None, None], (8, 16, 16)).flatten()
        cand = np.where(((fl >= 0.9) & (fu == 0)).numpy())[0]
        rng = np.random.default_rng(int(hashlib.md5(uid.encode()).hexdigest()[:8], 16))
        lung_idx = np.sort(rng.choice(cand, min(N_LUNG_TOK, len(cand)), replace=False)) if len(cand) else lung_idx
        geo["lung_ml"] = float(lung.sum() * 4 * ps[0] * ps[1] * spacing / 1000); geo["n_lung_cells4"] = int(len(cand))
    pngs = {}
    if png:
        import cv2
        for f in feats:
            if "_g3" not in f: continue
            g3 = f.pop("_g3"); kz = int(g3.sum(dim=(1, 2)).argmax()); a = v[0, 0, kz].numpy(); a = (a - a.min()) / max(a.max() - a.min(), 1e-6) * 255
            im = cv2.cvtColor(a.astype(np.uint8), cv2.COLOR_GRAY2BGR); cnt, _ = cv2.findContours((g3[kz].numpy() > 0.25).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
            cv2.drawContours(im, cnt, -1, (0, 0, 255), 1); pngs[f"{uid[-12:]}_{f['tracking_id'].replace(' ', '')}_sybil.png"] = cv2.imencode(".png", im)[1].tobytes()
            oz, cm = f.pop("_orig"); b = np.clip((hu[oz].astype(np.float32) + 1000) / 1400 * 255, 0, 255).astype(np.uint8)
            im2 = cv2.cvtColor(b, cv2.COLOR_GRAY2BGR)
            if cm is not None:
                cnt2, _ = cv2.findContours(cm.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE); cv2.drawContours(im2, cnt2, -1, (0, 0, 255), 1)
            pngs[f"{uid[-12:]}_{f['tracking_id'].replace(' ', '')}_orig.png"] = cv2.imencode(".png", im2)[1].tobytes()
    for f in feats: f.pop("_g3", None); f.pop("_orig", None)
    sec = dict(download=t1 - t0, load_volumes=t2 - t1, masks_features=time.time() - t2)
    return dict(v=v, geo=geo, feats=feats, W4=W4, W3=W3, lung_idx=lung_idx, sec=sec, verify_equal=ver, pngs=pngs)


_CAP = {}


def _models():
    """Sybil ensemble (5 members) + r3d_18 with Kinetics-400 weights (Sybil's initialisation), both without avgpool/fc; hooks on layer3/4.
    *_c tokens = the highest-weight cell of the nodule (argmax of the mask weights), not a geometric centroid."""
    import torch
    import torchvision
    from sybil import Sybil
    sy = Sybil("sybil_ensemble", device="cuda")
    for i, net in enumerate(sy.ensemble):
        net.eval()
        net.image_encoder[3].register_forward_hook(lambda m, inp, out, i=i: _CAP.setdefault(i, {}).update(l3=out.detach()))
        net.image_encoder[4].register_forward_hook(lambda m, inp, out, i=i: _CAP.setdefault(i, {}).update(l4=out.detach()))
        net.pool.hidden_fc.register_forward_hook(lambda m, inp, out, i=i: _CAP.setdefault(i, {}).update(pooled=inp[0].detach().clone()))
    k = torchvision.models.video.r3d_18(pretrained=True); kin = torch.nn.Sequential(*list(k.children())[:-2]).cuda().eval()
    return sy, kin


def _forward(sy, kin, P):
    """GPU part: logits, pooled, weighted / centroid tokens at nodules, lung tokens."""
    import numpy as np
    import torch
    ok = [i for i, w in enumerate(P["W4"]) if w is not None]
    W4 = torch.stack([P["W4"][i] for i in ok]).cuda() if ok else None; W3 = torch.stack([P["W3"][i] for i in ok]).cuda() if ok else None
    li = torch.as_tensor(P["lung_idx"], dtype=torch.long).cuda()
    out = {k: [] for k in ("logit", "pooled", "s_l4", "s_l3", "s_l4c", "s_l3c", "lung_s")}

    def take(l4, l3):
        t4 = l4[0].flatten(1).T.float(); t3 = l3[0].flatten(1).T.float()            # (6400, 512), (51200, 256)
        if W4 is None: return (np.zeros((0, 512), np.float32),) * 2 + (np.zeros((0, 256), np.float32),) * 2, t4[li].cpu().numpy()
        r = (W4 @ t4, t4[W4.argmax(1)], W3 @ t3, t3[W3.argmax(1)])
        return tuple(x.cpu().numpy() for x in r), t4[li].cpu().numpy()          # lung tokens in float32 (review: no fp16 overflow)
    with torch.no_grad():
        x = P["v"].cuda()
        for i, net in enumerate(sy.ensemble):
            o = net(x); c = _CAP.pop(i)                                       # review: free this member's maps before the next
            (a4, a4c, a3, a3c), lt = take(c["l4"], c["l3"])
            out["logit"].append(o["logit"][0].float().cpu().numpy()); out["pooled"].append(c["pooled"][0].float().cpu().numpy())
            out["s_l4"].append(a4); out["s_l4c"].append(a4c); out["s_l3"].append(a3); out["s_l3c"].append(a3c); out["lung_s"].append(lt)
        h = x; feats = {}
        for j, m in enumerate(kin):
            h = m(h)
            if j == 3: feats["l3"] = h
        (k4, k4c, k3, k3c), lk = take(h, feats["l3"])
    arr = {k: np.stack(v) for k, v in out.items()}
    arr.update(k_l4=k4, k_l4c=k4c, k_l3=k3, k_l3c=k3c, lung_k=lk, lung_idx=P["lung_idx"], nodule_rows=np.array(ok, np.int16))
    return arr


def _done(uid):
    import os
    return os.path.exists(f"/vol/p3/feat/{uid}.json")


def _score(uids, tag, t0, limit_s, verify=False, png=False, models=None):
    import os
    import shutil
    import tempfile
    from concurrent.futures import ThreadPoolExecutor

    import numpy as np
    import torch
    sy, kin = models or _models(); gpu = torch.cuda.get_device_name(0)
    R = _rows(); os.makedirs("/vol/p3/feat", exist_ok=True); os.makedirs("/vol/p3/errors", exist_ok=True)
    todo = [u for u in uids if not _done(u)]; s5 = _s5(); base = tempfile.mkdtemp(prefix="p3_")
    done, errs, T, ver = 0, {}, [], []

    def fetch(u):
        import hashlib
        d = os.path.join(base, hashlib.md5(u.encode()).hexdigest())             # review: collision-proof work folder
        try: return u, _prepare(u, R[R.ct_series_uid == u], d, s5, verify, png), None
        except Exception as e: return u, None, f"{type(e).__name__}: {e}"[:600]
        finally: shutil.rmtree(d, ignore_errors=True)
    ex = ThreadPoolExecutor(2); fut = [ex.submit(fetch, u) for u in todo[:3]]; nxt = 3
    for n in range(len(todo)):
        u, P, err = fut[n].result(); fut[n] = None
        if nxt < len(todo): fut.append(ex.submit(fetch, todo[nxt])); nxt += 1
        try:
            if err: raise RuntimeError(err)
            ti = time.time(); arr = _forward(sy, kin, P); sec = dict(P["sec"], infer=time.time() - ti)
            if not all(np.isfinite(arr[k]).all() for k in ("logit", "pooled", "s_l4", "s_l3", "s_l4c", "s_l3c", "k_l4", "k_l3", "k_l4c", "k_l3c", "lung_s", "lung_k")): raise RuntimeError("non-finite output")
            if verify: ver.append(dict(series_uid=u, equal=P["verify_equal"]))
            for name, b in P["pngs"].items():
                os.makedirs("/vol/p3/smoke_png", exist_ok=True); open(f"/vol/p3/smoke_png/{name}", "wb").write(b)
            np.savez(f"/vol/p3/feat/{u}.npz", **arr)
            with open(f"/vol/p3/feat/{u}.json.tmp", "w") as fh:                  # review: atomic done marker (tmp + replace), written last
                json.dump(dict(series_uid=u, patient_id=str(R[R.ct_series_uid == u].patient_id.iloc[0]), geo=P["geo"], nodules=P["feats"], sec=sec, gpu=gpu,
                               mean_prob=[float(x) for x in (1 / (1 + np.exp(-arr["logit"].astype(np.float64)))).mean(0)]), fh)
            os.replace(f"/vol/p3/feat/{u}.json.tmp", f"/vol/p3/feat/{u}.json")
            if os.path.exists(f"/vol/p3/errors/{u}.json"): os.remove(f"/vol/p3/errors/{u}.json")
            done += 1; T.append(sec)
        except Exception as e:
            errs[u] = f"{type(e).__name__}: {e}"[:600]
            with open(f"/vol/p3/errors/{u}.json", "w") as fh: json.dump(dict(series_uid=u, error=errs[u]), fh)
        P = None
        if (n + 1) % 10 == 0: vol.commit(); print(f"{tag}: {n + 1}/{len(todo)} errs={len(errs)} {(time.time() - t0) / 60:.1f} min", flush=True)
        if time.time() - t0 > limit_s: print("time limit reached, stopping cleanly", flush=True); break
    stopped_early = n + 1 < len(todo) if todo else False
    vol.commit(); ex.shutdown(wait=False, cancel_futures=True)
    if not stopped_early: shutil.rmtree(base, ignore_errors=True)          # review: running fetch threads may still use it when stopping early
    keys = sorted({k for s in T for k in s}); mean = {k: sum(s.get(k, 0.0) for s in T) / max(1, len(T)) for k in keys}
    return dict(n_series=len(uids), n_todo=len(todo), n_done=done, errors=errs, mean_sec=mean, gpu=gpu, verify=ver,
                torch=str(torch.__version__), cuda=str(torch.version.cuda))


# ------------------------------------------------------------------ cloud functions
@app.function(gpu="T4", cpu=CPU, memory=MEM_GIB * 1024, timeout=30 * 60, retries=0, volumes={"/vol": vol})
def smoke():
    """Sybil's demo case (published scores within 0.005, volume = Serie.get_volume()); weight hashes; the 3 SMOKE_UIDS with volume
    verification and PNG overlays (Sybil input slice + mapped consensus mask)."""
    import glob
    import os
    import subprocess

    import pydicom
    import torch
    from sybil import Serie
    t0 = time.time(); vol.reload(); os.makedirs("/vol/p3/run_info", exist_ok=True)
    out = dict(gpu=torch.cuda.get_device_name(0), torch=str(torch.__version__), sybil_commit=SYBIL_COMMIT, list_sha256=_sha256(f"{REMOTE}/{LIST}"))
    sy, kin = _models()
    out["weights_sha256"] = {os.path.relpath(p, "/root"): _sha256(p) for p in sorted(glob.glob("/root/.sybil/*") + glob.glob("/root/.cache/torch/hub/checkpoints/*"))
                             if os.path.isfile(p)}                       # files only (/root/.sybil holds a __MACOSX folder; smoke 073 crashed on it)
    os.makedirs("/tmp/demo", exist_ok=True)
    subprocess.run(["wget", "-q", "-T", "60", "-t", "2", "-O", "/tmp/demo/d.zip", DEMO_URL], check=True, timeout=180)
    subprocess.run(["unzip", "-q", "-o", "/tmp/demo/d.zip", "-d", "/tmp/demo/x"], check=True, timeout=120)
    paths = []
    for p in sorted(p for p in glob.glob("/tmp/demo/x/**/*", recursive=True) if os.path.isfile(p)):
        try: pydicom.dcmread(p, stop_before_pixels=True); paths.append(p)
        except Exception: pass
    s = Serie(paths, file_type="dicom"); v, _ = _volume(s, _slices(s))
    out["demo_volume_equal_serie"] = bool(torch.equal(v, s.get_volume()))
    with torch.no_grad():
        import numpy as np
        pr = np.mean([1 / (1 + np.exp(-net(v.cuda())["logit"][0].float().cpu().numpy().astype(np.float64))) for net in sy.ensemble], axis=0)
    calib = [float(x) for x in np.asarray(sy._calibrate(pr[None, :]))[0]]
    out["demo_scores"] = calib; out["demo_maxdiff"] = max(abs(a - b) for a, b in zip(calib, DEMO_REF)); out["demo_pass"] = out["demo_maxdiff"] <= 0.005
    if out["demo_pass"]:
        out["bench"] = _score(list(SMOKE_UIDS), "smoke", t0, 20 * 60, verify=True, png=True, models=(sy, kin))
    out["container_min"] = (time.time() - t0) / 60
    json.dump(out, open("/vol/p3/run_info/smoke.json", "w"), indent=1, default=str); vol.commit()
    return out


@app.function(gpu="T4", cpu=CPU, memory=MEM_GIB * 1024, timeout=60 * 60, retries=0, volumes={"/vol": vol})
def run_shard(shard: int, nshard: int, limit_min: float):
    t0 = time.time(); vol.reload()
    uids = _series_list()[shard::nshard]
    out = _score(uids, f"s{shard}", t0, limit_min * 60)
    out.update(shard=shard, nshard=nshard, container_min=(time.time() - t0) / 60)
    return out


@app.function(cpu=1, memory=2048, timeout=10 * 60, retries=0, volumes={"/vol": vol})
def count():
    import os
    t0 = time.time(); vol.reload(); want = _series_list()
    done = [u for u in want if os.path.exists(f"/vol/p3/feat/{u}.json")]; err = [u for u in want if os.path.exists(f"/vol/p3/errors/{u}.json")]
    return dict(n_want=len(want), n_done=len(done), n_errors=len(err), errors=err, container_min=(time.time() - t0) / 60)


def _check_gz():
    import gzip
    import hashlib
    csv = (P3 / "results" / LIST[:-3]).read_bytes().replace(b"\r\n", b"\n")
    if gzip.decompress((P3 / "results" / LIST).read_bytes()) != csv: raise SystemExit(f"REFUSED: {LIST} does not hold the bytes of {LIST[:-3]}")
    return hashlib.sha256(csv).hexdigest()


@app.local_entrypoint()
def main(step: str = "smoke", nshard: int = 4, limit_min: float = 50.0):
    sys.path.insert(0, str(P3.parent / "lung_l2" / "cloud")); import launch as LN
    profile = LN.client_profile()
    if profile != PROFILE: raise SystemExit(f"REFUSED: step 3 runs on {PROFILE} only (got {profile})")
    print("list sha256 (LF bytes):", _check_gz())
    if step == "smoke":
        LN.launch(smoke, TASK, APP, "p3_smoke", 30, "T4", CPU, MEM_GIB, result_name="p3_smoke", profile=profile)
    elif step == "run":
        assert 1 <= nshard <= 4 and 0 < limit_min <= 50, "<= 4 containers, soft stop <= 50 min (60-min limit)"
        LN.launch_many(run_shard, [(s, nshard, limit_min) for s in range(nshard)], TASK, APP, "p3_run", 60, "T4", CPU, MEM_GIB,
                       result_name="p3_run", profile=profile)
    elif step == "count":
        LN.launch(count, TASK, APP, "p3_count", 10, None, 1, 2, result_name="p3_count", profile=profile)
    else:
        raise SystemExit(f"unknown step {step}")
