"""Frozen VesselGard enhancement recipe: README_team.md §1.2 and §6 ("for the report and the demo only").

The functions between the two COPY markers are copied verbatim from the preprocessing notebook
(VesselGuard_preproecssing_segmentation.ipynb: section 2 `read_grey`, section 6 the enhancement).
That notebook produced `images_enh`, which every model was trained on.

Rules:
- Never use this module to rebuild or change `arcade_vesselgard` (README rule 3). Its images stay as they are.
- The demo uses `images_enh` as stored for frames that are in the dataset. It applies `enhance` only to
  NEW frames (uploads), so that Studies 2 and 3 see the same kind of input they were trained on.
- The parameters are read from the dataset's own `manifests/preprocess_config.json` (key
  `enhancement_frozen`), never typed by hand. README_DEFAULT is only a fallback for a missing file.
"""
import json
from pathlib import Path

import cv2
import numpy as np

README_DEFAULT = {"vst": True, "nlm_h_frac": 0.02, "tophat_mode": "flatten", "tophat_kernel": 31,
                  "clahe_grid": 8, "clahe_clip": 1.5}          # README_team.md §1.2
CFG = {"nlm_patch": 7, "nlm_search": 21}                        # preprocess_config.json -> cfg (overwritten by load_frozen)


def load_frozen(config_path=None):
    """Return (params, source) for `enhance`, read from manifests/preprocess_config.json."""
    if config_path is not None and Path(config_path).exists():
        c = json.loads(Path(config_path).read_text())
        CFG["nlm_patch"] = int(c["cfg"]["nlm_patch"])
        CFG["nlm_search"] = int(c["cfg"]["nlm_search"])
        p = dict(c["enhancement_frozen"])
        p["vst"] = bool(p["vst"])
        return p, str(config_path)
    return dict(README_DEFAULT), "README_team.md §1.2 values (preprocess_config.json not found)"


# ======================= COPY START (verbatim, preprocessing notebook) =======================
def read_grey(path):
    """Decode a PNG to single-channel uint8, returning (img, info). Never rescales intensities silently."""
    arr = cv2.imread(path, cv2.IMREAD_UNCHANGED)
    if arr is None: return None, {"decode_ok": False}
    info = {"decode_ok": True, "dtype": str(arr.dtype), "ndim": arr.ndim,
            "channels": 1 if arr.ndim == 2 else arr.shape[2], "h": arr.shape[0], "w": arr.shape[1]}
    if arr.ndim == 3:
        c = arr[..., :3]
        info["rgb_channels_equal"] = bool((c[..., 0] == c[..., 1]).all() and (c[..., 1] == c[..., 2]).all())
        info["rgb_max_channel_diff"] = int(np.abs(c.astype(np.int16) - c[..., :1].astype(np.int16)).max())
        if arr.shape[2] == 4: info["alpha_min"] = int(arr[..., 3].min())
        # identical channels -> take one; otherwise standard luminance conversion (logged)
        arr = c[..., 0] if info["rgb_channels_equal"] else cv2.cvtColor(c, cv2.COLOR_BGR2GRAY)
    if arr.dtype == np.uint16:
        info["note"] = "16-bit input scaled to 8-bit by >>8"
        arr = (arr >> 8).astype(np.uint8)
    return np.ascontiguousarray(arr), info


def anscombe(x): return 2.0 * np.sqrt(np.maximum(x, 0) + 3.0 / 8.0)
def inv_anscombe(y):
    # closed-form approximation of the exact unbiased inverse (Mäkitalo & Foi 2011, IEEE TIP 20(1))
    y = np.maximum(y, 1e-6)
    return 0.25 * y**2 + 0.25 * np.sqrt(1.5) / y - 1.375 / y**2 + 0.625 * np.sqrt(1.5) / y**3 - 0.125

def denoise(img, vst, h_frac):
    if h_frac <= 0: return img
    if vst:
        y = anscombe(img.astype(np.float64)); lo, hi = anscombe(0.0), anscombe(255.0)
        y16 = np.round((y - lo) / (hi - lo) * 65535).astype(np.uint16)
        d = cv2.fastNlMeansDenoising(y16, h=[h_frac * 65535], templateWindowSize=CFG["nlm_patch"], searchWindowSize=CFG["nlm_search"], normType=cv2.NORM_L1)
        x = inv_anscombe(d.astype(np.float64) / 65535 * (hi - lo) + lo)
        return np.clip(np.round(x), 0, 255).astype(np.uint8)
    # NORM_L1 on uint16 keeps h on the same scale definition in both branches
    d = cv2.fastNlMeansDenoising((img.astype(np.uint16) * 257), h=[h_frac * 65535], templateWindowSize=CFG["nlm_patch"], searchWindowSize=CFG["nlm_search"], normType=cv2.NORM_L1)
    return np.clip(np.round(d / 257.0), 0, 255).astype(np.uint8)

def tophat(img, mode, k):
    se = cv2.getStructuringElement(cv2.MORPH_RECT, (k, k))   # Popov: k x k kernel of ones
    bth = cv2.morphologyEx(img, cv2.MORPH_BLACKHAT, se, borderType=cv2.BORDER_REFLECT)  # closing(img) - img: dark structures narrower than k
    if mode == "popov":   out = img.astype(np.int16) - bth.astype(np.int16)
    elif mode == "flatten": out = 255 - bth.astype(np.int16)
    else: raise ValueError(mode)
    return np.clip(out, 0, 255).astype(np.uint8)

def clahe(img, grid, clip):
    return cv2.createCLAHE(clipLimit=float(clip), tileGridSize=(int(grid), int(grid))).apply(img)

def enhance(img, p):
    return clahe(tophat(denoise(img, p["vst"], p["nlm_h_frac"]), p["tophat_mode"], p["tophat_kernel"]), p["clahe_grid"], p["clahe_clip"])
# ======================= COPY END ============================================================
