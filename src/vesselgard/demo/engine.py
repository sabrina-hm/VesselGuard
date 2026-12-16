"""VesselGard demo engine. app.py builds the web page on top of it; notebook 50 uses it directly.

For one frame it does, in this order:
1. decode the file exactly like the preprocessing notebook (`enhancement.read_grey`);
2. identify the frame by its pixel hash (`split_manifest.csv`, column `sha256_pixels`). A frame that is in the
   dataset uses its stored `images_enh` and its expert annotation. A testset frame stays locked until notebook 40
   (and notebook 21 for the ensemble) has logged its final evaluation (README_team.md rule 2);
3. builds the 2-channel input of each study (README §1.3) and predicts with nnU-Net's own predictor class,
   with the same settings as `nnUNetv2_predict` (test-time mirroring on);
4. applies the valset calibration of notebook 20 (notebook 21 for the ensemble) with
   `vesselgard_metrics.apply_calibration` and `instances_from_prob` (README §5: metrics only from that file).

Research prototype. Not for clinical use.
"""
import contextlib
import glob
import hashlib
import io
import json
import os
import re
import sys
import tempfile
import time
from collections import OrderedDict
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
for _p in (HERE, HERE.parent):          # demo bundle: files side by side · repo: src/vesselgard/demo -> src/vesselgard
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))
import enhancement as E                 # noqa: E402  (frozen recipe, verbatim copy)

TASK = "stenosis"
STUDY_CHANNELS = {1: ("raw", "raw"), 2: ("enh", "enh"), 3: ("raw", "enh")}       # README §1.3
DATASET_IDS = {1: 501, 2: 502, 3: 503}                                            # README §2.1
PLANS, CONFIG = "nnUNetResEncUNetMPlans", "2d"
MODEL_KEYS = (1, 2, 3, "ens")
NAME = {1: "Study 1", 2: "Study 2", 3: "Study 3", "ens": "Ensemble"}
INPUT = {1: "raw + raw (reference)", 2: "enhanced + enhanced", 3: "raw + enhanced (fused)",
         "ens": "mean of the 3 study maps"}
LOG_NAME = {1: "study1", 2: "study2", 3: "study3", "ens": "ensemble"}            # names used by TestsetGuard
SIZE = 512                                                                        # ARCADE frames, README §1.2
ORANGE, ORANGE_EDGE, BLUE = (244, 114, 48), (166, 64, 14), (37, 125, 224)        # prediction / its edge / expert outline
UNCALIBRATED = {"threshold": 0.5, "min_area": 0}


def label(k):
    return f"{NAME[k]} · {INPUT[k]}"


def key_from_label(text):
    for k in MODEL_KEYS:
        if text == label(k) or text == NAME[k]:
            return k
    raise KeyError(text)


def pixel_hash(img):
    """sha256 of the decoded uint8 pixels, as in the preprocessing notebook (`sha256_bytes(img.tobytes())`)."""
    return hashlib.sha256(np.ascontiguousarray(img).tobytes()).hexdigest()


def plans_fingerprint(plans):
    """Same fingerprint as notebooks 10/11: sha256 of the 2d configuration without its data identifier."""
    c = dict(plans["configurations"][CONFIG])
    c.pop("data_identifier", None)
    return hashlib.sha256(json.dumps(c, sort_keys=True).encode()).hexdigest()[:16]


def import_metrics(dirs=()):
    for d in dirs:
        if d is not None and Path(d).is_dir() and str(d) not in sys.path:
            sys.path.insert(0, str(d))
    try:
        import vesselgard_metrics as vm
        return vm
    except ImportError:
        pass
    try:
        import metrics as vm            # repo layout: src/vesselgard/metrics.py (= manifests/vesselgard_metrics.py)
        if hasattr(vm, "apply_calibration") and hasattr(vm, "instances_from_prob"):
            return vm
    except ImportError:
        pass
    raise ImportError("vesselgard_metrics.py not found. It is in arcade_vesselgard/manifests/. Pass --data with the folder "
                      "that contains manifests/, or copy the file next to app.py.")


def resolve_device(name="auto"):
    import torch
    if name == "auto":
        name = "cuda" if torch.cuda.is_available() else "cpu"
    return torch.device(name)


def find_fold_dirs(roots, study, trainer):
    """All `<roots>/**/Dataset50x_*/<trainer>__nnUNetResEncUNetMPlans__2d/fold_0` folders, sorted."""
    did, hits = DATASET_IDS[study], set()
    for r in roots:
        if r is None or not Path(r).exists():
            continue
        pat = str(Path(r) / "**" / f"Dataset{did}_*" / f"{trainer}__{PLANS}__{CONFIG}" / "fold_0")
        hits |= {Path(h) for h in glob.glob(pat, recursive=True)}
        pat0 = str(Path(r) / f"Dataset{did}_*" / f"{trainer}__{PLANS}__{CONFIG}" / "fold_0")   # root = nnUNet_results
        hits |= {Path(h) for h in glob.glob(pat0)}
    return sorted(hits)


def pick_checkpoint(fold_dir, checkpoint="auto"):
    if checkpoint != "auto":
        return checkpoint if (fold_dir / checkpoint).exists() else None
    for c in ("checkpoint_final.pth", "checkpoint_latest.pth"):
        if (fold_dir / c).exists():
            return c
    return None


def _ensure_trainer(trainer_name):
    """Inference needs the trainer CLASS only to build the network. If nnU-Net does not know the name (for example the
    README §2.4 `nnUNetTrainer_150epochs`), define it as plain nnUNetTrainer: an epoch count never changes the network."""
    if not re.fullmatch(r"nnUNetTrainer(_\d+epochs)?(_run2)?", trainer_name):
        return False
    d = Path(tempfile.gettempdir()) / "vesselgard_ext_trainers"
    d.mkdir(parents=True, exist_ok=True)
    (d / f"{trainer_name}.py").write_text(
        "from nnunetv2.training.nnUNetTrainer.nnUNetTrainer import nnUNetTrainer\n\n\n"
        f"class {trainer_name}(nnUNetTrainer):\n"
        "    \"\"\"Inference only: same network as nnUNetTrainer (written by the VesselGard demo).\"\"\"\n"
        "    pass\n")
    paths = [p for p in os.environ.get("nnUNet_extTrainer", "").split(os.pathsep) if p]
    if str(d) not in paths:
        os.environ["nnUNet_extTrainer"] = os.pathsep.join(paths + [str(d)])
    return True


class StudyModel:
    """One study network (run 1), loaded with nnU-Net's predictor exactly as nnUNetv2_predict does."""

    def __init__(self, study, fold_dir, checkpoint, device, use_mirroring=True):
        import torch
        from nnunetv2.inference.predict_from_raw_data import nnUNetPredictor
        self.study, self.fold_dir, self.checkpoint = study, Path(fold_dir), checkpoint
        try:                                   # mmap: read the metadata without loading all weights twice
            meta = torch.load(self.fold_dir / checkpoint, map_location="cpu", weights_only=False, mmap=True)
        except Exception:
            meta = torch.load(self.fold_dir / checkpoint, map_location="cpu", weights_only=False)
        self.trainer_name = meta["trainer_name"]
        self.epoch = int(meta.get("current_epoch", -1))
        del meta
        m = re.search(r"_(\d+)epochs", self.trainer_name)
        self.num_epochs = int(m.group(1)) if m else 1000
        plans = json.loads((self.fold_dir.parent / "plans.json").read_text())
        self.plans_sha = plans_fingerprint(plans)
        self.reader = plans.get("image_reader_writer", "?")
        self.dataset_name = self.fold_dir.parent.parent.name
        with contextlib.redirect_stdout(io.StringIO()):     # hides nnU-Net's "only supported for cuda" note on CPU
            self.predictor = nnUNetPredictor(tile_step_size=0.5, use_gaussian=True, use_mirroring=use_mirroring,
                                             perform_everything_on_device=device.type == "cuda", device=device,
                                             verbose=False, verbose_preprocessing=False, allow_tqdm=False)
        try:
            self.predictor.initialize_from_trained_model_folder(str(self.fold_dir.parent), use_folds=(0,),
                                                                checkpoint_name=checkpoint)
        except RuntimeError as e:
            if "Could not find requested nnunet trainer" not in str(e) or not _ensure_trainer(self.trainer_name):
                raise
            self.predictor.initialize_from_trained_model_folder(str(self.fold_dir.parent), use_folds=(0,),
                                                                checkpoint_name=checkpoint)

    @property
    def finished(self):
        return self.checkpoint == "checkpoint_final.pth"

    def predict(self, x):
        """x: (2, H, W) uint8 study input -> stenosis probability (H, W) float32 (softmax channel 1)."""
        img = np.ascontiguousarray(x, dtype=np.float32)[:, None]      # (c, 1, H, W), like NaturalImage2DIO
        _, prob = self.predictor.predict_single_npy_array(img, {"spacing": [999, 1, 1]}, None, None, True)
        return np.asarray(prob[1, 0], dtype=np.float32)


class DemoEngine:
    def __init__(self, model_roots, calibration=None, ensemble_calibration=None, data_root=None, access_logs=(),
                 trainer="nnUNetTrainer_250epochs", checkpoint="auto", studies=(1, 2, 3), device="auto",
                 use_mirroring=True, cache_size=24, log=print):
        self.log = log
        self.trainer, self.use_mirroring = trainer, use_mirroring
        self.data_root = Path(data_root) if data_root else None
        man = self.data_root / "manifests" if self.data_root else None
        self.vm = import_metrics([man, HERE])
        cfg_path = man / "preprocess_config.json" if man else None
        self.enh_params, self.enh_source = E.load_frozen(cfg_path)
        cfg = json.loads(cfg_path.read_text()) if cfg_path is not None and cfg_path.exists() else {}
        self.sten_cat = cfg.get("stenosis_category_id")
        self.manifest = None
        if man is not None and (man / "split_manifest.csv").exists():
            self.manifest = pd.read_csv(man / "split_manifest.csv")
        self.by_hash = {}
        if self.manifest is not None and "sha256_pixels" in self.manifest.columns:
            for r in self.manifest.to_dict("records"):
                self.by_hash.setdefault(r["sha256_pixels"], []).append(r)
        self._coco = {}

        # calibration (valset only): notebook 20 for the studies, notebook 21 for the ensemble
        self.cal, self.cal_info = {}, {"source": None}
        if calibration and Path(calibration).exists():
            cj = json.loads(Path(calibration).read_text())
            self.cal = {int(k[-1]): v for k, v in cj["best"].items()}
            self.cal_info = {"source": str(calibration), "ref_recall": cj.get("ref_recall"),
                             "objective": cj.get("objective"), "protocol": cj.get("protocol"), "trainer": cj.get("trainer")}
            if cj.get("trainer") not in (None, trainer):
                self.log(f"WARNING: calibration was made for {cj.get('trainer')}, the models are {trainer}")
        if ensemble_calibration and Path(ensemble_calibration).exists():
            self.cal["ens"] = json.loads(Path(ensemble_calibration).read_text())
        self.final_logged = set()
        for f in access_logs or ():
            if f and Path(f).exists():
                for line in Path(f).read_text().splitlines():
                    if line.strip():
                        self.final_logged.add(json.loads(line)["study"])

        # models
        self.device = resolve_device(device)
        roots = [model_roots] if isinstance(model_roots, (str, Path)) else list(model_roots)
        self.models, self.missing = {}, {}
        for s in studies:
            dirs = [d for d in find_fold_dirs(roots, s, trainer) if pick_checkpoint(d, checkpoint)]
            if not dirs:
                self.missing[s] = f"no {trainer} model with {checkpoint if checkpoint != 'auto' else 'a checkpoint'} found"
                continue
            if len(dirs) > 1:
                self.log(f"NOTE: {len(dirs)} folders for Study {s}; using {dirs[0]}")
            t = time.time()
            self.models[s] = StudyModel(s, dirs[0], pick_checkpoint(dirs[0], checkpoint), self.device, use_mirroring)
            m = self.models[s]
            self.log(f"Study {s}: {m.dataset_name} · {m.trainer_name} · {m.checkpoint} (epoch {m.epoch}) · "
                     f"loaded in {time.time() - t:.0f}s on {self.device.type}")
        if not self.models:
            raise RuntimeError("No study model found. " + " · ".join(self.missing.values()))
        shas = {m.plans_sha for m in self.models.values()}
        self.plans_identical = len(shas) == 1
        if not self.plans_identical:
            self.log(f"WARNING: the plans differ between studies: {shas}")
        self.cache, self.cache_size = OrderedDict(), cache_size

    # ------------------------------------------------------------------ what is available
    def available(self):
        keys = [s for s in (1, 2, 3) if s in self.models]
        if all(s in self.models for s in (1, 2, 3)) and "ens" in self.cal:
            keys.append("ens")
        return keys

    def calibration(self, k):
        return self.cal.get(k, UNCALIBRATED), k in self.cal

    # ------------------------------------------------------------------ frames
    def _row_frame(self, row, source, raw=None):
        """A frame that is in the dataset. `raw` = the uploaded pixels (identical to the stored ones by their hash)."""
        root = self.data_root
        if raw is None:
            raw = cv2.imread(str(root / row["raw_path"]), cv2.IMREAD_GRAYSCALE)
            if raw is None:
                raise FileNotFoundError(f"{row['raw_path']} is not in {root}")
        enh_p = root / row["enh_path"] if isinstance(row.get("enh_path"), str) else None
        enh = cv2.imread(str(enh_p), cv2.IMREAD_GRAYSCALE) if enh_p is not None and enh_p.exists() else None
        notes = []
        if enh is None:
            enh, enh_src = E.enhance(raw, self.enh_params), "frozen recipe"
            notes.append("Enhanced channel: the frozen recipe was applied (the stored `images_enh` file is not in this folder).")
        else:
            enh_src = "stored images_enh"
            notes.append("Enhanced channel: the stored `images_enh` file (no re-enhancement).")
        return {"raw": raw, "enh": enh, "enh_src": enh_src, "row": row, "split": row["split"], "stem": row["out_stem"],
                "source": source, "notes": notes, "hash": pixel_hash(raw)}

    def frame_from_row(self, row):
        return self._row_frame(row, "dataset")

    def frame_from_file(self, path):
        img, info = E.read_grey(str(path))
        if img is None:
            raise ValueError("This file could not be decoded as an image.")
        rows = self.by_hash.get(pixel_hash(img), [])
        rows = sorted(rows, key=lambda r: (r["task"] != TASK, r["split"] != "testset"))   # stenosis rows first
        if rows:
            fr = self._row_frame(rows[0], "upload", raw=img)
            fr["also"] = [f"{r['task']} {r['split']}" for r in rows[1:]]
            if any(r["task"] == TASK and r["split"] == "testset" for r in rows):
                fr["split"] = "testset"
            return fr
        notes = []
        if info.get("note"):
            notes.append(info["note"] + ".")
        if info.get("channels", 1) > 1 and not info.get("rgb_channels_equal", True):
            notes.append("Colour image converted to grey (same conversion as the preprocessing).")
        h, w = img.shape
        if (h, w) != (SIZE, SIZE):
            interp = cv2.INTER_AREA if h > SIZE or w > SIZE else cv2.INTER_LINEAR
            img = cv2.resize(img, (SIZE, SIZE), interpolation=interp)
            notes.append(f"Resized from {w}×{h} to {SIZE}×{SIZE} (the models were trained on {SIZE}×{SIZE} frames).")
        notes.append("Enhanced channel: the frozen recipe was applied to this new frame.")
        return {"raw": img, "enh": E.enhance(img, self.enh_params), "enh_src": "frozen recipe", "row": None,
                "split": None, "stem": None, "source": "upload", "notes": notes, "hash": pixel_hash(img)}

    def ground_truth(self, fr):
        """(mask, lesion instances) for a dataset frame of the stenosis task, else (None, None)."""
        r = fr.get("row")
        if r is None or r["task"] != TASK or self.data_root is None:
            return None, None
        mp = self.data_root / r["mask_path"]
        if not mp.exists():
            return None, None
        gt = (cv2.imread(str(mp), cv2.IMREAD_GRAYSCALE) > 0).astype(np.uint8)
        inst = None
        ann = self.data_root / r["split"] / TASK / "annotations.json"
        if self.sten_cat is not None and ann.exists():
            coco = self._coco.get(str(ann))
            if coco is None:
                coco = self._coco[str(ann)] = json.loads(ann.read_text())
            ids = {im["file_name"]: im["id"] for im in coco["images"]}
            if f"{r['out_stem']}.png" in ids:
                inst = self.vm.gt_instances_from_coco(coco, ids[f"{r['out_stem']}.png"], {int(self.sten_cat)})
        return gt, inst

    def split_note(self, fr, unlocked=False):
        sp, stem = fr.get("split"), fr.get("stem")
        if sp is None:
            return "**New frame** (not in the dataset)."
        if sp == "trainset":
            return (f"**Trainset frame** `{stem}`. The models learned from this frame, so the result looks better than "
                    "on a new frame.")
        if sp == "valset":
            return f"**Valset frame** `{stem}` (used to choose the thresholds, never to train)."
        if unlocked:
            return (f"**Testset frame** `{stem}`. Its final evaluation is already logged (notebook 40), so showing it "
                    "changes nothing.")
        return f"**Testset frame** `{stem}` (sealed, README rule 2)."

    def allowed(self, fr, keys):
        """Testset frames: only models whose final testset evaluation is already logged (notebooks 40 and 21)."""
        if fr.get("split") != "testset":
            return list(keys), []
        ok = [k for k in keys if LOG_NAME[k] in self.final_logged]
        return ok, [k for k in keys if k not in ok]

    def study_input(self, fr, s):
        return np.stack([fr[c] for c in STUDY_CHANNELS[s]])

    # ------------------------------------------------------------------ prediction
    def probabilities(self, fr, keys, progress=None):
        need = sorted({s for k in keys for s in ((1, 2, 3) if k == "ens" else (k,))})
        ck = (fr["hash"], self.use_mirroring)
        got = self.cache.get(ck, {})
        todo = [s for s in need if s not in got]
        times = {}
        for i, s in enumerate(todo):
            if progress is not None:
                progress((i, len(todo)), desc=f"{NAME[s]} ({i + 1}/{len(todo)})")
            t = time.time()
            got[s] = self.models[s].predict(self.study_input(fr, s))
            times[s] = time.time() - t
        self.cache[ck] = got
        self.cache.move_to_end(ck)
        while len(self.cache) > self.cache_size:
            self.cache.popitem(last=False)
        probs = {k: got[k] for k in keys if k != "ens"}
        if "ens" in keys:
            probs["ens"] = np.mean([got[s] for s in (1, 2, 3)], axis=0)
        return probs, times

    def analyse(self, prob, cal, gt=None, gt_inst=None):
        vm = self.vm
        mask = vm.apply_calibration(prob, cal)
        dets = vm.instances_from_prob(prob, cal["threshold"], max(int(cal["min_area"]), 1))
        out = {"mask": mask, "dets": dets, "n": len(dets),
               "largest": max((d["area"] for d in dets), default=0), "pmax": float(prob.max())}
        if gt is not None:
            out["pixel"] = vm.binary_seg_report([mask], [gt])["pooled"]
        if gt_inst is not None:
            op = vm.detection_operating_point([dets], [gt_inst], iou_thr=0.1)
            out["lesion"] = {"found": len(gt_inst) - op["fn"], "of": len(gt_inst), "false": op["fp"]}
        return out

    def run(self, fr, keys, use_calibration=True, threshold=0.5, min_area=0, progress=None):
        keys = [k for k in keys if k in self.available()]
        ok, blocked = self.allowed(fr, keys)
        gt, gt_inst = self.ground_truth(fr) if ok else (None, None)
        t = time.time()
        probs, times = self.probabilities(fr, ok, progress) if ok else ({}, {})
        res = {}
        for k in ok:
            cal, calibrated = self.calibration(k)
            if not use_calibration:
                cal, calibrated = {"threshold": float(threshold), "min_area": int(min_area)}, False
            res[k] = {"prob": probs[k], "cal": cal, "calibrated": calibrated, **self.analyse(probs[k], cal, gt, gt_inst)}
        return {"results": res, "blocked": blocked, "gt": gt, "gt_inst": gt_inst, "seconds": time.time() - t,
                "computed": times, "use_calibration": use_calibration}

    def table(self, out):
        """One compact row per model (short headers so the table fits next to the pictures)."""
        rows = []
        for k, r in out["results"].items():
            row = {"Model": NAME[k], "Threshold · min area": f"{r['cal']['threshold']:g} · {int(r['cal']['min_area'])} px",
                   "Lesions found": r["n"]}
            if "lesion" in r:
                row["Annotated lesions found"] = f"{r['lesion']['found']} of {r['lesion']['of']}"
                row["False lesions"] = r["lesion"]["false"]
            if "pixel" in r:
                px = r["pixel"]
                row["Pixel P / R / F1"] = f"{px['precision']:.2f} / {px['recall']:.2f} / {px['f1']:.2f}"
            row["Max probability"] = round(r["pmax"], 2)
            rows.append(row)
        return pd.DataFrame(rows)

    def operating_note(self, out):
        res = out["results"]
        if not res:
            return ""
        if not out.get("use_calibration", True):
            r0 = next(iter(res.values()))
            return (f"Custom operating point for every model: threshold {r0['cal']['threshold']:g}, smallest lesion "
                    f"{int(r0['cal']['min_area'])} px (Advanced). The project's reported results use the valset thresholds.")
        missing = [NAME[k] for k, r in res.items() if not r["calibrated"]]
        found = (" A lesion counts as found when it overlaps an annotated lesion with IoU ≥ 0.1."
                 if out.get("gt_inst") is not None else "")
        if len(missing) == len(res):
            return ("⚠ No valset calibration found (notebook 20 or 21 output missing): every model uses threshold 0.5. "
                    "Fine for a rehearsal, not for the defense." + found)
        note = "Operating points: chosen on valset (notebook 20 for the studies, notebook 21 for the ensemble)." + found
        if missing:
            note += (f" ⚠ No valset calibration for {', '.join(missing)} (notebook 20 or 21 output missing): "
                     "threshold 0.5 is used for them.")
        return note

    # ------------------------------------------------------------------ pictures
    @staticmethod
    def _rgb(grey):
        return np.repeat(np.asarray(grey, np.uint8)[..., None], 3, axis=2)

    @staticmethod
    def _outline(rgb, mask, color, thickness):
        cs, _ = cv2.findContours(np.asarray(mask, np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        img = np.ascontiguousarray(rgb)
        cv2.drawContours(img, cs, -1, color, thickness, lineType=cv2.LINE_AA)
        return img

    def draw(self, grey, mask=None, prob=None, gt=None, count=None):
        img = self._rgb(grey).astype(np.float32)
        col = np.array(ORANGE, np.float32)
        a = None
        if prob is not None:                                    # one hue, opacity = probability
            a = 0.85 * np.clip(prob, 0, 1)
        elif count is not None:                                 # 1, 2 or 3 studies agree
            a = np.select([count == 1, count == 2, count >= 3], [0.30, 0.58, 0.88], 0.0).astype(np.float32)
        elif mask is not None:
            a = 0.45 * (np.asarray(mask) > 0)
        if a is not None:
            img = img * (1 - a[..., None]) + col * a[..., None]
        img = np.clip(img, 0, 255).astype(np.uint8)
        if mask is not None and prob is None and count is None:
            img = self._outline(img, mask, ORANGE_EDGE, 1)
        if gt is not None:
            img = self._outline(img, gt, BLUE, 2)
        return img

    @staticmethod
    def zoom_box(masks, size=SIZE, min_side=160, pad=24):
        """Square box around everything that was found or annotated (None if nothing)."""
        m = np.zeros((size, size), bool)
        for x in masks:
            if x is not None:
                m |= np.asarray(x) > 0
        if not m.any():
            return None
        ys, xs = np.nonzero(m)
        cy, cx = (ys.min() + ys.max()) / 2, (xs.min() + xs.max()) / 2
        side = int(min(size, max(min_side, ys.max() - ys.min() + 2 * pad, xs.max() - xs.min() + 2 * pad)))
        if side >= 0.9 * size:                       # findings all over the frame: a zoom would not help
            return None
        y0 = int(np.clip(round(cy - side / 2), 0, size - side))
        x0 = int(np.clip(round(cx - side / 2), 0, size - side))
        return y0, x0, side

    def panels(self, fr, out, view="Masks", show_gt=True, zoom=False):
        """List of (RGB image, caption) for the gallery."""
        gt = out["gt"] if show_gt else None
        res = out["results"]
        # zoom on the expert annotation when there is one, else on everything the models found
        box = None
        if zoom:
            box = self.zoom_box([out["gt"]] if out["gt"] is not None and out["gt"].any() else
                                [r["mask"] for r in res.values()])
        items = [(self._rgb(fr["raw"]), "Input: raw"),
                 (self._rgb(fr["enh"]), "Input: enhanced")]
        if view.startswith("Agreement"):
            studies = [s for s in (1, 2, 3) if s in res]
            if studies:
                count = np.sum([res[s]["mask"] > 0 for s in studies], axis=0)
                items.append((self.draw(fr["raw"], count=count, gt=gt),
                              f"Agreement: light 1, dark {len(studies)}"))
            return self._crop(items, box)
        for k, r in res.items():
            cap = f"{NAME[k]}: {r['n']} lesion{'s' if r['n'] != 1 else ''}"
            if "pixel" in r:
                cap += f", F1 {r['pixel']['f1']:.2f}"
            if view.startswith("Probab"):
                items.append((self.draw(fr["raw"], prob=r["prob"], gt=gt), f"{NAME[k]}: probability"))
            else:
                items.append((self.draw(fr["raw"], mask=r["mask"], gt=gt), cap))
        return self._crop(items, box)

    @staticmethod
    def _crop(items, box, out_side=SIZE):
        if box is None:
            return items
        y0, x0, side = box
        f = lambda im: cv2.resize(np.ascontiguousarray(im[y0:y0 + side, x0:x0 + side]), (out_side, out_side),
                                  interpolation=cv2.INTER_NEAREST)
        out = [(f(im), cap) for im, cap in items]
        out[0] = (out[0][0], out[0][1] + f" (zoom ×{out_side / side:.1f})")
        return out

    # ------------------------------------------------------------------ texts
    def about_markdown(self):
        lines = ["| Model | Input channels | Trained | Threshold · min area | Valset pixel P / R / F1 at that point |",
                 "|---|---|---|---|---|"]
        for k in MODEL_KEYS:
            if k == "ens":
                if "ens" not in self.available():
                    continue
                trained = "no training: mean of the 3 study maps"
            elif k in self.models:
                m = self.models[k]
                trained = (f"{m.trainer_name}, {'finished' if m.finished else 'NOT finished'}: "
                           f"epoch {m.epoch} of {m.num_epochs} ({m.checkpoint})")
            else:
                lines.append(f"| {NAME[k]} | {INPUT[k]} | missing: {self.missing.get(k, '?')} | | |")
                continue
            c, calibrated = self.calibration(k)
            pr = (f"{c['precision']:.3f} / {c['recall']:.3f} / {c['f1']:.3f}" if calibrated and "precision" in c
                  else "not calibrated")
            lines.append(f"| {NAME[k]} | {INPUT[k]} | {trained} | {c['threshold']} · {c['min_area']} px | {pr} |")
        rr = self.cal_info.get("ref_recall")
        p = self.enh_params
        recipe = (f"non-local means h = {p['nlm_h_frac']} ({'with' if p['vst'] else 'without'} Anscombe transform), "
                  f"{p['tophat_mode']} top-hat {p['tophat_kernel']}, CLAHE {p['clahe_grid']}×{p['clahe_grid']} "
                  f"clip {p['clahe_clip']}")
        lines += ["",
                  "- **Operating points** (valset only, README §2.5): highest pooled pixel precision with recall ≥ "
                  + (f"{rr:.3f}" if rr is not None else "REF_RECALL")
                  + " (Study 1's recall at its best valset F1). Studies: notebook 20 · ensemble: notebook 21.",
                  f"- **Network:** nnU-Net v2 ResEnc M, 2d, fold 0. Plans "
                  f"{'identical for all studies' if self.plans_identical else 'DIFFERENT between studies'} "
                  f"(sha {next(iter(self.models.values())).plans_sha}). Running on {self.device.type.upper()}, test-time "
                  f"mirroring {'on' if self.use_mirroring else 'OFF (faster, but the thresholds were chosen with it on)'}.",
                  f"- **Enhancement of new frames:** {recipe} (read from `{Path(self.enh_source).name}`). Dataset frames "
                  "use their stored enhanced image.",
                  "- **Testset frames:** locked until their final evaluation is logged "
                  f"(logged now: {', '.join(sorted(self.final_logged)) or 'none'}).",
                  "", "_Research prototype trained on ARCADE. Not a medical device; not for clinical use._"]
        return "\n".join(lines)

    # ------------------------------------------------------------------ examples and checks
    def valset_rows(self):
        if self.manifest is None:
            return []
        m = self.manifest[(self.manifest.task == TASK) & (self.manifest.split == "valset")]
        rows = [r for r in m.sort_values("out_stem").to_dict("records") if (self.data_root / r["raw_path"]).exists()]
        return rows

    def example_rows(self, n=8, seed=42):
        """A random sample (fixed seed) of valset frames, NOT picked by results."""
        rows = self.valset_rows()
        if len(rows) <= n:
            return rows
        idx = np.random.default_rng(seed).choice(len(rows), size=n, replace=False)
        return [rows[i] for i in sorted(idx)]

    def check_enhancement(self, rows):
        out = []
        for r in rows:
            fr = self.frame_from_row(r)
            if self.data_root is None or not (self.data_root / r["enh_path"]).exists():
                continue
            e = E.enhance(fr["raw"], self.enh_params)
            d = np.abs(e.astype(np.int16) - fr["enh"].astype(np.int16))
            out.append({"frame": r["out_stem"], "identical": bool((d == 0).all()), "max_abs_diff": int(d.max()),
                        "pct_pixels_differ": round(100 * float((d > 0).mean()), 3)})
        return pd.DataFrame(out)

    def check_against_validation(self, n=3):
        """Demo probabilities vs the probabilities nnU-Net saved during training (fold_0/validation/*.npz)."""
        out = []
        by_stem = {r["out_stem"]: r for r in self.valset_rows()}
        for s, m in self.models.items():
            npz = sorted(p for p in (m.fold_dir / "validation").glob("*.npz") if p.stem in by_stem)[:n]
            for p in npz:
                fr = self.frame_from_row(by_stem[p.stem])
                ref = np.load(p)["probabilities"][1, 0].astype(np.float32)
                got = m.predict(self.study_input(fr, s))
                cal, _ = self.calibration(s)
                a, b = self.vm.apply_calibration(got, cal), self.vm.apply_calibration(ref, cal)
                agree = 1.0 if not a.any() and not b.any() else self.vm.binary_seg_report([a], [b])["pooled"]["f1"]
                d = np.abs(got - ref)
                out.append({"study": s, "frame": p.stem, "max_abs_diff": float(d.max()), "mean_abs_diff": float(d.mean()),
                            "mask_agreement_dice": float(agree)})
        return pd.DataFrame(out)

    def check_reference(self, ref_npz):
        """Local bundle: compare with the probabilities notebook 50 computed on Kaggle for the same frame."""
        z = np.load(ref_npz, allow_pickle=False)
        rows = [r for r in self.valset_rows() if r["out_stem"] == str(z["stem"])]
        if not rows:
            return pd.DataFrame()
        fr = self.frame_from_row(rows[0])
        out = []
        for s, m in self.models.items():
            if f"study{s}" not in z.files:
                continue
            got, ref = m.predict(self.study_input(fr, s)), z[f"study{s}"].astype(np.float32)
            cal, _ = self.calibration(s)
            a, b = self.vm.apply_calibration(got, cal), self.vm.apply_calibration(ref, cal)
            agree = 1.0 if not a.any() and not b.any() else self.vm.binary_seg_report([a], [b])["pooled"]["f1"]
            out.append({"study": s, "frame": str(z["stem"]), "max_abs_diff": float(np.abs(got - ref).max()),
                        "mean_abs_diff": float(np.abs(got - ref).mean()), "mask_agreement_dice": float(agree)})
        return pd.DataFrame(out)
