"""Shared helpers for the ACDC cine pipeline.
Falls back to the preprocessed ED/ES .h5 volumes when the raw ACDC database (Info.cfg + 4D NIfTI) is absent."""
from pathlib import Path
import re
import numpy as np
import nibabel as nib
import h5py

VOL_DIR = Path(__file__).resolve().parent.parent / "data/ACDC/ACDC_training_volumes"
DEFAULT_SPACING = (1.5625, 1.5625, 10.0)  # nominal ACDC spacing (mm); h5 files carry none
# ACDC training set is ordered by diagnosis in blocks of 20
_GROUPS = [(1, 20, "DCM"), (21, 40, "HCM"), (41, 60, "MINF"), (61, 80, "NOR"), (81, 100, "RV")]


def _group(pid):
    n = int(re.findall(r"\d+", pid)[0])
    return next((g for a, b, g in _GROUPS if a <= n <= b), "UNK")


def _h5_frames(pid):
    fs = sorted(VOL_DIR.glob(f"{pid}_frame*.h5"))
    if len(fs) != 2:
        raise FileNotFoundError(f"expected 2 ED/ES volumes for {pid} in {VOL_DIR}, found {len(fs)}")
    return fs  # sorted: frame01 (ED) first, then ES


def _read_h5(f):
    with h5py.File(f, "r") as h:
        img, lab = np.asarray(h["image"], np.float32), np.asarray(h["label"], np.uint8)
    if img.shape[0] < min(img.shape[1:]):  # stored (z, H, W) -> (x, y, z)
        img, lab = np.transpose(img, (1, 2, 0)), np.transpose(lab, (1, 2, 0))
    return img, lab


def read_info(pdir: Path) -> dict:
    cfg = pdir / "Info.cfg"
    if cfg.exists():
        info = {}
        for line in cfg.read_text().splitlines():
            if ":" in line:
                k, v = line.split(":", 1)
                info[k.strip()] = v.strip()
        info["ED"], info["ES"] = int(info["ED"]), int(info["ES"])
        return info
    return {"Group": _group(pdir.name), "ED": 1, "ES": 2, "NbFrame": 2, "source": "h5_ED_ES"}


def load(pdir: Path):
    """Return 4D cine (x,y,z,t), ED/ES ground truth, voxel spacing, info."""
    pid = pdir.name
    info = read_info(pdir)
    raw = pdir / f"{pid}_4d.nii.gz"
    if raw.exists():
        img4d = nib.load(raw)
        cine = img4d.get_fdata().astype(np.float32)
        sp = img4d.header.get_zooms()[:3]
        gt = {}
        for ph in ("ED", "ES"):
            f = pdir / f"{pid}_frame{info[ph]:02d}_gt.nii.gz"
            gt[ph] = nib.load(f).get_fdata().astype(np.uint8) if f.exists() else None
        return cine, gt, sp, info
    (ied, led), (ies, les) = (_read_h5(f) for f in _h5_frames(pid))
    cine = np.stack([ied, ies], axis=-1)  # t=0 -> ED (ED=1), t=1 -> ES (ES=2)
    return cine, {"ED": led, "ES": les}, DEFAULT_SPACING, info


def norm01(a, lo=1, hi=99):
    p1, p2 = np.percentile(a, [lo, hi])
    return np.clip((a - p1) / (p2 - p1 + 1e-6), 0, 1)


def patients(root: Path):
    root = Path(root)
    found = sorted(p for p in root.glob("patient*") if p.is_dir()) if root.exists() else []
    if found:
        return found
    ids = sorted({f.name.split("_")[0] for f in VOL_DIR.glob("patient*_frame*.h5")})
    return [root / i for i in ids]
