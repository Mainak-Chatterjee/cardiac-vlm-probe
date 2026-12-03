"""Make cine loops + quantitative cine graphs for every ACDC patient.

Outputs per patient (outputs/cine/<pid>/):
  cine_mid.gif          mid-ventricular short-axis cine loop
  cine_mosaic.mp4       base / mid / apex loops side by side
  cine_graph.png        LV blood-pool area vs. time (mid slice) + per-sector wall thickening
  bullseye.png          18-segment (6 sectors x base/mid/apex) systolic wall-thickening map
And a table outputs/cine/metrics.csv with EF, volumes, segmental thickening.

Labels in ACDC GT: 1=RV, 2=myocardium, 3=LV cavity.
"""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
import imageio.v2 as imageio
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy import ndimage as ndi
from tqdm import tqdm
from common import load, norm01, patients

NSEC = 6
SECTOR_NAMES = ["anterior", "anteroseptal", "inferoseptal", "inferior", "inferolateral", "anterolateral"]


def lv_slices(gt_ed):
    z = [k for k in range(gt_ed.shape[2]) if (gt_ed[..., k] == 3).sum() > 20]
    if not z:
        return []
    return [z[0], z[len(z) // 2], z[-1]]  # base, mid, apex (ACDC: z increases base->apex)


def sector_thickness(seg2d, sp):
    """Mean myocardial thickness (mm) in NSEC angular sectors around the LV centroid.
    thickness ~= myocardial area in sector / mid-wall arc length in sector."""
    lv, myo = seg2d == 3, seg2d == 2
    if lv.sum() < 10 or myo.sum() < 10:
        return np.full(NSEC, np.nan)
    cy, cx = ndi.center_of_mass(lv | myo)
    yy, xx = np.nonzero(myo)
    dy, dx = (yy - cy) * sp[0], (xx - cx) * sp[1]
    ang = (np.arctan2(dy, dx) + 2 * np.pi) % (2 * np.pi)
    r = np.hypot(dy, dx)
    sec = (ang / (2 * np.pi / NSEC)).astype(int).clip(0, NSEC - 1)
    out = np.full(NSEC, np.nan)
    for s in range(NSEC):
        m = sec == s
        if m.sum() < 3:
            continue
        area = m.sum() * sp[0] * sp[1]
        arc = np.median(r[m]) * (2 * np.pi / NSEC)
        out[s] = area / max(arc, 1e-3)
    return out


def lv_area_curve(cine_slice, lv_mask_ed, sp):
    """Label-free LV blood-pool area over time: Otsu-like threshold inside a dilated ED LV ROI."""
    roi = ndi.binary_dilation(lv_mask_ed, iterations=6)
    areas = []
    for t in range(cine_slice.shape[-1]):
        fr = cine_slice[..., t]
        v = fr[roi]
        thr = (np.percentile(v, 30) + np.percentile(v, 95)) / 2
        bright = (fr > thr) & roi
        lab, n = ndi.label(bright)
        if n == 0:
            areas.append(0.0); continue
        cy, cx = map(int, ndi.center_of_mass(lv_mask_ed))
        k = lab[cy, cx] if lab[cy, cx] > 0 else np.argmax(np.bincount(lab.ravel())[1:]) + 1
        areas.append((lab == k).sum() * sp[0] * sp[1])
    return np.array(areas)


def bullseye(ax, vals, title):
    """vals: (3, NSEC) rings base(outer)->apex(inner)."""
    cmap, norm = plt.cm.RdYlGn, plt.Normalize(-0.1, 0.8)
    for ring in range(3):
        r_out, r_in = 3 - ring, 2 - ring
        for s in range(NSEC):
            v = vals[ring, s]
            th0 = np.deg2rad(60 + s * 60)
            ax.bar(th0 + np.deg2rad(30), r_out - r_in, width=np.deg2rad(60), bottom=r_in,
                   color="lightgrey" if np.isnan(v) else cmap(norm(v)), edgecolor="k", lw=0.8)
    ax.set_axis_off(); ax.set_title(title, fontsize=9)
    plt.colorbar(plt.cm.ScalarMappable(norm=norm, cmap=cmap), ax=ax, fraction=0.04,
                 label="systolic wall thickening (ES-ED)/ED")


def process(pdir, out_root, fps):
    cine, gt, sp, info = load(pdir)
    pid = pdir.name
    od = out_root / pid; od.mkdir(parents=True, exist_ok=True)
    if gt["ED"] is None or gt["ES"] is None:
        return None
    zs = lv_slices(gt["ED"])
    if len(zs) < 3:
        return None
    vis = norm01(cine)
    T = cine.shape[-1]

    # --- cine loops ---
    mid = zs[1]
    frames = [(np.rot90(vis[..., mid, t]) * 255).astype(np.uint8) for t in range(T)]
    imageio.mimsave(od / "cine_mid.gif", frames, duration=1 / fps, loop=0)
    mosaic = [np.concatenate([np.rot90(vis[..., z, t]) for z in zs], axis=1) for t in range(T)]
    mosaic = [(m * 255).astype(np.uint8) for m in mosaic]
    pad = lambda a: np.pad(a, ((0, a.shape[0] % 2), (0, a.shape[1] % 2)))
    imageio.mimsave(od / "cine_mosaic.mp4", [pad(m) for m in mosaic], fps=fps, macro_block_size=1)

    # --- global function from GT ---
    vox = float(np.prod(sp)) / 1000.0  # ml
    edv = (gt["ED"] == 3).sum() * vox; esv = (gt["ES"] == 3).sum() * vox
    ef = 100 * (edv - esv) / max(edv, 1e-6)
    myo_mass = (gt["ED"] == 2).sum() * vox * 1.05

    # --- segmental thickening ---
    thick = np.full((3, NSEC), np.nan)
    for i, z in enumerate(zs):
        t_ed = sector_thickness(gt["ED"][..., z], sp)
        t_es = sector_thickness(gt["ES"][..., z], sp)
        thick[i] = (t_es - t_ed) / t_ed

    # --- cine graph ---
    curve = lv_area_curve(cine[..., mid, :], gt["ED"][..., mid] == 3, sp)
    fig = plt.figure(figsize=(11, 3.6))
    ax1 = fig.add_subplot(1, 3, 1)
    ax1.plot(np.arange(T), curve, "-o", ms=3)
    ax1.axvline(info["ED"] - 1, ls="--", c="g", label="ED"); ax1.axvline(info["ES"] - 1, ls="--", c="r", label="ES")
    ax1.set_xlabel("frame"); ax1.set_ylabel("LV blood-pool area (mm$^2$)"); ax1.legend(fontsize=7)
    ax1.set_title(f"{pid} [{info['Group']}]  EF={ef:.0f}%", fontsize=9)
    ax2 = fig.add_subplot(1, 3, 2)
    for i, nm in enumerate(["base", "mid", "apex"]):
        ax2.plot(SECTOR_NAMES, thick[i], "-o", label=nm)
    ax2.axhline(0.3, c="grey", ls=":", lw=1)
    ax2.set_ylabel("wall thickening"); ax2.tick_params(axis="x", rotation=45, labelsize=7); ax2.legend(fontsize=7)
    ax3 = fig.add_subplot(1, 3, 3, projection="polar")
    bullseye(ax3, thick, "18-segment thickening")
    fig.tight_layout(); fig.savefig(od / "cine_graph.png", dpi=200); plt.close(fig)

    fig = plt.figure(figsize=(4, 4)); bullseye(fig.add_subplot(projection="polar"), thick, pid)
    fig.savefig(od / "bullseye.png", dpi=200, bbox_inches="tight"); plt.close(fig)

    row = dict(pid=pid, group=info["Group"], EDV=edv, ESV=esv, EF=ef, myo_mass_g=myo_mass,
               min_thickening=np.nanmin(thick), mean_thickening=np.nanmean(thick),
               n_hypokinetic=int(np.nansum(thick < 0.3)))
    for i, lvl in enumerate(["base", "mid", "apex"]):
        for s, nm in enumerate(SECTOR_NAMES):
            row[f"th_{lvl}_{nm}"] = thick[i, s]
    return row


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/ACDC/database/training")
    ap.add_argument("--out", default="outputs/cine")
    ap.add_argument("--fps", type=int, default=12)
    ap.add_argument("--groups", default="MINF,NOR", help="comma list or ALL")
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    rows = []
    for p in tqdm(patients(Path(a.data))):
        from common import read_info
        g = read_info(p)["Group"]
        if a.groups != "ALL" and g not in a.groups.split(","):
            continue
        r = process(p, out, a.fps)
        if r: rows.append(r)
    df = pd.DataFrame(rows); df.to_csv(out / "metrics.csv", index=False)
    print(df.groupby("group")[["EF", "min_thickening", "mean_thickening", "n_hypokinetic"]].describe().T)
