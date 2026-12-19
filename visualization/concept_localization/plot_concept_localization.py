#!/usr/bin/env python
"""Fig. 10 of the paper (arXiv v3): where the category concepts are localized in the visual cortex (sub-01).

Per category (animal, food, clothing):
  top    : four test images of the category
  middle : the group attribution map (concept_attribution.py) on the cortical flat map of the subject. The z-map is
           smoothed in the volume (Gaussian, --fwhm mm), negative values are set to 0 and the map is divided by its maximum.
  bottom : share of every ROI's voxels that are among the 10 % of voxels with the highest (unsmoothed) group attribution,
           with the 95 % Wilson interval (chance: 10 %)
Drawn at the printed size (6.75 in wide), so the font sizes are the sizes on the page.

Needs pycortex and the THINGS-data flat maps ("fMRI cortical surface flat maps", figshare 20496702: unzip
pycortex_filestore.zip; subjects S1-S3 are sub-01..sub-03, transform align_auto).

    python visualization/concept_localization/plot_concept_localization.py \
        --pycortex-filestore /path/to/pycortex_filestore --test-images data/fmri_dataset/images/test_images
"""
import argparse
import glob
import os

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import cortex
import matplotlib.patheffects as pe
import matplotlib.pyplot as plt
from PIL import Image, ImageOps
from scipy.ndimage import gaussian_filter

HERE = os.path.dirname(os.path.abspath(__file__))
ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
ap.add_argument("--subject", default="sub-01")
ap.add_argument("--zmaps", default=os.path.join(HERE, "sub-01_group_zmaps.npz"), help="group_zmaps.npz of concept_attribution.py")
ap.add_argument("--voxel-index", default=None, help="default: voxel_index/<subject>_voxel_index.csv next to this script")
ap.add_argument("--pycortex-filestore", required=True)
ap.add_argument("--test-images", required=True, help="THINGS-fMRI test images folder (one sub-folder per concept)")
ap.add_argument("--out", default="fig-concept_localization")
ap.add_argument("--fwhm", type=float, default=8.0, help="smoothing of the displayed map, in mm")
args = ap.parse_args()

cortex.db.__init__(args.pycortex_filestore)
SUB = args.subject; S = "S" + str(int(SUB[-2:])); FRAC = 0.10
FWHM = args.fwhm; GAMMA = 1.0; VOX = 2.0; PCT = 100.0
ROIS = {"V1": ["V1"], "V2": ["V2"], "V3": ["V3"], "hV4": ["hV4"], "OFA": ["lOFA", "rOFA"], "FFA": ["lFFA", "rFFA"], "EBA": ["lEBA", "rEBA"], "PPA": ["lPPA", "rPPA"]}
CATS = [("Animal", "animal", ["iguana", "hippopotamus", "alligator", "beaver"]), ("Food", "food", ["brownie", "lasagna", "banana", "bean"]), ("Clothing", "clothing", ["kimono", "uniform", "cufflink", "dress"])]
Z = np.load(args.zmaps)
m = pd.read_csv(args.voxel_index or os.path.join(HERE, "voxel_index", f"{SUB}_voxel_index.csv")); n_vox = len(m)
assert len(Z["animal"]) == n_vox, "the z-maps and the voxel index belong to different subjects"
roi = {r: m[c].to_numpy().astype(bool).any(1) for r, c in ROIS.items()}
shape = cortex.db.get_xfm(S, "align_auto").shape
idx = (m.voxel_z.to_numpy(), m.voxel_y.to_numpy(), m.voxel_x.to_numpy())
seen = {os.path.basename(p).rsplit("_", 1)[0]: p for p in glob.glob(os.path.join(args.test_images, "*", "*"))}


def flat(values):
    vol = np.full(shape, np.nan, np.float32); vol[idx] = values
    return cortex.quickflat.make_flatmap_image(cortex.Volume(vol, S, "align_auto"), height=1024, sampler="nearest", nanmean=True)


def smooth_map(z):
    """Smoothed, rectified, max-normalised map: values at the voxels, and the flat-map image (trilinear sampling)."""
    sg = FWHM / 2.3548 / VOX
    vol = np.zeros(shape, np.float32); w = np.zeros(shape, np.float32); vol[idx] = z; w[idx] = 1
    # kernel-weighted sum of the z-scores divided by its standard deviation under independent voxels (sqrt of the sum
    # of the squared weights; the squared Gaussian is a Gaussian of width sg / sqrt(2)): a voxel at the border of the
    # mask, with few neighbours, is then not favoured, as it is with a plain local mean
    num, den = gaussian_filter(vol, sg), np.sqrt(gaussian_filter(w, sg / np.sqrt(2)))
    sm = np.where(den > 0.05 * den[idx].max(), num / np.maximum(den, 1e-6), 0).astype(np.float32)
    sm = np.clip(sm, 0, None); sm /= np.percentile(sm[idx], PCT); sm = np.clip(sm, 0, 1) ** GAMMA
    img, _ = cortex.quickflat.make_flatmap_image(cortex.Volume(sm, S, "align_auto"), height=1024, sampler="trilinear")
    return sm[idx], img


lab = np.zeros(n_vox, np.float32)
for k, r in enumerate(ROIS, 1):
    lab[roi[r]] = k
lab, ext = flat(lab)
curv, _ = cortex.quickflat.make_flatmap_image(cortex.db.get_surfinfo(S, "curvature"), height=1024)
ys, xs = np.where(np.nan_to_num(lab) > 0)
px = lambda v, lo, hi, n: lo + (hi - lo) * v / n
x0, x1 = px(xs.min() - 45, ext[0], ext[1], lab.shape[1]), px(xs.max() + 45, ext[0], ext[1], lab.shape[1])
y1, y0 = px(lab.shape[0] - (ys.min() - 35), ext[2], ext[3], lab.shape[0]), px(lab.shape[0] - (ys.max() + 35), ext[2], ext[3], lab.shape[0])
xx = np.linspace(ext[0], ext[1], lab.shape[1]); yy = np.linspace(ext[3], ext[2], lab.shape[0])
aspect = (x1 - x0) / (y1 - y0)

FS = 8
plt.rcParams.update({"font.family": ["Latin Modern Sans", "DejaVu Sans"], "font.size": FS, "pdf.fonttype": 42, "axes.linewidth": 0.5, "mathtext.fontset": "custom", "mathtext.rm": "Latin Modern Sans"})
W = 6.75; L, gap = 0.42, 0.16                     # three columns (categories): images on top, flat map, ROI profile
Wc = (W - L - 0.06 - 2 * gap) / 3; Hm = Wc / aspect
s = (Wc - 3 * 0.035) / 4                            # thumbnail size
Ht, Hb, Hl = 0.24, 1.0, 0.52                        # title, bar chart, bottom legends
H = Ht + s + 0.07 + Hm + 0.1 + Hb + 0.34 + Hl
fig = plt.figure(figsize=(W, H))
# Colour scheme of the published figure (blue flat maps, RdBu_r): voxels that are not removed are blue, the removed
# voxels run from white to dark red with their z-score.
BLUE = plt.cm.RdBu_r(0.14); RED = plt.cm.RdBu_r(0.88); GREY = "#a9b0b8"; BAR = plt.cm.RdBu_r(0.2)
cmap = plt.cm.RdBu_r; VMIN, VMAX = 0.0, 1.0
print("figure %.2f x %.2f in, flat-map aspect %.2f, thumbnails %.2f in" % (W, H, aspect, s))
y_img = H - Ht - s; y_map = y_img - 0.07 - Hm; y_bar = y_map - 0.1 - Hb
for c, (title, key, examples) in enumerate(CATS):
    z = Z[key]; k = int(round(FRAC * n_vox)); mask = np.argsort(-z)[:k]
    xc = L + c * (Wc + gap)
    fig.text((xc + Wc / 2) / W, 1 - 0.115 / H, title, ha="center", va="center", fontsize=FS + 1, fontweight="bold")
    for j, name in enumerate(examples):
        ax = fig.add_axes([(xc + j * (s + 0.035)) / W, y_img / H, s / W, s / H])
        ax.imshow(ImageOps.fit(Image.open(seen[name]).convert("RGB"), (300, 300), Image.LANCZOS)); ax.set_xticks([]); ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_linewidth(0.3); sp.set_color("#737373")
    ax = fig.add_axes([xc / W, y_map / H, Wc / W, Hm / H])
    sv, img = smooth_map(z)
    allv, _ = flat(np.ones(n_vox, np.float32))
    img = np.where(np.isfinite(allv), img, np.nan)
    ms = np.argsort(-sv)[:k]
    print(title, "FWHM %g mm: share of the removed (raw top-10%%) voxels inside the smoothed top-10%% %.2f, top-20%% %.2f, top-30%% %.2f | voxels above 0.5: %.3f | mean smoothed value of removed voxels %.2f vs all %.2f"
          % (FWHM, np.isin(mask, ms).mean(), np.isin(mask, np.argsort(-sv)[:2 * k]).mean(), np.isin(mask, np.argsort(-sv)[:3 * k]).mean(), (sv > 0.5).mean(), sv[mask].mean(), sv.mean()))
    ax.imshow((curv > 0).astype(float), cmap="gray", vmin=-2.2, vmax=1.6, extent=ext, interpolation="bilinear")
    im = ax.imshow(np.ma.masked_invalid(img), cmap=cmap, vmin=VMIN, vmax=VMAX, extent=ext, interpolation="bilinear")
    for kk, rn in enumerate(ROIS, 1):
        rm = (np.nan_to_num(lab) == kk).astype(float)
        ax.contour(xx, yy, gaussian_filter(rm, 3.0), levels=[0.5], colors="white", linewidths=0.35, alpha=0.6)
        if rn not in ("V2", "V3"):
            for side in (xx < 0, xx > 0):
                yi, xi = np.where(rm[:, side] > 0)
                if len(xi) > 150:
                    ax.text(xx[side][xi].mean(), yy[yi].mean(), rn, fontsize=FS - 1.5, ha="center", va="center", color="white", fontweight="bold",
                            path_effects=[pe.withStroke(linewidth=1.3, foreground="#0b2a4a")])
    ax.set_xlim(x0, x1); ax.set_ylim(y0, y1); ax.set_xticks([]); ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_visible(False)
    ax = fig.add_axes([(xc + 0.04) / W, y_bar / H, (Wc - 0.08) / W, Hb / H])
    # share of every ROI's voxels that belong to the top-10% set (chance: 10 %), with the 95 % Wilson interval
    n_r = np.array([roi[rn].sum() for rn in ROIS]); x_r = np.array([roi[rn][mask].sum() for rn in ROIS]); p = x_r / n_r; zc = 1.96
    cen = (p + zc ** 2 / (2 * n_r)) / (1 + zc ** 2 / n_r); hw = zc * np.sqrt(p * (1 - p) / n_r + zc ** 2 / (4 * n_r ** 2)) / (1 + zc ** 2 / n_r)
    ax.bar(range(len(ROIS)), 100 * p, width=0.7, color=BAR, linewidth=0)
    ax.errorbar(range(len(ROIS)), 100 * p, yerr=[100 * (p - (cen - hw)), 100 * (cen + hw - p)], fmt="none", ecolor="#1a1a1a", elinewidth=0.6, capsize=1.6, capthick=0.6)
    ax.axhline(100 * FRAC, color="#1a1a1a", lw=0.6, ls=(0, (4, 3)))
    ax.set_xticks(range(len(ROIS)), list(ROIS), fontsize=FS - 0.5); ax.set_ylim(0, 36); ax.set_yticks([0, 10, 20, 30], ["0", "10", "20", "30"] if c == 0 else [])
    ax.tick_params(length=2, width=0.5, pad=1.5); ax.spines[["top", "right"]].set_visible(False)
    if c == 0:
        ax.set_ylabel("Voxels of the ROI\nin the top 10% (%)", fontsize=FS, labelpad=1)
    print(title, "ROI size", n_r, "in top-10%", x_r, "share %", np.round(100 * p, 1), "CI", np.round(100 * (cen - hw), 1), np.round(100 * (cen + hw), 1))
fig.text(0.03, (y_img + s / 2) / H, "Test\nimages", rotation=90, ha="center", va="center", fontsize=FS, linespacing=1.0)
fig.text(0.022, (y_map + Hm / 2) / H, "Group attribution map", rotation=90, ha="center", va="center", fontsize=FS)
cax = fig.add_axes([(L + 0.25) / W, 0.3 / H, 1.5 / W, 0.075 / H])
cb = fig.colorbar(im, cax=cax, orientation="horizontal"); cb.set_ticks([0, 0.5, 1]); cb.ax.tick_params(labelsize=FS - 0.5, length=2, width=0.5, pad=1.5)
cb.set_label("Group attribution (smoothed, max = 1)", fontsize=FS, labelpad=1.5); cb.outline.set_linewidth(0.4)
bx = L + Wc + gap + 0.2
fig.lines.append(plt.Line2D([bx / W, (bx + 0.3) / W], [0.34 / H, 0.34 / H], transform=fig.transFigure, color="#1a1a1a", lw=0.6, ls=(0, (4, 3))))
fig.text((bx + 0.36) / W, 0.34 / H, "chance level (10%)", fontsize=FS, va="center")
fig.lines.append(plt.Line2D([(bx + 1.75) / W] * 2, [0.29 / H, 0.39 / H], transform=fig.transFigure, color="#1a1a1a", lw=0.6))
for yy_ in (0.29, 0.39):
    fig.lines.append(plt.Line2D([(bx + 1.72) / W, (bx + 1.78) / W], [yy_ / H] * 2, transform=fig.transFigure, color="#1a1a1a", lw=0.6))
fig.text((bx + 1.86) / W, 0.34 / H, "95% interval", fontsize=FS, va="center")
for e in ("pdf", "png"):
    fig.savefig(f"{args.out}.{e}", dpi=300)
print("saved", f"{args.out}.pdf", f"{args.out}.png")
