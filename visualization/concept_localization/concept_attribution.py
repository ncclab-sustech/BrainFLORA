#!/usr/bin/env python
"""Group attribution maps of category concepts for the fMRI encoder (Fig. 10 of the paper, arXiv v3), one subject.

1. A category's member images are the THINGS-fMRI test concepts that belong to it (assigned by name, CATS below).
2. Contrastive concept score of the released fMRI encoder:
       s_c(x) = cos(f(x), t_c) - mean_{c' != c} cos(f(x), t_c'),   t_c = OpenCLIP ViT-H/14 text embedding of "This picture is <c>".
   The script prints, per category, whether the encoder represents it (AUC of s_c between member and other test
   images >= 0.85, and member scores above the baseline with p < 0.01). Animal, food and clothing pass; Fig. 10 shows these.
3. Integrated gradients of s_c for all 100 test images (baseline: mean training response of the subject, 64 steps).
4. Group map of a category: mean attribution over its member images, z-scored against 300 random image sets of the
   same size (one random generator, seed 0, in the order of CATS).

Outputs in --out: attributions.npz (IG: images x concepts x voxels, S: scores, s0: baseline scores, names, concepts)
and group_zmaps.npz (one z-value per voxel and category; column j is voxel j of voxel_index/<subject>_voxel_index.csv).
The z-maps for sub-01 used in the paper are in this folder (sub-01_group_zmaps.npz), so the figure can be drawn without
running this script.

    python visualization/concept_localization/concept_attribution.py --subject sub-01 \
        --encoder checkpoints/fmri_01-18_01-35_150.pth --out outputs/concept_localization
"""
import argparse
import itertools
import os
import sys
from math import sqrt
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from scipy import stats

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
os.environ.setdefault("BRAINFLORA_NO_VALIDATION", "1")

CATS = {  # key in group_zmaps.npz: (text prompt, member test concepts)
    "animal": ("an animal", "alligator beaver butterfly chipmunk cow dragonfly hippopotamus horse iguana monkey rabbit starfish wasp"),  # "boa" is a feather boa in THINGS
    "food": ("food", "banana bean brownie cheese cookie donut dough fudge grape guacamole jam lasagna mango marshmallow peach pear pumpkin tamale"),
    "clothing": ("clothing", "dress kimono t-shirt uniform wig cufflink earring watch"),
    "vehicle": ("a vehicle", "bike boat bobsled bulldozer helicopter hovercraft"),
    "furniture": ("furniture", "bed bench chest1 coat_rack drawer"),
    "tool": ("a tool", "axe crank key pan spoon mousetrap"),
}
TARGET_LENGTH = 7000  # fMRI vectors are zero-padded to this length by the data loaders


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--subject", default="sub-01")
    ap.add_argument("--encoder", default=str(ROOT / "checkpoints/fmri_01-18_01-35_150.pth"), help="released single-modality fMRI encoder")
    ap.add_argument("--data-path", default=None, help="fMRI data folder (default: fmridataset.data_path of configs/config.yaml)")
    ap.add_argument("--out", default=str(ROOT / "outputs/concept_localization"))
    ap.add_argument("--steps", type=int, default=64)
    ap.add_argument("--perms", type=int, default=300)
    ap.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()

    from Retrieval.train_retrieval import build_dataset, default_data_path
    from data_preparing.common import create_openclip, resolve_path
    from model.medformer_encoders import fmri_encoder
    import open_clip

    dev = torch.device(args.device)
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    data_path = Path(resolve_path(args.data_path or default_data_path("fmri")))
    test = build_dataset("fmri", data_path, [args.subject], train=False)
    train = build_dataset("fmri", data_path, [args.subject], train=True)
    n_vox = int(test.data[0].shape[-1]); N = len(test)
    names = [os.path.basename(p).rsplit("_", 1)[0] for p in test.img[:N]]
    X = torch.stack([test[i][1] for i in range(N)]).float()
    base = F.pad(train.data[0].float().mean(0), (0, TARGET_LENGTH - n_vox))
    keys = list(CATS)
    members = {k: [names.index(n) for n in CATS[k][1].split()] for k in keys}
    assert all(not set(a) & set(b) for a, b in itertools.combinations(members.values(), 2))

    clip = create_openclip("ViT-H-14", str(dev))[0]
    with torch.no_grad():
        T = F.normalize(clip.encode_text(open_clip.tokenize([f"This picture is {CATS[k][0]}" for k in keys]).to(dev)).float(), dim=-1)
    del clip

    def contrastive(z):
        s = F.normalize(z.float(), dim=-1) @ T.T
        return s - (s.sum(1, keepdim=True) - s) / (s.shape[1] - 1)

    enc = fmri_encoder().to(dev).eval()
    enc.load_state_dict(torch.load(args.encoder, map_location=dev), strict=True)
    sid = lambda n: torch.full((n,), int(args.subject[-2:]), dtype=torch.long, device=dev)
    scores = lambda x: contrastive(enc(x.to(dev), sid(len(x))))
    with torch.no_grad():
        S = scores(X).cpu().numpy(); s0 = scores(base.unsqueeze(0)).cpu().numpy()[0]

    # integrated gradients (straight path from the baseline, Riemann sum at the right end points)
    IG = np.zeros((N, len(keys), n_vox), np.float32)
    alphas = torch.linspace(0, 1, args.steps + 1)[1:].view(-1, 1).to(dev); b = base.unsqueeze(0).to(dev)
    for i in range(N):
        x = X[i:i + 1].to(dev); path = (b + alphas * (x - b)).requires_grad_(True); s = scores(path)
        for c in range(len(keys)):
            g, = torch.autograd.grad(s[:, c].sum(), path, retain_graph=c < len(keys) - 1)
            IG[i, c] = (g.mean(0) * (x - b)[0])[:n_vox].cpu().numpy()
    IG = IG.astype(np.float16)
    np.savez_compressed(out / "attributions.npz", IG=IG, S=S, s0=s0, names=np.array(names), concepts=np.array(keys))
    IG = IG.astype(np.float32)
    print("integrated gradients: relative completeness error %.3f" % (np.abs(IG.sum(-1) - (S - s0)).mean() / np.abs(S - s0).mean()))

    print("Is the category represented by the encoder? (AUC >= 0.85 and score above baseline with p < 0.01)")
    for c, k in enumerate(keys):
        mem = members[k]; non = [i for i in range(N) if i not in mem]
        a, o = S[mem, c], S[non, c]
        auc = float(np.mean([(x > y) + 0.5 * (x == y) for x in a for y in o]))
        d = a - s0[c]; t = d.mean() / (d.std(ddof=1) / sqrt(len(d))); p = float(stats.t.sf(t, len(d) - 1))
        print(f"  {k:10s} n = {len(mem):2d} | AUC {auc:.2f} | above baseline {d.mean():+.3f} (p = {p:.1e}) | {'yes' if auc >= 0.85 and p < 0.01 else 'no'}")

    # group maps: one generator for all categories, in the order of CATS (reproduces the maps of the paper)
    rng = np.random.default_rng(0)
    zmaps = {}
    for c, k in enumerate(keys):
        mem = members[k]
        draws = np.stack([IG[rng.choice(N, len(mem), replace=False), c].mean(0) for _ in range(args.perms)])
        zmaps[k] = ((IG[mem, c].mean(0) - draws.mean(0)) / (draws.std(0) + 1e-12)).astype(np.float32)
    np.savez(out / "group_zmaps.npz", **zmaps)
    print("saved", out / "attributions.npz", "and", out / "group_zmaps.npz")


if __name__ == "__main__":
    main()
