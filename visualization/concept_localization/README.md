# Concept localization in the visual cortex (Fig. 10)

Code for Fig. 10 of the paper ([arXiv v3](https://arxiv.org/abs/2507.09747v3)). It shows where the fMRI encoder finds the
category concepts *animal*, *food* and *clothing* in the visual cortex of sub-01: integrated-gradient attribution maps,
drawn on the cortical flat map.

![Fig. 10](fig-concept_localization.jpg)

## From an input column to a voxel

The fMRI input of BrainFLORA is built by `utils/split_fmri.py`. It keeps the THINGS-fMRI voxels that belong to any of
12 visual ROIs (V1, V2, V3, hV4, l/rOFA, l/rFFA, l/rEBA, l/rPPA), in the row order of `sub-XX_VoxelMetadata.csv`.
The data loaders then zero-pad every vector to 7,000. So:

| Subject | Voxels (columns `0 … n-1`) | Padding (no voxel) |
|---|---|---|
| sub-01 | 6,036 | columns 6,036 – 6,999 |
| sub-02 | 5,944 | columns 5,944 – 6,999 |
| sub-03 | 5,238 | columns 5,238 – 6,999 |

No subject has more than 7,000 voxels, so no voxel is cut off.

`voxel_index/sub-XX_voxel_index.csv` gives, for every column, the THINGS-fMRI `voxel_id`, its indices `voxel_x/y/z` in
the subject's functional volume (2 mm voxels), and one 0/1 column per ROI. `fmri_voxel_index.py` writes these files
from the THINGS-fMRI single-trial tables
([figshare](https://plus.figshare.com/articles/dataset/THINGS-data_fMRI_Single_Trial_Responses_table_format_/20492835)).
We checked the mapping against the preprocessed data: column `j` holds exactly the betas of voxel `j` of the table.

To put any per-column map (attributions, weights) back into the brain:

```python
import numpy as np, pandas as pd, cortex

values = ...                                   # one value per input column, shape (7000,)
m = pd.read_csv("visualization/concept_localization/voxel_index/sub-01_voxel_index.csv")
cortex.db.__init__("/path/to/pycortex_filestore")
vol = np.full(cortex.db.get_xfm("S1", "align_auto").shape, np.nan, np.float32)   # (75, 91, 72)
vol[m.voxel_z, m.voxel_y, m.voxel_x] = values[: len(m)]
cortex.quickshow(cortex.Volume(vol, "S1", "align_auto"))   # or cortex.Volume(...) -> a NIfTI in the subject's space
```

The pycortex subjects `S1`, `S2`, `S3` (= sub-01, sub-02, sub-03) are in `pycortex_filestore.zip` of THINGS-data
([fMRI cortical surface flat maps, figshare 20496702](https://plus.figshare.com/articles/dataset/THINGS-data_fMRI_cortical_surface_flat_maps/20496702)).

## Reproduce Fig. 10

1. **Attribution maps** (GPU). Needs the preprocessed fMRI data and the released fMRI encoder
   `checkpoints/fmri_01-18_01-35_150.pth` from [Hugging Face](https://huggingface.co/datasets/LidongYang/BrainFLORA).

   ```bash
   python visualization/concept_localization/concept_attribution.py --subject sub-01 \
       --encoder checkpoints/fmri_01-18_01-35_150.pth --out outputs/concept_localization
   ```

   It writes `attributions.npz` (integrated gradients, images × concepts × voxels) and `group_zmaps.npz`. The z-maps
   of sub-01 used in the paper are included here (`sub-01_group_zmaps.npz`), so you can skip this step.

2. **Figure** (CPU; needs `pycortex` and the flat maps above).

   ```bash
   python visualization/concept_localization/plot_concept_localization.py \
       --pycortex-filestore /path/to/pycortex_filestore \
       --test-images data/fmri_dataset/images/test_images \
       --zmaps visualization/concept_localization/sub-01_group_zmaps.npz
   ```

   With the included z-maps this draws the figure of the paper, pixel for pixel (font: Latin Modern Sans, if installed).

**Method.** For a category *c* the score of the encoder output *f(x)* is
*s_c(x) = cos(f(x), t_c) − mean over the other categories c′ of cos(f(x), t_c′)*, with *t_c* the OpenCLIP ViT-H/14 text
embedding of "This picture is *c*". Integrated gradients of *s_c* (baseline: the subject's mean training response,
64 steps) are computed for all 100 test images. The group map of a category is the mean attribution over its member
images, z-scored against 300 random image sets of the same size. The flat map shows this z-map smoothed (Gaussian,
8 mm FWHM), set to 0 below 0 and divided by its maximum; the bars use the unsmoothed 10 % of voxels with the highest z.
