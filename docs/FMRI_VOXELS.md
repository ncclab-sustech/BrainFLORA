# fMRI voxels

BrainFLORA uses the single-trial responses of [THINGS-fMRI](https://doi.org/10.25452/figshare.plus.20492835) (Hebart et al., 2023; betas_csv.zip, CC0). Each response vector holds a subset of the subject's voxels. Two subsets are released; both are built by [`utils/split_fmri.py`](../utils/split_fmri.py).

| Voxel set | Voxels | sub-01 | sub-02 | sub-03 | Used for |
| --- | --- | ---: | ---: | ---: | --- |
| `rois12` | union of V1, V2, V3, hV4, l/rOFA, l/rFFA, l/rEBA, l/rPPA | 6,036 | 5,944 | 5,238 | the paper and the released checkpoints |
| `visual` | union of the 29 visual ROI columns of the THINGS voxel metadata and 26 visual areas of the HCP-MMP (Glasser) atlas | 17,153 | 18,155 | 14,044 | released for further work; no BrainFLORA model is trained on it |

`visual` contains every `rois12` voxel. Both sets use ROI and atlas labels only: no voxel is selected by its reliability on the test set. Of the `visual` voxels, 3,154 / 3,377 / 1,547 have a test-set noise ceiling above 30 % (`rois12`: 1,589 / 1,641 / 800).

## Download

From [Hugging Face](https://huggingface.co/datasets/LidongYang/BrainFLORA):

```text
fmri_dataset/Preprocessed/sub-01 ... sub-03          # rois12, float64
fmri_dataset/Preprocessed_visual/sub-01 ... sub-03   # visual, float32 (1.9 GB)
```

Each subject folder holds:

| File | Shape | Content |
| --- | --- | --- |
| `train_responses.pkl` | (720, 12, V) | 720 training concepts × 12 images, sorted by image file name |
| `test_responses.pkl` | (100, 12, V) | 100 test images × 12 repetitions, images sorted by file name |
| `voxel_index.csv` | V rows | the voxel of each column (below) |

The responses are stored as float32 in THINGS-fMRI; the float64 of `Preprocessed` holds the same values. The training data of the two sets are equal on the `rois12` voxels. The 12 repetitions of a test image are in recording order in `Preprocessed_visual` and in another order in `Preprocessed`; the data loaders average them.

## Building the files

Download and unpack `betas_csv.zip` (43 GB) from [figshare](https://doi.org/10.25452/figshare.plus.20492835), then:

```bash
# rois12 (as in the paper)
python utils/split_fmri.py --betas-csv path/to/betas_csv --out data/fmri_dataset/Preprocessed

# visual
python utils/split_fmri.py --betas-csv path/to/betas_csv --out data/fmri_dataset/Preprocessed_visual \
    --voxel-set visual --dtype float32
```

## `voxel_index.csv`

| Column | Meaning |
| --- | --- |
| `column` | index along the last axis of the pickles |
| `voxel_id` | row of the voxel in `sub-XX_VoxelMetadata.csv` and `sub-XX_ResponseData.h5` of THINGS-fMRI |
| `voxel_x`, `voxel_y`, `voxel_z` | voxel indices in the subject's functional volume (see [concept localization](../visualization/concept_localization/README.md) for plotting them on a flat map) |
| `nc_singletrial`, `nc_testset` | noise ceiling in % of a single trial and of the test-set average, from THINGS-fMRI |
| `in_rois12` | 1 if the voxel is in the `rois12` set |
| `V1` ... `IT` | the 29 visual ROI labels of THINGS-fMRI (0/1) |
| `glasser-V1` ... `glasser-PH` | the 26 HCP-MMP visual areas (0/1) |

A voxel can carry several labels. Subsets of `visual` are selected with these columns, e.g. the `rois12` voxels of sub-01:

```python
import pickle, pandas as pd
index = pd.read_csv('data/fmri_dataset/Preprocessed_visual/sub-01/voxel_index.csv')
train = pickle.load(open('data/fmri_dataset/Preprocessed_visual/sub-01/train_responses.pkl', 'rb'))
rois12 = train[:, :, index.in_rois12.to_numpy() == 1]          # (720, 12, 6036)
```

<details>
<summary>Voxels per label in the visual set</summary>

| Label | sub-01 | sub-02 | sub-03 |
| --- | ---: | ---: | ---: |
| V1 | 1,049 | 1,104 | 839 |
| V2 | 774 | 988 | 660 |
| V3 | 762 | 830 | 663 |
| hV4 | 613 | 577 | 472 |
| VO1 | 287 | 226 | 218 |
| VO2 | 149 | 123 | 144 |
| LO1 (prf) | 349 | 465 | 333 |
| LO2 (prf) | 348 | 342 | 324 |
| TO1 | 369 | 364 | 318 |
| TO2 | 316 | 356 | 168 |
| V3b | 402 | 256 | 301 |
| V3a | 642 | 689 | 630 |
| lEBA / rEBA | 563 / 640 | 180 / 531 | 735 / 879 |
| lFFA / rFFA | 154 / 399 | 124 / 276 | 60 / 187 |
| lOFA / rOFA | 69 / 250 | 107 / 148 | 53 / 146 |
| lSTS / rSTS | 69 / 449 | 131 / 222 | 0 / 0 |
| lPPA / rPPA | 395 / 414 | 614 / 582 | 228 / 405 |
| lRSC / rRSC | 420 / 558 | 456 / 917 | 257 / 359 |
| lTOS / rTOS | 38 / 121 | 100 / 242 | 51 / 105 |
| lLOC / rLOC | 1,573 / 1,127 | 617 / 558 | 293 / 130 |
| IT | 4,145 | 3,720 | 3,022 |
| glasser-V1 | 2,211 | 2,536 | 1,878 |
| glasser-V2 | 1,817 | 2,071 | 1,719 |
| glasser-V3 | 1,167 | 1,267 | 1,084 |
| glasser-V4 | 667 | 820 | 676 |
| glasser-V3A / V3B | 357 / 52 | 300 / 58 | 329 / 33 |
| glasser-V6 / V6A / V7 | 245 / 130 / 176 | 258 / 178 / 195 | 227 / 132 / 163 |
| glasser-IPS1 | 155 | 136 | 106 |
| glasser-V8 | 256 | 373 | 306 |
| glasser-VVC / PIT / FFC | 807 / 184 / 815 | 654 / 258 / 799 | 711 / 207 / 650 |
| glasser-VMV1 / VMV2 / VMV3 | 371 / 135 / 99 | 415 / 141 / 112 | 265 / 90 / 93 |
| glasser-V3CD | 148 | 171 | 130 |
| glasser-LO1 / LO2 / LO3 | 133 / 129 / 208 | 138 / 146 / 241 | 106 / 144 / 182 |
| glasser-V4t / FST / MT / MST | 88 / 220 / 232 / 105 | 98 / 179 / 176 / 61 | 93 / 140 / 141 / 65 |
| glasser-PH | 536 | 672 | 378 |
| THINGS ROI labels, any | 12,098 | 11,713 | 8,820 |
| Glasser areas only | 5,055 | 6,442 | 5,224 |

sub-03 has no STS localizer voxels.

</details>

## Training on the visual set

The released checkpoints take `rois12` inputs zero-padded to 7,000. For the `visual` set, set `fmridataset.data_path` in `configs/config.yaml` to `Preprocessed_visual` and raise the input length from 7,000 to at least 18,155 in

- `data_preparing/fmri_datasets_joint_subjects.py` and `data_preparing/datasets_mixer.py` (`target_length`),
- `model/medformer_encoders.py` (`nn.Linear(7000, 8192)`, two places).

This setting is not trained or evaluated in the paper.
