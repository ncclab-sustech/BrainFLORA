'''
@File    :   split_fmri.py
@Time    :   2025/07/13 16:18:44
@Author  :   DongyangLi
@Version :   2.0
@Desc    :   Build the fMRI inputs of BrainFLORA from the THINGS-fMRI single-trial responses
             (figshare 10.25452/figshare.plus.20492835, betas_csv.zip, CC0).

Two voxel sets are available (see docs/FMRI_VOXELS.md):

  rois12  the voxels of the paper: union of V1, V2, V3, hV4 and the category-selective rOFA/lOFA,
          rFFA/lFFA, rEBA/lEBA, rPPA/lPPA (6,036 / 5,944 / 5,238 voxels for sub-01/02/03).
  visual  all visual voxels: union of the 29 visual ROI columns of sub-XX_VoxelMetadata.csv and the
          26 visual areas of the HCP-MMP (Glasser) atlas (17,153 / 18,155 / 14,044 voxels).
          It contains every rois12 voxel. The selection uses ROI labels only, no reliability threshold.

For each subject the script writes, under <out>/sub-XX/:
  train_responses.pkl  (720 concepts, 12 images, V voxels): training images sorted by file name
  test_responses.pkl   (100 images, 12 repetitions, V voxels): test images sorted by file name
  voxel_index.csv      one row per voxel column: voxel id, voxel coordinates, ROI and atlas labels

Training trials are in the order of the released rois12 pickles. The 12 repetitions of a test image
are in recording order; the released pickles have them in another order, which does not matter since
the data loader averages them.

    python utils/split_fmri.py --betas-csv data/THINGS_fMRI/betas_csv --out data/fmri_dataset/Preprocessed
    python utils/split_fmri.py --betas-csv data/THINGS_fMRI/betas_csv --out data/fmri_dataset/Preprocessed_visual \
        --voxel-set visual --dtype float32
'''

import argparse
import os
import pickle
from os.path import join as pjoin

import h5py
import numpy as np
import pandas as pd

# ROIs of the paper (voxel set "rois12")
ROI_COLUMNS = [
    'V1', 'V2', 'V3', 'hV4',
    'rOFA', 'lOFA',
    'rFFA', 'lFFA',
    'rEBA', 'lEBA',
    'rPPA', 'lPPA'
]

# All visual ROI columns of sub-XX_VoxelMetadata.csv: retinotopic areas, then category-selective areas
VISUAL_ROI_COLUMNS = [
    'V1', 'V2', 'V3', 'hV4', 'VO1', 'VO2', 'LO1 (prf)', 'LO2 (prf)', 'TO1', 'TO2', 'V3b', 'V3a',
    'lEBA', 'rEBA', 'lFFA', 'rFFA', 'lOFA', 'rOFA', 'lSTS', 'rSTS', 'lPPA', 'rPPA',
    'lRSC', 'rRSC', 'lTOS', 'rTOS', 'lLOC', 'rLOC', 'IT'
]

# HCP-MMP (Glasser) areas of the five visual sections: primary visual, early visual,
# dorsal stream visual, ventral stream visual and MT+ complex
GLASSER_VISUAL = [
    'V1', 'V2', 'V3', 'V4', 'V3A', 'V3B', 'V6', 'V6A', 'V7', 'IPS1', 'V8', 'VVC', 'PIT', 'FFC',
    'VMV1', 'VMV2', 'VMV3', 'V3CD', 'LO1', 'LO2', 'LO3', 'V4t', 'FST', 'MT', 'MST', 'PH'
]

REPEATS_PER_STIMULUS = 12
INFO_COLUMNS = ['voxel_id', 'voxel_x', 'voxel_y', 'voxel_z', 'nc_singletrial', 'nc_testset']


def load_voxels(betas_csv, sub):
    """Voxel metadata with boolean ROI and Glasser columns."""
    glasser = [f'glasser-{a}' for a in GLASSER_VISUAL]
    labels = VISUAL_ROI_COLUMNS + glasser
    vox = pd.read_csv(pjoin(betas_csv, f'sub-{sub}_VoxelMetadata.csv'),
                      usecols=lambda c: c in INFO_COLUMNS or c in labels)
    for c in labels:
        if c not in vox:                      # an atlas area without voxels in this subject
            vox[c] = False
    vox[labels] = vox[labels].fillna(0).astype(bool)
    return vox


def select_voxels(vox, voxel_set):
    """Boolean mask over the rows of the voxel metadata."""
    rois12 = vox[ROI_COLUMNS].any(axis=1).to_numpy()
    if voxel_set == 'rois12':
        return rois12
    glasser = [f'glasser-{a}' for a in GLASSER_VISUAL]
    visual = vox[VISUAL_ROI_COLUMNS].any(axis=1).to_numpy() | vox[glasser].any(axis=1).to_numpy()
    assert visual[rois12].all()
    return visual


def load_responses(betas_csv, sub, vox, pick):
    """Responses of the picked voxels, (n_voxels, n_trials), read block by block from the HDF5 table."""
    f = h5py.File(pjoin(betas_csv, f'sub-{sub}_ResponseData.h5'), 'r')['ResponseData']
    voxel_id = f['block1_values'][:, 0]
    if not np.array_equal(voxel_id, vox['voxel_id'].to_numpy()):
        raise ValueError(f'sub-{sub}: the voxels of ResponseData.h5 and VoxelMetadata.csv differ')
    rows = np.flatnonzero(pick)
    betas = f['block0_values']
    out = np.empty((len(rows), betas.shape[1]), np.float32)
    for a in range(0, len(rows), 2048):
        r = rows[a:a + 2048]
        out[a:a + len(r)] = betas[r[0]:r[-1] + 1][r - r[0]]
    return out


def split_and_sort_data(responses_pick, stimdata, sub):
    """Split responses into train/test based on trial type and sort by stimulus."""
    required_columns = {'trial_type', 'stimulus'}
    if not required_columns.issubset(stimdata.columns):
        raise ValueError('stimdata must contain "trial_type" and "stimulus" columns.')
    if len(stimdata) != responses_pick.shape[1]:
        raise ValueError(f'sub-{sub}: {len(stimdata)} trials in StimulusMetadata.csv, '
                         f'{responses_pick.shape[1]} in ResponseData.h5')

    masks = {
        'train': stimdata['trial_type'] == 'train',
        'test': stimdata['trial_type'] == 'test'
    }

    sorted_data = {}

    for key, mask in masks.items():
        data = responses_pick[:, mask]
        stimuli = stimdata['stimulus'][mask].values
        # stable: the 12 repetitions of a test image stay in recording order (the data loader averages them)
        sorted_indices = np.argsort(stimuli, kind='stable')

        sorted_data[key] = data[:, sorted_indices].transpose()
        sorted_data[key] = sorted_data[key].reshape(-1, REPEATS_PER_STIMULUS, sorted_data[key].shape[1])
        print(f"Subject {sub}: {key} data shape after sorting and reshaping: {sorted_data[key].shape}")

    return sorted_data


def voxel_index(vox, pick):
    """One row per voxel column of the pickles."""
    d = vox[pick].reset_index(drop=True)
    glasser = [f'glasser-{a}' for a in GLASSER_VISUAL]
    index = pd.DataFrame({'column': np.arange(len(d))})
    for c in INFO_COLUMNS:
        index[c] = d[c].to_numpy()
    index['in_rois12'] = d[ROI_COLUMNS].any(axis=1).astype(int).to_numpy()
    for c in VISUAL_ROI_COLUMNS + glasser:
        index[c] = d[c].astype(int).to_numpy()
    return index


def save_to_pickle(data, filepath):
    """Save data to a pickle file."""
    with open(filepath, 'wb') as f:
        pickle.dump(data, f)
    print(f"Saved data to {filepath}")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--betas-csv', default=pjoin('./data/THINGS_fMRI/THINGS_fMRI_Single_Trial_table', 'betas_csv'),
                        help='unpacked betas_csv.zip of THINGS-fMRI')
    parser.add_argument('--out', default='./data/fmri_dataset/Preprocessed')
    parser.add_argument('--subjects', nargs='+', default=['01', '02', '03'])
    parser.add_argument('--voxel-set', choices=['rois12', 'visual'], default='rois12')
    parser.add_argument('--dtype', choices=['float64', 'float32'], default='float64',
                        help='the responses are stored as float32; float64 matches the released rois12 pickles')
    args = parser.parse_args()

    for sub in args.subjects:
        print(f"\nProcessing Subject: {sub}")
        vox = load_voxels(args.betas_csv, sub)
        stimdata = pd.read_csv(pjoin(args.betas_csv, f'sub-{sub}_StimulusMetadata.csv'))
        pick = select_voxels(vox, args.voxel_set)
        print(f"Selected voxels ({args.voxel_set}): {pick.sum()}")

        responses_pick = load_responses(args.betas_csv, sub, vox, pick).astype(args.dtype)
        sorted_data = split_and_sort_data(responses_pick, stimdata, sub)

        output_dir = pjoin(args.out, f'sub-{sub}')
        os.makedirs(output_dir, exist_ok=True)
        save_to_pickle(sorted_data['train'], pjoin(output_dir, 'train_responses.pkl'))
        save_to_pickle(sorted_data['test'], pjoin(output_dir, 'test_responses.pkl'))
        voxel_index(vox, pick).to_csv(pjoin(output_dir, 'voxel_index.csv'), index=False)
        print(f"Finished processing Subject: {sub}\n{'-'*50}")


if __name__ == '__main__':
    main()
