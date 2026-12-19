#!/usr/bin/env python
"""Write the voxel behind every column of the fMRI input, for each THINGS-fMRI subject.

``utils/split_fmri.py`` keeps the voxels that belong to any of the 12 visual ROIs in ``ROI_COLUMNS``, in the row
order of ``sub-XX_VoxelMetadata.csv``, and the data loaders zero-pad each vector to 7,000. So column ``j`` of the
input is the ``j``-th selected row of the voxel table, and columns from the number of selected voxels on are padding:

    sub-01: 6,036 voxels    sub-02: 5,944 voxels    sub-03: 5,238 voxels

The output ``sub-XX_voxel_index.csv`` has one row per voxel: ``column`` (position in the input), ``voxel_id``,
``voxel_x/y/z`` (indices in the subject's functional volume, 2 mm voxels, used as ``volume[z, y, x]`` with pycortex
transform ``align_auto``) and one 0/1 column per ROI.

    python visualization/concept_localization/fmri_voxel_index.py \
        --betas-csv data/THINGS_fMRI/THINGS_fMRI_Single_Trial_table/betas_csv \
        --out visualization/concept_localization/voxel_index
"""
import argparse
import os

import pandas as pd

ROI_COLUMNS = ['V1', 'V2', 'V3', 'hV4', 'rOFA', 'lOFA', 'rFFA', 'lFFA', 'rEBA', 'lEBA', 'rPPA', 'lPPA']  # as in utils/split_fmri.py


def voxel_index(voxel_metadata_csv):
    vox = pd.read_csv(voxel_metadata_csv, usecols=['voxel_id', 'voxel_x', 'voxel_y', 'voxel_z'] + ROI_COLUMNS)
    pick = vox[vox[ROI_COLUMNS].any(axis=1)].reset_index(drop=True)
    pick.insert(0, 'column', range(len(pick)))
    pick[ROI_COLUMNS] = pick[ROI_COLUMNS].astype(int)
    return pick


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--betas-csv', required=True, help='THINGS-fMRI single-trial folder with sub-XX_VoxelMetadata.csv')
    ap.add_argument('--subjects', nargs='+', default=['sub-01', 'sub-02', 'sub-03'])
    ap.add_argument('--out', default=os.path.join(os.path.dirname(__file__), 'voxel_index'))
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    for sub in args.subjects:
        table = voxel_index(os.path.join(args.betas_csv, f'{sub}_VoxelMetadata.csv'))
        if len(table) > 7000:
            print(f'warning: {sub} has {len(table)} voxels; the data loaders keep only the first 7,000')
        path = os.path.join(args.out, f'{sub}_voxel_index.csv')
        table.to_csv(path, index=False)
        print(f'{sub}: {len(table)} voxels -> {path}')


if __name__ == '__main__':
    main()
