#!/usr/bin/env python
"""Pre-compute the CLIP target features of the active configuration.

The dataset classes compute and cache the OpenCLIP ViT-H-14 image/text features the
first time they are created. This script triggers that once per modality and split
(with a single subject, which is enough because the features only depend on the
images), so that training runs started in parallel do not race for the cache.

    BRAINFLORA_CONFIG=configs/clean.yaml python utils/precompute_features.py
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--modalities", nargs="+", choices=["eeg", "meg", "fmri"], default=["eeg", "meg", "fmri"])
    args = parser.parse_args()

    from data_preparing.common import config_path, load_config, resolve_path, split_name

    cfg = load_config()
    print(f"config: {config_path()} (split: {split_name()})")
    for modality in args.modalities:
        if modality == "eeg":
            from data_preparing.eegdatasets import EEGDataset as Dataset

            data_path = cfg.eegdataset.data_path
        elif modality == "meg":
            from data_preparing.megdatasets_averaged import MEGDataset as Dataset

            data_path = cfg.megdataset.data_path
        else:
            from data_preparing.fmri_datasets_joint_subjects import fMRIDataset as Dataset

            data_path = cfg.fmridataset.data_path
        for train in (False, True):
            dataset = Dataset(resolve_path(data_path), subjects=["sub-01"], train=train)
            print(
                f"{modality} {'train' if train else 'test'}: {len(dataset.img)} images, "
                f"image features {tuple(dataset.img_features.shape)}, text features {tuple(dataset.text_features.shape)}"
            )
            del dataset


if __name__ == "__main__":
    main()
