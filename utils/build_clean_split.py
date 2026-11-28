#!/usr/bin/env python
"""Build the concept-disjoint ("clean") split used by ``configs/clean.yaml``.

The split used in the paper re-arranged the THINGS-MEG *training* trials so that
THINGS-MEG shares the THINGS-EEG2 train/test concepts, and it kept the original
THINGS-fMRI split, whose 100 test concepts are also training concepts. In joint
training, test concepts of one modality were therefore seen through another.

The clean split keeps every dataset's own test set and only removes concepts from
the training sets:

* THINGS-EEG2  - test: the 200 original test concepts (80 repetitions each).
* THINGS-MEG   - test: the 200 original test images (12 repetitions each).
* THINGS-fMRI  - test: the 100 original test images (12 repetitions each).
* training     - every concept that is a test concept of *any* of the three
                 datasets is removed from *all three* training sets.

Two sub-commands:

``manifest``  writes ``splits/clean_exclude_concepts.txt`` and ``splits/clean.json``
              from the image folders of the three datasets.

``meg``       rebuilds THINGS-MEG with its original split from the official
              pre-processed epochs (``preprocessed_P{1..4}-epo.fif`` of ds004212):
              ``<out>/preprocessed_orig/sub-0X/preprocessed_meg_{training,test}.pkl``
              and ``<out>/images_set_orig/{training_images,test_images}``.
              Same pre-processing as the paper data (crop to 0-1 s, nothing else);
              the training file holds all 1,854 concepts x 12 images, the test file
              200 images x 12 repetitions. Held-out concepts are removed when the
              data are loaded (``split.exclude_concepts_file``), not here.
"""

from __future__ import annotations

import argparse
import json
import os
import pickle
import re
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def strip_prefix(name: str) -> str:
    return re.sub(r"^\d+_", "", name)


def list_dirs(path: Path) -> list[str]:
    return sorted(d for d in os.listdir(path) if (path / d).is_dir())


def list_images(path: Path) -> list[str]:
    return sorted(f for f in os.listdir(path) if f.lower().endswith((".jpg", ".jpeg", ".png")))


# ---------------------------------------------------------------------------
# manifest
# ---------------------------------------------------------------------------

def build_manifest(args: argparse.Namespace) -> None:
    def concepts(path: Path) -> list[str]:
        return sorted(strip_prefix(d) for d in list_dirs(path))

    eeg_train, eeg_test = concepts(args.eeg_images / "training_images"), concepts(args.eeg_images / "test_images")
    meg_train = concepts(args.meg_images / "training_images")
    meg_test = concepts(args.meg_images / "test_images")
    fmri_train, fmri_test = concepts(args.fmri_images / "train_images"), concepts(args.fmri_images / "test_images")

    excluded = sorted(set(eeg_test) | set(meg_test) | set(fmri_test))
    held = set(excluded)
    manifest = {
        "name": "clean",
        "rule": "A concept that is a test concept of any dataset is removed from every training set.",
        "test_concepts": {"eeg": eeg_test, "meg": meg_test, "fmri": fmri_test},
        "excluded_from_training": excluded,
        "train_concepts": {
            "eeg": [c for c in eeg_train if c not in held],
            "meg": [c for c in meg_train if c not in held],
            "fmri": [c for c in fmri_train if c not in held],
        },
        "counts": {
            "excluded": len(excluded),
            "eeg": {"train_before": len(eeg_train), "train_after": sum(c not in held for c in eeg_train), "test": len(eeg_test)},
            "meg": {"train_before": len(meg_train), "train_after": sum(c not in held for c in meg_train), "test": len(meg_test)},
            "fmri": {"train_before": len(fmri_train), "train_after": sum(c not in held for c in fmri_train), "test": len(fmri_test)},
        },
    }
    for modality in ("eeg", "meg", "fmri"):
        overlap = set(manifest["train_concepts"][modality]) & held
        assert not overlap, f"{modality}: training concepts overlap test concepts: {sorted(overlap)[:5]}"

    args.out.mkdir(parents=True, exist_ok=True)
    header = (
        "# Concepts removed from every training set by configs/clean.yaml.\n"
        "# Union of the THINGS-EEG2, THINGS-MEG and THINGS-fMRI test concepts.\n"
        "# Written by utils/build_clean_split.py manifest.\n"
    )
    (args.out / "clean_exclude_concepts.txt").write_text(header + "\n".join(excluded) + "\n", encoding="utf-8")
    (args.out / "clean.json").write_text(json.dumps(manifest, indent=1) + "\n", encoding="utf-8")
    print(json.dumps(manifest["counts"], indent=2))
    print(f"Wrote {args.out / 'clean_exclude_concepts.txt'} and {args.out / 'clean.json'}")


# ---------------------------------------------------------------------------
# THINGS-MEG with its original split
# ---------------------------------------------------------------------------

def link_or_copy(src: Path, dst: Path, copy: bool) -> None:
    if dst.exists() or dst.is_symlink():
        return
    if copy:
        import shutil

        shutil.copyfile(src, dst)
    else:
        os.symlink(src, dst)


def build_meg_images(args: argparse.Namespace) -> tuple[list[str], list[str]]:
    """Create images_set_orig and return the concept order of the two sets.

    ``--things-meg-images`` is the original image set (folders named
    ``<THINGS concept number>_<concept>``: 1,654 training folders with 12 images and
    200 test folders with the single test image). The 12 training images of the 200
    test concepts are taken from ``--paper-meg-images`` (the re-split image set of
    the paper), which holds 12 images for every one of the 1,854 concepts.
    """
    orig_train = args.things_meg_images / "training_images"
    orig_test = args.things_meg_images / "test_images"
    if (orig_train / "images").is_dir():  # some copies have an extra "images" level
        orig_train, orig_test = orig_train / "images", orig_test / "images"

    number = {}  # concept -> THINGS concept number (order of the event ids)
    for folder in list_dirs(orig_train) + list_dirs(orig_test):
        number[strip_prefix(folder)] = int(folder.split("_", 1)[0])
    assert len(number) == 1854, f"expected 1,854 THINGS concepts, found {len(number)}"

    exemplars: dict[str, Path] = {}  # concept -> folder with its 12 training images
    for split in ("training_images", "test_images"):
        for folder in list_dirs(args.paper_meg_images / split):
            exemplars[strip_prefix(folder)] = args.paper_meg_images / split / folder
    assert set(exemplars) == set(number), "paper image set does not cover the 1,854 concepts"

    test_image = {strip_prefix(f): orig_test / f for f in list_dirs(orig_test)}
    assert len(test_image) == 200

    train_order = sorted(number, key=number.get)          # event-id order of the training images
    test_order = sorted(test_image, key=number.get)       # event-id order of the test images

    out_train, out_test = args.out / "images_set_orig/training_images", args.out / "images_set_orig/test_images"
    for index, concept in enumerate(train_order, start=1):
        files = list_images(exemplars[concept])
        assert len(files) == 12, f"{concept}: {len(files)} training images"
        test_files = list_images(test_image[concept]) if concept in test_image else []
        assert not set(files) & set(test_files), f"{concept}: test image among the training images"
        folder = out_train / f"{index:05d}_{concept}"
        folder.mkdir(parents=True, exist_ok=True)
        for name in files:
            link_or_copy(exemplars[concept] / name, folder / name, args.copy_images)
    for index, concept in enumerate(test_order, start=1):
        files = list_images(test_image[concept])
        assert len(files) == 1, f"{concept}: {len(files)} test images"
        folder = out_test / f"{index:05d}_{concept}"
        folder.mkdir(parents=True, exist_ok=True)
        link_or_copy(test_image[concept] / files[0], folder / files[0], args.copy_images)
    print(f"images_set_orig: {len(train_order)} training concepts x 12 images, {len(test_order)} test images")
    return train_order, test_order


def build_meg(args: argparse.Namespace) -> None:
    import mne

    train_order, test_order = build_meg_images(args)
    reference = None
    if args.check_against is not None:
        # The paper re-split (utils/split_meg_rerank.py) kept the trials in event-id
        # order, i.e. in THINGS concept order, while its image folders are numbered in
        # alphabetical order. The two orders differ for a few concepts (camera1 /
        # camera2 / camera_lens, ...), whose trials are therefore paired with the
        # images of a neighbouring concept in the paper data. Report them.
        folder_order = [strip_prefix(f) for f in list_dirs(args.paper_meg_images / "training_images")]
        reference = sorted(folder_order, key=train_order.index)
        shifted = [(a, b) for a, b in zip(folder_order, reference) if a != b]
        print(f"paper re-split: {len(shifted)} training concepts whose trials sit under another concept's folder")
        for folder_concept, data_concept in shifted:
            print(f"    folder {folder_concept:<22s} holds the trials of {data_concept}")

    for subject_index in args.subjects:
        fif = args.epochs_dir / f"preprocessed_P{subject_index}-epo.fif"
        print(f"Reading {fif}")
        epochs = mne.read_epochs(fif, preload=True, verbose="error")
        epochs.crop(tmin=0, tmax=1.0)
        events = epochs.events[:, 2]
        data = epochs.get_data(copy=False)
        valid = events != 999999                      # catch trials
        ids, counts = np.unique(events[valid], return_counts=True)
        test_ids = ids[counts == 12]                  # the 200 repeated test images
        train_ids = ids[counts == 1]
        assert len(test_ids) == 200 and len(train_ids) == 1854 * 12, (len(test_ids), len(train_ids))

        # Event ids follow the THINGS image list (concept number, then file name), so
        # sorting by event id gives concept-major order for both sets.
        order = np.argsort(events, kind="stable")
        order = order[valid[order]]
        sorted_events = events[order]
        train_rows = order[np.isin(sorted_events, train_ids)]
        test_rows = order[np.isin(sorted_events, test_ids)]
        assert len(train_rows) == 1854 * 12 and len(test_rows) == 200 * 12

        train = data[train_rows].astype(np.float32)   # (22248, 271, 201): concept x image
        test = data[test_rows].astype(np.float32)     # (2400, 271, 201): image x repetition
        meta = {"ch_names": epochs.ch_names, "times": epochs.times}

        if reference is not None:
            path = args.check_against / f"sub-{subject_index:02d}" / "preprocessed_meg_training.pkl"
            with open(path, "rb") as handle:
                paper = pickle.load(handle)["meg_data"]
            rows = np.concatenate([np.arange(12) + 12 * train_order.index(c) for c in reference])
            same = np.array_equal(train[rows], paper.astype(np.float32))
            print(f"  sub-{subject_index:02d}: paper training file reproduced exactly (THINGS concept order): {same}")
            assert same, "could not reproduce the paper re-split training file"
            del paper

        repeats = test.reshape(200, 12, -1)
        # split-half check of the repetition order
        half = np.corrcoef(repeats[:, :6].mean(1), repeats[:, 6:].mean(1))[:200, 200:]
        print(
            f"  sub-{subject_index:02d}: split-half correlation same image {np.diag(half).mean():.3f}, "
            f"different image {(half.sum() - np.trace(half)) / (200 * 199):.3f}"
        )

        out = args.out / "preprocessed_orig" / f"sub-{subject_index:02d}"
        out.mkdir(parents=True, exist_ok=True)
        with open(out / "preprocessed_meg_training.pkl", "wb") as handle:
            pickle.dump({"meg_data": train, **meta}, handle, protocol=4)
        with open(out / "preprocessed_meg_test.pkl", "wb") as handle:
            pickle.dump({"meg_data": test, **meta}, handle, protocol=4)
        print(f"  wrote {out} (train {train.shape}, test {test.shape})")
        del epochs, data, train, test

    (args.out / "meg_orig_split.json").write_text(
        json.dumps({"train_concepts": train_order, "test_concepts": test_order}, indent=1) + "\n", encoding="utf-8"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)

    manifest = sub.add_parser("manifest", help="write splits/clean_exclude_concepts.txt and splits/clean.json")
    manifest.add_argument("--eeg-images", type=Path, default=PROJECT_ROOT / "data/THINGS_EEG/images_set")
    manifest.add_argument("--meg-images", type=Path, default=PROJECT_ROOT / "data/THINGS_MEG/images_set_orig")
    manifest.add_argument("--fmri-images", type=Path, default=PROJECT_ROOT / "data/fmri_dataset/images")
    manifest.add_argument("--out", type=Path, default=PROJECT_ROOT / "splits")
    manifest.set_defaults(func=build_manifest)

    meg = sub.add_parser("meg", help="rebuild THINGS-MEG with its original split")
    meg.add_argument("--epochs-dir", type=Path, required=True, help="ds004212/derivatives/preprocessed")
    meg.add_argument("--things-meg-images", type=Path, required=True, help="original THINGS-MEG image set")
    meg.add_argument("--paper-meg-images", type=Path, default=PROJECT_ROOT / "data/THINGS_MEG/images_set_filter")
    meg.add_argument("--out", type=Path, default=PROJECT_ROOT / "data/THINGS_MEG")
    meg.add_argument("--subjects", type=int, nargs="+", default=[1, 2, 3, 4])
    meg.add_argument("--copy-images", action="store_true", help="copy images instead of symlinking them")
    meg.add_argument(
        "--check-against",
        type=Path,
        default=None,
        help="paper re-split folder (preprocessed_newsplit): assert that its training trials are reproduced exactly",
    )
    meg.set_defaults(func=build_meg)

    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
