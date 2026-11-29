#!/usr/bin/env python
"""Unified single-modality retrieval training for BrainFLORA."""

from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import random
import re
import sys
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
from torch.optim import AdamW
from torch.utils.data import DataLoader

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

CONFIG_SECTIONS = {"eeg": "eegdataset", "meg": "megdataset", "fmri": "fmridataset"}


def default_data_path(modality: str) -> str:
    """Pre-processed data folder of a modality in the active configuration."""
    from data_preparing.common import load_config

    return str(load_config()[CONFIG_SECTIONS[modality]].data_path)


# Training recipe of each modality, as used for the released checkpoints:
#   batch_size         mini-batch size. The step counters stored in the released checkpoints
#                      (BatchNorm num_batches_tracked) give 1,292 / 264 / 172 steps per epoch for
#                      EEG / MEG / fMRI, i.e. batch sizes 512 / 300 / 150 on the joint training sets.
#   text_weight        weight of the text-feature contrastive loss (the image loss gets 1 - text_weight)
#   normalize_targets  L2-normalise the CLIP image features used as targets. The original EEG and fMRI
#                      loaders stored normalised image features; the loaders in data_preparing/ keep the
#                      raw CLIP embeddings (norm ~22) for reconstruction.
#   normalize          L2-normalise the neural and image features inside the loss (MEG)
# AdamW, learning rate 3e-4, 150 epochs, no gradient clipping.
RECIPES = {
    "eeg": {"batch_size": 512, "text_weight": 0.01, "normalize_targets": True, "normalize": False},
    "meg": {"batch_size": 300, "text_weight": 0.0, "normalize_targets": False, "normalize": True},
    "fmri": {"batch_size": 150, "text_weight": 0.01, "normalize_targets": True, "normalize": False},
}

DEFAULT_SUBJECTS = {
    "eeg": [f"sub-{i:02d}" for i in range(1, 11)],
    "meg": [f"sub-{i:02d}" for i in range(1, 5)],
    "fmri": [f"sub-{i:02d}" for i in range(1, 4)],
}

EEGDataset = None
MEGDataset = None
fMRIDataset = None
eeg_encoder = None
meg_encoder = None
fmri_encoder = None
ClipLoss = None


def str_to_bool(value: str | bool) -> bool:
    if isinstance(value, bool):
        return value
    value = value.lower()
    if value in {"1", "true", "yes", "y", "on"}:
        return True
    if value in {"0", "false", "no", "n", "off"}:
        return False
    raise argparse.ArgumentTypeError(f"Expected boolean, got {value!r}")


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def subject_number(subject: str) -> int:
    match = re.search(r"\d+", subject)
    if match is None:
        raise ValueError(f"Cannot parse subject id from {subject!r}")
    return int(match.group())


def resolve_path(path: str | Path) -> Path:
    path = Path(path).expanduser()
    return (path if path.is_absolute() else PROJECT_ROOT / path).resolve()


def load_runtime_modules() -> None:
    global EEGDataset, MEGDataset, fMRIDataset, eeg_encoder, meg_encoder, fmri_encoder, ClipLoss
    if EEGDataset is not None:
        return
    from data_preparing.eegdatasets import EEGDataset as _EEGDataset
    from data_preparing.fmri_datasets_joint_subjects import fMRIDataset as _fMRIDataset
    from data_preparing.megdatasets_averaged import MEGDataset as _MEGDataset
    from model.medformer_encoders import eeg_encoder as _eeg_encoder
    from model.medformer_encoders import fmri_encoder as _fmri_encoder
    from model.medformer_encoders import meg_encoder as _meg_encoder
    from utils.losses import ClipLoss as _ClipLoss

    EEGDataset = _EEGDataset
    MEGDataset = _MEGDataset
    fMRIDataset = _fMRIDataset
    eeg_encoder = _eeg_encoder
    meg_encoder = _meg_encoder
    fmri_encoder = _fmri_encoder
    ClipLoss = _ClipLoss


def build_dataset(modality: str, data_path: Path, subjects: list[str], train: bool):
    load_runtime_modules()
    if modality == "eeg":
        return EEGDataset(str(data_path), subjects=subjects, train=train)
    if modality == "meg":
        return MEGDataset(str(data_path), subjects=subjects, train=train)
    if modality == "fmri":
        return fMRIDataset(str(data_path), subjects=subjects, train=train)
    raise ValueError(f"Unknown modality: {modality}")


def build_model(modality: str) -> nn.Module:
    load_runtime_modules()
    if modality == "eeg":
        return eeg_encoder()
    if modality == "meg":
        return meg_encoder()
    if modality == "fmri":
        return fmri_encoder()
    raise ValueError(f"Unknown modality: {modality}")


def gallery_features(dataset, modality: str, device: torch.device) -> torch.Tensor:
    """One image feature per class, indexed by label.

    Training sets store one feature per image (10 per EEG concept, 12 per MEG/fMRI
    concept), so the first image of every concept is used for the running training
    accuracy. Test sets already hold one image per class.
    """
    features = dataset.img_features
    if dataset.train:
        features = features[:: (10 if modality == "eeg" else 12)]
    return features.to(device).float()


def unpack_batch(batch):
    modal, data, labels, text, text_features, img, img_features, *rest = batch
    sub_ids = rest[-1] if rest else ["sub-01"] * data.shape[0]
    return data, labels, text_features, img_features, sub_ids


def train_one_epoch(
    modality: str,
    model: nn.Module,
    loader: DataLoader,
    optimizer: AdamW,
    device: torch.device,
    gallery: torch.Tensor,
    max_batches: int | None,
    text_weight: float = 0.0,
    normalize: bool = False,
    grad_clip: float = 0.0,
    normalize_targets: bool = False,
) -> tuple[float, float]:
    load_runtime_modules()
    model.train()
    loss_fn = ClipLoss()
    total_loss = 0.0
    total = 0
    correct = 0
    processed_batches = 0
    for batch_index, batch in enumerate(loader):
        if max_batches is not None and batch_index >= max_batches:
            break
        data, labels, text_features, img_features, sub_ids = unpack_batch(batch)
        data = data.to(device).float()
        labels = labels.to(device)
        img_features = img_features.to(device).float()
        subject_ids = torch.tensor([subject_number(s) for s in sub_ids], dtype=torch.long, device=device)
        optimizer.zero_grad()
        features = model(data, subject_ids).float()
        logit_scale = model.logit_scale.float()
        if normalize_targets:
            img_features = nn.functional.normalize(img_features, dim=-1)
        if normalize:
            loss = loss_fn(
                nn.functional.normalize(features.flatten(1), dim=-1),
                nn.functional.normalize(img_features.flatten(1), dim=-1),
                logit_scale,
            )
        else:
            loss = loss_fn(features, img_features, logit_scale)
        if text_weight > 0:
            text_loss = loss_fn(features, text_features.to(device).float(), logit_scale)
            loss = (1.0 - text_weight) * loss + text_weight * text_loss
        loss.backward()
        if grad_clip > 0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
        optimizer.step()
        total_loss += float(loss.detach().item())
        pred = torch.argmax(logit_scale * features @ gallery.T, dim=1)
        correct += int((pred == labels).sum().item())
        total += labels.numel()
        processed_batches += 1
    return total_loss / max(processed_batches, 1), correct / max(total, 1)


@torch.no_grad()
def evaluate(
    modality: str,
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    gallery: torch.Tensor,
    k: int,
    max_batches: int | None,
) -> tuple[float, float]:
    load_runtime_modules()
    model.eval()
    loss_fn = ClipLoss()
    all_labels = set(range(gallery.shape[0]))
    total_loss = 0.0
    total = 0
    correct = 0
    processed_batches = 0
    for batch_index, batch in enumerate(loader):
        if max_batches is not None and batch_index >= max_batches:
            break
        data, labels, text_features, img_features, sub_ids = unpack_batch(batch)
        data = data.to(device).float()
        labels = labels.to(device)
        img_features = img_features.to(device).float()
        subject_ids = torch.tensor([subject_number(s) for s in sub_ids], dtype=torch.long, device=device)
        features = model(data, subject_ids)
        logit_scale = model.logit_scale.float()
        total_loss += float(loss_fn(features, img_features, logit_scale).detach().item())
        for row, label_tensor in enumerate(labels):
            label = int(label_tensor.item())
            selected = random.sample(list(all_labels - {label}), k - 1) + [label]
            logits = logit_scale * features[row] @ gallery[selected].T
            correct += int(selected[int(torch.argmax(logits).item())] == label)
            total += 1
        processed_batches += 1
    return total_loss / max(processed_batches, 1), correct / max(total, 1)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train a BrainFLORA retrieval encoder.")
    parser.add_argument("--modality", choices=["eeg", "meg", "fmri"], required=True)
    parser.add_argument("--data-path", type=Path, default=None)
    parser.add_argument("--subjects", nargs="+", default=None)
    parser.add_argument("--test-subjects", nargs="+", default=None)
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/contrast"))
    parser.add_argument("--checkpoint-dir", type=Path, default=Path("checkpoints/retrieval_checkpoints"))
    parser.add_argument("--encoder-type", default="Medformer")
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--epochs", type=int, default=150)
    parser.add_argument("--batch-size", type=int, default=None, help="Default: 512 (EEG), 300 (MEG), 150 (fMRI).")
    parser.add_argument(
        "--text-weight",
        type=float,
        default=None,
        help="Weight of the text-feature loss. Default: 0.01 (EEG, fMRI), 0 (MEG).",
    )
    parser.add_argument(
        "--normalize-features",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="L2-normalise features inside the loss. Default: MEG only.",
    )
    parser.add_argument(
        "--normalize-targets",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="L2-normalise the CLIP image targets. Default: EEG and fMRI.",
    )
    parser.add_argument("--grad-clip", type=float, default=0.0, help="Gradient-norm clipping (0 = off, as in the paper).")
    parser.add_argument(
        "--validation",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Hold out the validation concepts of the config and save the best checkpoint as best_val.pth. "
        "--no-validation trains on all concepts for a fixed number of epochs (the protocol of the paper).",
    )
    parser.add_argument("--save-every", type=int, default=10)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--logger", nargs="?", const=True, default=False, type=str_to_bool)
    parser.add_argument("--gpu", default="cuda:0")
    parser.add_argument("--device", choices=["cpu", "gpu"], default="gpu")
    parser.add_argument("--max-batches", type=int, default=None, help="Optional smoke-test batch limit per epoch.")
    parser.add_argument("--name", default=None, help="Run name (default: current date and time).")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if not args.validation:
        os.environ["BRAINFLORA_NO_VALIDATION"] = "1"
    set_seed(args.seed)
    recipe = RECIPES[args.modality]
    if args.batch_size is None:
        args.batch_size = recipe["batch_size"]
    if args.text_weight is None:
        args.text_weight = recipe["text_weight"]
    if args.normalize_features is None:
        args.normalize_features = recipe["normalize"]
    if args.normalize_targets is None:
        args.normalize_targets = recipe["normalize_targets"]
    data_path = resolve_path(args.data_path or default_data_path(args.modality))
    subjects = args.subjects or DEFAULT_SUBJECTS[args.modality]
    test_subjects = args.test_subjects or [subjects[0]]
    device = torch.device(args.gpu if args.device == "gpu" and torch.cuda.is_available() else "cpu")

    train_dataset = build_dataset(args.modality, data_path, subjects, train=True)
    test_dataset = build_dataset(args.modality, data_path, test_subjects, train=False)
    from data_preparing.common import config_path, split_name, split_training_dataset, validation_top1

    # Remove the held-out concepts of the active split and set the validation concepts
    # aside for model selection.
    train_samples, val_samples = split_training_dataset(train_dataset)
    train_loader = DataLoader(train_samples, batch_size=args.batch_size, shuffle=True, num_workers=0, drop_last=True)
    test_loader = DataLoader(test_dataset, batch_size=1, shuffle=True, num_workers=0, drop_last=True)
    train_gallery = gallery_features(train_dataset, args.modality, device)
    test_gallery = gallery_features(test_dataset, args.modality, device)
    model = build_model(args.modality).to(device)
    optimizer = AdamW(model.parameters(), lr=args.lr)

    run_name = args.name or dt.datetime.now().strftime("%m-%d_%H-%M")
    output_dir = resolve_path(args.output_dir) / args.modality / run_name
    checkpoint_dir = resolve_path(args.checkpoint_dir) / args.modality / run_name
    output_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    run_config = {key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items()}
    run_config.update(
        config=str(config_path()),
        split=split_name(),
        subjects=subjects,
        test_subjects=test_subjects,
        train_samples=len(train_samples),
        val_samples=len(val_samples) if val_samples is not None else 0,
        data_path=str(data_path),
    )
    (output_dir / "run_config.json").write_text(json.dumps(run_config, indent=2) + "\n")
    results: list[dict[str, Any]] = []
    main_k = 100 if args.modality == "fmri" else 200
    best_val, best_val_epoch = -1.0, 0

    def forward_validation(data, subject_names, modality):
        ids = torch.tensor([subject_number(s) for s in subject_names], dtype=torch.long, device=device)
        return model(data, ids)

    for epoch in range(args.epochs):
        train_loss, train_acc = train_one_epoch(
            args.modality,
            model,
            train_loader,
            optimizer,
            device,
            train_gallery,
            args.max_batches,
            text_weight=args.text_weight,
            normalize=args.normalize_features,
            grad_clip=args.grad_clip,
            normalize_targets=args.normalize_targets,
        )
        test_loss, test_acc = evaluate(
            args.modality,
            model,
            test_loader,
            device,
            test_gallery,
            main_k,
            args.max_batches,
        )
        row = {
            "epoch": epoch + 1,
            "train_loss": train_loss,
            "train_accuracy": train_acc,
            "test_loss": test_loss,
            "test_accuracy": test_acc,
        }
        val_text = ""
        if val_samples is not None:
            # Model selection uses the validation concepts only, never the test set.
            model.eval()
            row["val_accuracy"] = validation_top1(forward_validation, val_samples, device)
            if row["val_accuracy"] > best_val:
                best_val, best_val_epoch = row["val_accuracy"], epoch + 1
                torch.save(model.state_dict(), checkpoint_dir / "best_val.pth")
            row["best_val_epoch"] = best_val_epoch
            val_text = f" | val_acc={row['val_accuracy']:.4f} (best: epoch {best_val_epoch})"
        results.append(row)
        print(
            f"Epoch {epoch + 1}/{args.epochs} | "
            f"train_loss={train_loss:.4f} train_acc={train_acc:.4f} | "
            f"test_loss={test_loss:.4f} test_acc={test_acc:.4f}" + val_text
        )
        if (args.save_every > 0 and (epoch + 1) % args.save_every == 0) or epoch + 1 == args.epochs:
            torch.save(model.state_dict(), checkpoint_dir / f"{epoch + 1}.pth")
        (output_dir / "metrics.json").write_text(json.dumps(results, indent=2) + "\n")

    print(f"Wrote {output_dir / 'metrics.json'}")
    if val_samples is not None:
        print(f"Selected checkpoint (validation, epoch {best_val_epoch}): {checkpoint_dir / 'best_val.pth'}")
    else:
        print(f"No validation set: evaluate the fixed-epoch checkpoint {checkpoint_dir / f'{args.epochs}.pth'}")


if __name__ == "__main__":
    main()
