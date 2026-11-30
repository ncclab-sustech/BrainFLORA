#!/usr/bin/env python
"""Train the BrainFLORA reconstruction model (high-level branch) for EEG, MEG and fMRI jointly.

The model maps a neural response to the 1024-d OpenCLIP ViT-H/14 image embedding that
conditions the SDXL image generator (``eval/FLORA_inference_reconst.py``). It has three parts:

  1. the pretrained single-modality encoders. They are frozen and kept in evaluation mode,
     so their 1024-d outputs are computed once and reused in every epoch;
  2. the shared MoE projection, trained here to regress the image embedding;
  3. a diffusion prior, trained here to turn the regressed embedding into a sample of the
     image-embedding distribution.

Objective of a batch (every batch holds one modality), with ``z`` the projected neural
embedding and ``e`` the image embedding:

    loss = mse_weight * MSE(z, e) + clip_weight * contrastive(z, e) + prior_weight * prior(e | z)

The contrastive term is MixCo for the first ``--mixco-fraction`` of the epochs and soft-CLIP
afterwards; the prior term (noise prediction, 10 % unconditional) starts after
``--prior-start-fraction`` of the epochs. This is a different objective from retrieval
training (``train/train_unified_encoder.py``), which uses the contrastive loss only: a
retrieval checkpoint ranks images well but its embeddings are not on the scale of the
image embeddings and cannot drive the image generator.

Model selection uses the validation concepts of the active split: after every epoch the
embedding that would be passed to the image generator (the prior sample) is compared with
the image embeddings of the validation trials (two-way identification), and the best
encoder/prior pair is saved as ``best_val.pth`` and ``prior_diffusion/best_val.pth``.
``--no-validation`` trains on all concepts for a fixed number of epochs instead.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import random
import re
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

MODALITIES = ("eeg", "meg", "fmri")
DEFAULT_ENCODERS = [
    "eeg=checkpoints/eeg_01-06_01-46_150.pth",
    "meg=checkpoints/meg_01-11_14-50_150.pth",
    "fmri=checkpoints/fmri_01-18_01-35_150.pth",
]


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Train the BrainFLORA reconstruction encoder and diffusion prior")
    parser.add_argument("--encoder_paths", nargs="+", default=DEFAULT_ENCODERS,
                        help="Pretrained single-modality encoders as '<modality>=<path>'.")
    parser.add_argument("--modalities", nargs="+", choices=MODALITIES, default=list(MODALITIES))
    parser.add_argument("--eeg_subjects", nargs="+", default=[f"sub-{i:02d}" for i in range(1, 11)])
    parser.add_argument("--meg_subjects", nargs="+", default=[f"sub-{i:02d}" for i in range(1, 5)])
    parser.add_argument("--fmri_subjects", nargs="+", default=[f"sub-{i:02d}" for i in range(1, 4)])
    parser.add_argument("--eeg_data_path", default=None, help="Default: eegdataset.data_path of the active config.")
    parser.add_argument("--meg_data_path", default=None, help="Default: megdataset.data_path of the active config.")
    parser.add_argument("--fmri_data_path", default=None, help="Default: fmridataset.data_path of the active config.")
    parser.add_argument("--output_dir", default="outputs/reconstruction")
    parser.add_argument("--name", default=None)
    parser.add_argument("--epochs", type=int, default=150)
    parser.add_argument("--batch_size", type=int, default=250)
    parser.add_argument("--lr", type=float, default=3e-4, help="Learning rate of the MoE projection.")
    parser.add_argument("--prior_lr", type=float, default=1e-3, help="Learning rate of the diffusion prior.")
    parser.add_argument("--mse-weight", type=float, default=30.0)
    parser.add_argument("--clip-weight", type=float, default=1.0)
    parser.add_argument("--prior-weight", type=float, default=30.0)
    parser.add_argument("--clip-temp", type=float, default=0.125, help="Temperature of the soft-CLIP loss.")
    parser.add_argument("--mixco-temp", type=float, default=0.006, help="Temperature of the MixCo loss.")
    parser.add_argument("--mixco-fraction", type=float, default=0.1, help="Fraction of the epochs that use MixCo.")
    parser.add_argument("--prior-start-fraction", type=float, default=0.33,
                        help="The prior is trained after this fraction of the epochs.")
    parser.add_argument("--validation", action=argparse.BooleanOptionalAction, default=True,
                        help="Hold out the validation concepts of the config and save the best encoder/prior pair. "
                        "--no-validation trains on all concepts for a fixed number of epochs.")
    parser.add_argument("--val-samples", type=int, default=1000,
                        help="Validation trials per modality used for the prior-sample metric.")
    parser.add_argument("--prior-steps", type=int, default=10, help="Prior sampling steps used for validation.")
    parser.add_argument("--prior-guidance", type=float, default=2.0, help="Prior guidance scale used for validation.")
    parser.add_argument("--save_every", type=int, default=10)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--gpu", default="cuda:0")
    return parser


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def subject_number(subject: str) -> int:
    match = re.search(r"\d+", subject)
    if match is None:
        raise ValueError(f"Could not extract a subject number from {subject!r}")
    return int(match.group())


def parse_encoder_paths(values: list[str]) -> dict[str, str]:
    from data_preparing.common import resolve_path

    paths: dict[str, str] = {}
    for value in values:
        modality, sep, path = value.partition("=")
        if sep != "=" or modality not in MODALITIES:
            raise ValueError("Encoder paths must use '<modality>=<path>', e.g. eeg=checkpoints/eeg_encoder.pth")
        paths[modality] = resolve_path(path)
        if not Path(paths[modality]).is_file():
            raise FileNotFoundError(f"{modality} encoder checkpoint not found: {paths[modality]}")
    return paths


def pool(features: torch.Tensor) -> torch.Tensor:
    """Image features are stored per image as [1024] or as [tokens, 1024]."""
    return features.mean(dim=1) if features.ndim == 3 else features


# --------------------------------------------------------------------------- data
def load_splits(args: argparse.Namespace) -> dict[str, tuple[Any, Any]]:
    """Training and validation trials of every modality: {modality: (train set, validation set or None)}."""
    from data_preparing.common import load_config, resolve_path, split_training_dataset
    from data_preparing.datasets_mixer import MetaEEGDataset, MetaMEGDataset, MetafMRIDataset

    cfg = load_config()
    builders = {
        "eeg": (MetaEEGDataset, args.eeg_data_path or cfg.eegdataset.data_path, args.eeg_subjects),
        "meg": (MetaMEGDataset, args.meg_data_path or cfg.megdataset.data_path, args.meg_subjects),
        "fmri": (MetafMRIDataset, args.fmri_data_path or cfg.fmridataset.data_path, args.fmri_subjects),
    }
    splits = {}
    for modality in args.modalities:
        dataset_class, data_path, subjects = builders[modality]
        dataset = dataset_class(resolve_path(data_path), subjects, train=True, use_caption=False)
        splits[modality] = split_training_dataset(dataset)
    return splits


@torch.no_grad()
def encode_trials(model: Any, dataset: Any, device: torch.device, batch_size: int = 512) -> dict[str, torch.Tensor]:
    """Output of the frozen modality encoder and the target image embedding of every trial."""
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=0)
    neural, target = [], []
    for batch in loader:
        modality, data, image_features, subjects = batch[0][0], batch[1], batch[6], batch[9]
        ids = torch.tensor([subject_number(s) for s in subjects], dtype=torch.long, device=device)
        neural.append(model.encoder[modality](data.to(device).float(), ids).float())
        target.append(pool(image_features.to(device).float()))
    return {"neural": torch.cat(neural), "target": torch.cat(target)}


def epoch_batches(train: dict[str, dict[str, torch.Tensor]], batch_size: int, device: torch.device):
    """Single-modality batches of one epoch in random order (incomplete batches are dropped)."""
    batches = []
    for modality, trials in train.items():
        order = torch.randperm(len(trials["neural"]), device=device)
        batches += [(modality, order[k:k + batch_size]) for k in range(0, len(order) - batch_size + 1, batch_size)]
    random.shuffle(batches)
    return batches


# --------------------------------------------------------------------------- losses
def contrastive_loss(z: torch.Tensor, e: torch.Tensor, use_mixco: bool, args: argparse.Namespace) -> torch.Tensor:
    from utils.losses import mixco_1d, mixco_nce, soft_clip_loss

    mixed, perm, betas, select = mixco_1d(z.clone())
    mixed, e = F.normalize(mixed, dim=-1), F.normalize(e, dim=-1)
    if use_mixco:
        return mixco_nce(mixed, e, temp=args.mixco_temp, perm=perm, betas=betas, select=select)
    return soft_clip_loss(mixed, e, temp=args.clip_temp)


def prior_loss(pipe: Any, z: torch.Tensor, e: torch.Tensor) -> torch.Tensor:
    """Noise-prediction loss of the prior, conditioned on the neural embedding (10 % unconditional)."""
    noise = torch.randn_like(e)
    timesteps = torch.randint(0, pipe.scheduler.config.num_train_timesteps, (e.shape[0],), device=e.device)
    condition = None if torch.rand(1).item() < 0.1 else z
    return F.mse_loss(pipe.diffusion_prior(pipe.scheduler.add_noise(e, noise, timesteps), timesteps, condition), noise)


# --------------------------------------------------------------------------- validation
def two_way_identification(predicted: torch.Tensor, target: torch.Tensor) -> float:
    """Fraction of (trial, other image) pairs in which the prediction is closer to the trial's own image."""
    p, t = F.normalize(predicted, dim=-1), F.normalize(target, dim=-1)
    similarity = p @ t.T
    other = (t @ t.T) < 0.999  # trials of the same image are not counted as distractors
    wins = (similarity.diag().unsqueeze(1) > similarity) & other
    return float(wins.sum() / other.sum())


@torch.no_grad()
def validate(model: Any, pipe: Any, validation: dict[str, dict[str, torch.Tensor]], prior_active: bool,
             args: argparse.Namespace, device: torch.device) -> dict[str, float]:
    model.moe_projection.eval()
    result: dict[str, float] = {}
    for modality, trials in validation.items():
        z, e = model.moe_projection(trials["neural"]), trials["target"]
        result[f"val_mse_{modality}"] = float(F.mse_loss(z, e))
        result[f"val_id_encoder_{modality}"] = two_way_identification(z, e)
        if prior_active:
            generator = torch.Generator(device=device).manual_seed(0)
            sample = pipe.generate(c_embeds=z, num_inference_steps=args.prior_steps,
                                   guidance_scale=args.prior_guidance, generator=generator, progress=False)
            result[f"val_id_prior_{modality}"] = two_way_identification(sample, e)
            result[f"val_prior_norm_{modality}"] = float(sample.norm(dim=-1).mean())
    for key in ("val_mse", "val_id_encoder", "val_id_prior"):
        values = [v for k, v in result.items() if k.startswith(key + "_")]
        if values:
            result[key] = float(np.mean(values))
    model.moe_projection.train()
    pipe.diffusion_prior.train()
    return result


# --------------------------------------------------------------------------- training
def save_pair(model: Any, pipe: Any, run_dir: Path, name: str) -> None:
    (run_dir / "prior_diffusion").mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), run_dir / f"{name}.pth")
    torch.save(pipe.diffusion_prior.state_dict(), run_dir / "prior_diffusion" / f"{name}.pth")


def train(args: argparse.Namespace) -> list[dict[str, float]]:
    from diffusers.optimization import get_cosine_schedule_with_warmup

    from model.diffusion_prior import DiffusionPriorUNet, Pipe
    from model.unified_encoder_multi_tower import UnifiedEncoder

    set_seed(args.seed)
    device = torch.device(args.gpu if torch.cuda.is_available() else "cpu")
    args.name = args.name or f"reconstruction_{dt.datetime.now().strftime('%m-%d_%H-%M')}"
    run_dir = Path(args.output_dir) / args.name
    run_dir.mkdir(parents=True, exist_ok=True)

    # Modality encoders: loaded, frozen and in evaluation mode (UnifiedEncoder does all three).
    model = UnifiedEncoder(parse_encoder_paths(args.encoder_paths), device, num_experts=5, user_caption=False).to(device)
    model.encoder.eval()
    pipe = Pipe(DiffusionPriorUNet(cond_dim=1024, dropout=0.1), device=device)

    started = time.time()
    train_trials, val_trials = {}, {}
    for modality, (train_set, val_set) in load_splits(args).items():
        train_trials[modality] = encode_trials(model, train_set, device)
        if val_set is not None:
            trials = encode_trials(model, val_set, device)
            keep = torch.randperm(len(trials["neural"]), generator=torch.Generator().manual_seed(0))[: args.val_samples]
            val_trials[modality] = {k: v[keep.to(device)] for k, v in trials.items()}
        print(f"[features] {modality}: {len(train_trials[modality]['neural'])} training trials, "
              f"{len(val_trials[modality]['neural']) if modality in val_trials else 0} validation trials used "
              f"({time.time() - started:.0f} s)", flush=True)

    steps_per_epoch = sum(len(t["neural"]) // args.batch_size for t in train_trials.values())
    optimizer = torch.optim.AdamW([
        {"params": model.moe_projection.parameters(), "lr": args.lr},
        {"params": pipe.diffusion_prior.parameters(), "lr": args.prior_lr},
    ])
    scheduler = get_cosine_schedule_with_warmup(optimizer, num_warmup_steps=500,
                                                num_training_steps=steps_per_epoch * args.epochs)
    mixco_epochs = int(args.mixco_fraction * args.epochs)
    prior_start = int(args.prior_start_fraction * args.epochs)
    with (run_dir / "run_config.json").open("w", encoding="utf-8") as f:
        json.dump({k: v for k, v in vars(args).items()}, f, indent=2)
    print(f"Trainable parameters: MoE projection {sum(p.numel() for p in model.moe_projection.parameters()):,}, "
          f"prior {sum(p.numel() for p in pipe.diffusion_prior.parameters()):,} | {steps_per_epoch} steps per epoch", flush=True)

    model.moe_projection.train()
    pipe.diffusion_prior.train()
    results: list[dict[str, float]] = []
    best_val, best_epoch = -1.0, 0
    for epoch in range(args.epochs):
        prior_active = epoch >= prior_start
        sums = {"loss": 0.0, "mse": 0.0, "clip": 0.0, "prior": 0.0}
        for modality, index in epoch_batches(train_trials, args.batch_size, device):
            z = model.moe_projection(train_trials[modality]["neural"][index])
            e = train_trials[modality]["target"][index]
            terms = {
                "mse": F.mse_loss(z, e),
                "clip": contrastive_loss(z, e, epoch < mixco_epochs, args),
                "prior": prior_loss(pipe, z, e) if prior_active else torch.zeros((), device=device),
            }
            loss = args.mse_weight * terms["mse"] + args.clip_weight * terms["clip"] + args.prior_weight * terms["prior"]
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.moe_projection.parameters(), max_norm=1.0)
            torch.nn.utils.clip_grad_norm_(pipe.diffusion_prior.parameters(), max_norm=1.0)
            optimizer.step()
            scheduler.step()
            sums["loss"] += float(loss.detach())
            for key, value in terms.items():
                sums[key] += float(value.detach())

        row: dict[str, float] = {"epoch": float(epoch + 1), **{f"train_{k}": v / steps_per_epoch for k, v in sums.items()}}
        message = (f"Epoch {epoch + 1}/{args.epochs} | loss {row['train_loss']:.3f} "
                   f"(mse {row['train_mse']:.4f}, clip {row['train_clip']:.3f}, prior {row['train_prior']:.4f})")
        if val_trials:
            row.update(validate(model, pipe, val_trials, prior_active, args, device))
            message += f" | val mse {row['val_mse']:.4f}, id encoder {row['val_id_encoder']:.4f}"
            if prior_active:
                message += f", id prior {row['val_id_prior']:.4f}"
                if row["val_id_prior"] > best_val:
                    best_val, best_epoch = row["val_id_prior"], epoch + 1
                    save_pair(model, pipe, run_dir, "best_val")
                row["best_val_epoch"] = float(best_epoch)
                message += f" (best: epoch {best_epoch})"
        results.append(row)
        print(message, flush=True)
        if (args.save_every > 0 and (epoch + 1) % args.save_every == 0) or epoch + 1 == args.epochs:
            save_pair(model, pipe, run_dir, str(epoch + 1))
        with (run_dir / "metrics.json").open("w", encoding="utf-8") as f:
            json.dump({"best_val_epoch": best_epoch, "results": results}, f, indent=2)

    selected = "best_val" if best_epoch else str(args.epochs)
    print(f"Saved outputs to: {run_dir}\nReconstruct with:\n  python eval/FLORA_inference_reconst.py "
          f"--encoder-checkpoint {run_dir / (selected + '.pth')} "
          f"--prior-checkpoint {run_dir / 'prior_diffusion' / (selected + '.pth')}", flush=True)
    return results


def main(argv: list[str] | None = None) -> list[dict[str, float]]:
    args = build_arg_parser().parse_args(argv)
    if not args.validation:
        os.environ["BRAINFLORA_NO_VALIDATION"] = "1"
    return train(args)


if __name__ == "__main__":
    main()
