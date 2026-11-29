#!/usr/bin/env python
"""Train the low-level reconstruction encoder (neural signal -> SDXL-VAE latent).

The default setting is the one of the paper and of EEG_Image_decode: one subject,
200 epochs, latent regression only. The other loss terms of the paper are options:

    --contrastive-weight W   contrastive loss between predicted and target latents
    --image-weight W         L1 loss between the decoded images
    --perceptual-weight W    LPIPS perceptual loss between the decoded images

The checkpoint is used by ``eval/FLORA_inference_reconst.py --low-level-checkpoints``.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import sys
from pathlib import Path

import torch
from PIL import Image
from torch.optim import AdamW
from torch.utils.data import DataLoader

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from model.low_level import LowLevelEncoder, LowLevelLoss  # noqa: E402

DEFAULT_SUBJECT = {"eeg": "sub-08", "meg": "sub-01", "fmri": "sub-01"}


def load_vae(name: str, device: torch.device, local_files_only: bool):
    """Frozen SDXL VAE in float32 (the fp16 weights of SDXL overflow in the decoder)."""
    from diffusers import AutoencoderKL

    path = Path(name).expanduser()
    if path.is_dir() and (path / "config.json").exists():
        kwargs = {"pretrained_model_name_or_path": str(path)}
    else:
        if local_files_only:
            from model.custom_pipeline import _local_hf_snapshot

            name = _local_hf_snapshot(name)
        kwargs = {"pretrained_model_name_or_path": name, "subfolder": "vae", "local_files_only": local_files_only}
    try:
        vae = AutoencoderKL.from_pretrained(torch_dtype=torch.float32, **kwargs)
    except (OSError, ValueError):  # only the fp16 weight file is present
        vae = AutoencoderKL.from_pretrained(torch_dtype=torch.float32, variant="fp16", **kwargs)
    vae = vae.float()
    return vae.to(device).eval().requires_grad_(False)


@torch.no_grad()
def image_latents(vae, image_paths: list[str], cache_file: str, device: torch.device, size: int = 512, batch_size: int = 32) -> torch.Tensor:
    """VAE latents (unscaled, 4 x 64 x 64) of ``image_paths``, cached on disk."""
    if os.path.exists(cache_file):
        cached = torch.load(cache_file, map_location="cpu")
        if cached["paths"] == [os.path.basename(p) for p in image_paths] and cached["size"] == size:
            return cached["latents"]
    from torchvision import transforms

    transform = transforms.Compose([transforms.Resize((size, size)), transforms.ToTensor(), transforms.Normalize([0.5], [0.5])])
    latents = []
    for start in range(0, len(image_paths), batch_size):
        batch = torch.stack([transform(Image.open(p).convert("RGB")) for p in image_paths[start:start + batch_size]])
        latents.append(vae.encode(batch.to(device)).latent_dist.mode().half().cpu())
        if start % (batch_size * 50) == 0:
            print(f"  VAE latents {start}/{len(image_paths)}", flush=True)
    latents = torch.cat(latents)
    torch.save({"paths": [os.path.basename(p) for p in image_paths], "size": size, "latents": latents}, cache_file)
    return latents


def run_epoch(model, loss_fn, loader, latents, device, optimizer=None) -> dict[str, float]:
    training = optimizer is not None
    model.train(training)
    sums: dict[str, float] = {}
    batches = 0
    for batch in loader:
        data, image_index, subjects = batch[1].to(device).float(), batch[8], batch[9]
        target = latents[image_index].to(device).float()
        with torch.set_grad_enabled(training):
            terms = loss_fn(model(data, subjects), target, model.logit_scale)
        if training:
            optimizer.zero_grad()
            terms["total"].backward()
            optimizer.step()
        for key, value in terms.items():
            sums[key] = sums.get(key, 0.0) + float(value)
        batches += 1
    return {key: value / max(batches, 1) for key, value in sums.items()}


@torch.no_grad()
def save_previews(model, vae, dataset, latents, device, folder: Path, count: int = 8) -> None:
    """Decoded prediction next to the decoded target for the first test samples."""
    folder.mkdir(parents=True, exist_ok=True)
    model.eval()
    for row in range(min(count, len(dataset))):
        item = dataset[row]
        z = model(item[1].unsqueeze(0).to(device).float(), [item[9]])
        pair = torch.cat([z, latents[item[8]].unsqueeze(0).to(device).float()])
        image = (vae.decode(pair).sample.clamp(-1, 1) + 1) / 2
        image = torch.cat(list(image), dim=2).permute(1, 2, 0).mul(255).round().byte().cpu().numpy()
        Image.fromarray(image).save(folder / f"{row:03d}_prediction_target.png")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--modality", choices=["eeg", "meg", "fmri"], required=True)
    parser.add_argument("--subjects", nargs="+", default=None, help="Default: sub-08 (EEG) or sub-01 (MEG, fMRI).")
    parser.add_argument("--data-path", type=Path, default=None)
    parser.add_argument("--epochs", type=int, default=200)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--batch-size", type=int, default=30)
    parser.add_argument("--latent-loss", choices=["mse", "l1"], default="mse", help="EEG_Image_decode used l1.")
    parser.add_argument("--contrastive-weight", type=float, default=0.0)
    parser.add_argument("--image-weight", type=float, default=0.0)
    parser.add_argument("--perceptual-weight", type=float, default=0.0)
    parser.add_argument("--perceptual-net", choices=["alex", "vgg", "squeeze"], default="alex")
    parser.add_argument("--decode-samples", type=int, default=4, help="Latents decoded per batch for the image and perceptual losses.")
    parser.add_argument("--vae", default="stabilityai/sdxl-turbo", help="Hugging Face id of an SDXL model, or a folder with the VAE.")
    parser.add_argument("--local-files-only", action="store_true")
    parser.add_argument("--validation", action=argparse.BooleanOptionalAction, default=True, help="Select best_val.pth on the validation concepts.")
    parser.add_argument("--save-every", type=int, default=50)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--gpu", default="cuda:0")
    parser.add_argument("--max-batches", type=int, default=None, help="Optional smoke-test limit of training batches per epoch.")
    parser.add_argument("--name", default=None, help="Run name (default: current date and time).")
    parser.add_argument("--checkpoint-dir", type=Path, default=Path("checkpoints/low_level"))
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if not args.validation:
        os.environ["BRAINFLORA_NO_VALIDATION"] = "1"
    from Retrieval.train_retrieval import build_dataset, default_data_path, set_seed
    from data_preparing.common import feature_cache_path, resolve_path, split_name, split_training_dataset

    set_seed(args.seed)
    device = torch.device(args.gpu if torch.cuda.is_available() else "cpu")
    subjects = args.subjects or [DEFAULT_SUBJECT[args.modality]]
    data_path = Path(resolve_path(args.data_path or default_data_path(args.modality)))
    train_dataset = build_dataset(args.modality, data_path, subjects, train=True)
    test_dataset = build_dataset(args.modality, data_path, subjects, train=False)
    train_samples, val_samples = split_training_dataset(train_dataset)

    vae = load_vae(args.vae, device, args.local_files_only)
    train_latents = image_latents(vae, list(train_dataset.img), feature_cache_path(f"{args.modality}_vae_latents_512_train.pt"), device)
    test_latents = image_latents(vae, list(test_dataset.img), feature_cache_path(f"{args.modality}_vae_latents_512_test.pt"), device)

    sample = train_dataset[0][1]
    num_channels, sequence_length = (1, sample.shape[-1]) if sample.ndim == 1 else (sample.shape[0], sample.shape[-1])
    model = LowLevelEncoder(num_channels, sequence_length, subjects).to(device)
    loss_fn = LowLevelLoss(
        vae=vae,
        latent_loss=args.latent_loss,
        contrastive_weight=args.contrastive_weight,
        image_weight=args.image_weight,
        perceptual_weight=args.perceptual_weight,
        perceptual_net=args.perceptual_net,
        decode_samples=args.decode_samples,
    ).to(device)
    optimizer = AdamW(model.parameters(), lr=args.lr)

    train_loader = DataLoader(train_samples, batch_size=args.batch_size, shuffle=True, num_workers=0, drop_last=True)
    val_loader = DataLoader(val_samples, batch_size=args.batch_size, shuffle=False, num_workers=0) if val_samples is not None else None
    test_loader = DataLoader(test_dataset, batch_size=args.batch_size, shuffle=False, num_workers=0)
    if args.max_batches:
        import itertools

        train_loader = list(itertools.islice(train_loader, args.max_batches))

    run_name = args.name or dt.datetime.now().strftime("%m-%d_%H-%M")
    run_dir = Path(resolve_path(args.checkpoint_dir)) / args.modality / run_name
    run_dir.mkdir(parents=True, exist_ok=True)
    run_config = {key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items()}
    run_config.update(split=split_name(), subjects=subjects, train_samples=len(train_samples), val_samples=len(val_samples) if val_samples is not None else 0)
    (run_dir / "run_config.json").write_text(json.dumps(run_config, indent=2) + "\n")
    print(f"Low-level encoder: {num_channels} x {sequence_length} -> 4 x 64 x 64, {sum(p.numel() for p in model.parameters()) / 1e6:.1f}M parameters")

    def checkpoint(name: str, epoch: int) -> None:
        torch.save({"model": model.state_dict(), "config": model.config(), "modality": args.modality, "epoch": epoch}, run_dir / name)

    # Selection uses the latent loss only, so that runs with different loss weights are comparable.
    latent_only = LowLevelLoss(latent_loss=args.latent_loss)
    history, best_val, best_epoch = [], float("inf"), 0
    for epoch in range(1, args.epochs + 1):
        row = {"epoch": epoch}
        row.update({f"train_{k}": v for k, v in run_epoch(model, loss_fn, train_loader, train_latents, device, optimizer).items()})
        with torch.no_grad():
            row["test_latent"] = run_epoch(model, latent_only, test_loader, test_latents, device)["latent"]
            if val_loader is not None:
                row["val_latent"] = run_epoch(model, latent_only, val_loader, train_latents, device)["latent"]
                if row["val_latent"] < best_val:
                    best_val, best_epoch = row["val_latent"], epoch
                    checkpoint("best_val.pth", epoch)
                row["best_val_epoch"] = best_epoch
        if epoch % args.save_every == 0 or epoch == args.epochs:
            checkpoint(f"{epoch}.pth", epoch)
        history.append(row)
        (run_dir / "metrics.json").write_text(json.dumps(history, indent=2) + "\n")
        print(" | ".join(f"{k}={v:.4f}" if isinstance(v, float) else f"{k}={v}" for k, v in row.items()), flush=True)

    selected = run_dir / ("best_val.pth" if best_epoch else f"{args.epochs}.pth")
    model.load_state_dict(torch.load(selected, map_location=device, weights_only=False)["model"])
    save_previews(model, vae, test_dataset, test_latents, device, run_dir / "previews")
    print(f"Selected checkpoint: {selected}" + (f" (validation, epoch {best_epoch})" if best_epoch else " (no validation set)"))


if __name__ == "__main__":
    main()
