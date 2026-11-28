"""Shared configuration helpers for the BrainFLORA data loaders.

Everything that used to be hard-coded in the three loaders (config file, device,
feature cache location, CLIP weights) is resolved here, together with the
training-split filter that removes held-out concepts from a training set.

The active configuration file is ``configs/config.yaml`` (the split used in the
paper) unless the environment variable ``BRAINFLORA_CONFIG`` names another one,
e.g. ``BRAINFLORA_CONFIG=configs/clean.yaml``.
"""

from __future__ import annotations

import os
import re
from pathlib import Path

import torch
from omegaconf import OmegaConf

PROJECT_ROOT = Path(__file__).resolve().parents[1]

_CFG = None


def config_path() -> Path:
    path = Path(os.environ.get("BRAINFLORA_CONFIG", "configs/config.yaml")).expanduser()
    return path if path.is_absolute() else PROJECT_ROOT / path


def load_config():
    """Load (once) the active YAML configuration."""
    global _CFG
    if _CFG is None:
        path = config_path()
        cfg = OmegaConf.load(path)
        # ``base: other.yaml`` (relative to this file) is loaded first and overridden.
        base = cfg.pop("base", None)
        if base:
            cfg = OmegaConf.merge(OmegaConf.load(path.parent / str(base)), cfg)
        _CFG = cfg
    return _CFG


def resolve_path(path) -> str:
    """Resolve a path from the config relative to the repository root."""
    path = Path(str(path)).expanduser()
    return str(path if path.is_absolute() else PROJECT_ROOT / path)


def split_name() -> str:
    return str(OmegaConf.select(load_config(), "split.name", default="paper"))


def feature_device() -> str:
    """Device used to pre-compute CLIP features (``BRAINFLORA_FEATURE_DEVICE``)."""
    default = "cuda" if torch.cuda.is_available() else "cpu"
    return os.environ.get("BRAINFLORA_FEATURE_DEVICE", default)


def feature_cache_path(filename: str) -> str:
    """Location of a cached CLIP feature file for the active configuration."""
    cache_dir = os.environ.get("BRAINFLORA_FEATURE_CACHE_DIR") or OmegaConf.select(
        load_config(), "features.cache_dir", default="./data_preparing"
    )
    cache_dir = resolve_path(cache_dir)
    os.makedirs(cache_dir, exist_ok=True)
    return os.path.join(cache_dir, filename)


def create_openclip(model_type: str, device: str):
    """Create the OpenCLIP model used for retrieval/reconstruction targets.

    Returns ``(model, image_transform)``. ``features.openclip_pretrained`` may be an
    OpenCLIP tag or a local weight file; ``features.image_transform`` selects the
    OpenCLIP ``train`` transform (random resized crop, as used for the paper) or the
    deterministic ``val`` transform.
    """
    import open_clip

    cfg = load_config()
    pretrained = os.environ.get(
        "BRAINFLORA_OPENCLIP_PRETRAINED",
        str(OmegaConf.select(cfg, "features.openclip_pretrained", default="laion2b_s32b_b79k")),
    )
    model, preprocess_train, preprocess_val = open_clip.create_model_and_transforms(
        model_type, pretrained=pretrained, precision="fp32", device=device
    )
    model.eval()
    transform_name = str(OmegaConf.select(cfg, "features.image_transform", default="train"))
    if transform_name not in {"train", "val"}:
        raise ValueError(f"features.image_transform must be 'train' or 'val', got {transform_name!r}")
    seed = OmegaConf.select(cfg, "features.seed", default=None)
    if seed is not None:
        torch.manual_seed(int(seed))
    return model, (preprocess_train if transform_name == "train" else preprocess_val)


class _ImageFiles(torch.utils.data.Dataset):
    def __init__(self, paths, transform):
        self.paths, self.transform = list(paths), transform

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, index):
        from PIL import Image

        return self.transform(Image.open(self.paths[index]).convert("RGB"))


def encode_images(model, transform, image_paths, device: str, batch_size: int = 256) -> torch.Tensor:
    """OpenCLIP image embeddings (un-normalised, on the CPU) in the order of ``image_paths``.

    Images are decoded in ``BRAINFLORA_FEATURE_WORKERS`` worker processes (default 8).
    """
    workers = int(os.environ.get("BRAINFLORA_FEATURE_WORKERS", "8"))
    loader = torch.utils.data.DataLoader(
        _ImageFiles(image_paths, transform), batch_size=batch_size, shuffle=False, num_workers=workers
    )
    features = []
    with torch.no_grad():
        for batch in loader:
            features.append(model.encode_image(batch.to(device)).cpu())
    return torch.cat(features, dim=0)


# ---------------------------------------------------------------------------
# Training-split filter
# ---------------------------------------------------------------------------

def strip_prefix(name: str) -> str:
    """'00012_album' -> 'album'; names without a numeric prefix are unchanged."""
    return re.sub(r"^\d+_", "", name)


def excluded_concepts() -> frozenset[str]:
    """Concepts removed from every training set (``split.exclude_concepts_file``)."""
    path = OmegaConf.select(load_config(), "split.exclude_concepts_file", default=None)
    if not path:
        return frozenset()
    with open(resolve_path(path), encoding="utf-8") as handle:
        return frozenset(line.strip() for line in handle if line.strip() and not line.startswith("#"))


def concept_names(dataset) -> list[str]:
    """Concept of every class index of a BrainFLORA dataset, in label order."""
    names = []
    for text in dataset.text:
        names.append(strip_prefix(text.replace("This picture is ", "", 1).strip()))
    return names


def training_keep_indices(dataset, excluded: frozenset[str]) -> list[int]:
    """Indices of the training samples whose concept is not held out."""
    labels = dataset.labels
    if isinstance(labels, (list, tuple)):  # fMRI keeps one label tensor per subject
        labels = torch.cat(list(labels), dim=0)
    names = concept_names(dataset)
    is_excluded = torch.tensor([name in excluded for name in names], dtype=torch.bool)
    return torch.nonzero(~is_excluded[labels.long()]).flatten().tolist()


def apply_training_split(dataset, verbose: bool = True):
    """Drop the held-out concepts of the active split from a training dataset.

    With the paper configuration nothing is excluded and the dataset is returned
    unchanged. Otherwise a ``torch.utils.data.Subset`` is returned; labels keep their
    original numbering, so image-feature lookups inside the dataset stay valid.
    """
    excluded = excluded_concepts()
    if not excluded:
        return dataset
    keep = training_keep_indices(dataset, excluded)
    if verbose:
        names = concept_names(dataset)
        n_removed = sum(name in excluded for name in names)
        print(
            f"[split:{split_name()}] {getattr(dataset, 'modal', '?')}: removed {n_removed} of "
            f"{len(names)} training concepts, kept {len(keep)} of {len(dataset)} samples"
        )
    return torch.utils.data.Subset(dataset, keep)
