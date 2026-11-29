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
        _CFG = _load_with_base(config_path())
    return _CFG


def _load_with_base(path: Path):
    """Load a YAML file; ``base: other.yaml`` (relative to it) is loaded first and overridden."""
    cfg = OmegaConf.load(path)
    base = cfg.pop("base", None)
    if base:
        cfg = OmegaConf.merge(_load_with_base(path.parent / str(base)), cfg)
    return cfg


def resolve_path(path) -> str:
    """Resolve a path from the config relative to the repository root.

    Symbolic links are expanded, so that data folders may be links to another disk.
    If ``BRAINFLORA_DATA_DIR`` is set, paths that start with ``./data/`` are looked up
    in that folder instead of ``<repository>/data``.
    """
    path = Path(str(path)).expanduser()
    data_dir = os.environ.get("BRAINFLORA_DATA_DIR")
    if data_dir and not path.is_absolute() and path.parts[:1] == ("data",):
        # Keep the data somewhere else (e.g. a fast local disk) without editing the config.
        return os.path.realpath(Path(data_dir).joinpath(*path.parts[1:]))
    return os.path.realpath(path if path.is_absolute() else PROJECT_ROOT / path)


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
    return os.path.realpath(os.path.join(cache_dir, filename))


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


def _concept_file(key: str) -> frozenset[str]:
    path = OmegaConf.select(load_config(), key, default=None)
    if not path:
        return frozenset()
    with open(resolve_path(path), encoding="utf-8") as handle:
        return frozenset(line.strip() for line in handle if line.strip() and not line.startswith("#"))


def excluded_concepts() -> frozenset[str]:
    """Concepts removed from every training set (``split.exclude_concepts_file``)."""
    return _concept_file("split.exclude_concepts_file")


def validation_enabled() -> bool:
    """False when ``BRAINFLORA_NO_VALIDATION=1`` (set by ``--no-validation``).

    Without a validation set the validation concepts stay in the training set and a
    fixed epoch has to be used, as was done for the paper.
    """
    return os.environ.get("BRAINFLORA_NO_VALIDATION", "0").strip().lower() not in {"1", "true", "yes", "on"}


def validation_concepts() -> frozenset[str]:
    """Training concepts set aside for model selection (``split.val_concepts_file``)."""
    if not validation_enabled():
        return frozenset()
    return _concept_file("split.val_concepts_file") - excluded_concepts()


def concept_names(dataset) -> list[str]:
    """Concept of every class index of a BrainFLORA dataset, in label order."""
    names = []
    for text in dataset.text:
        names.append(strip_prefix(text.replace("This picture is ", "", 1).strip()))
    return names


def split_training_dataset(dataset, verbose: bool = True):
    """Split a training dataset into ``(training samples, validation samples)``.

    Held-out concepts (``split.exclude_concepts_file``) are dropped, validation
    concepts (``split.val_concepts_file``) are moved to the validation set. If neither
    list applies (e.g. the paper split with ``--no-validation``) ``(dataset, None)`` is
    returned.
    Otherwise the parts are ``torch.utils.data.Subset`` objects; labels keep their
    original numbering, so image-feature lookups inside the dataset stay valid.
    """
    excluded, validation = excluded_concepts(), validation_concepts()
    if not excluded and not validation:
        return dataset, None
    labels = dataset.labels
    if isinstance(labels, (list, tuple)):  # fMRI keeps one label tensor per subject
        labels = torch.cat(list(labels), dim=0)
    labels = labels.long()
    names = concept_names(dataset)
    is_excluded = torch.tensor([name in excluded for name in names], dtype=torch.bool)
    is_validation = torch.tensor([name in validation for name in names], dtype=torch.bool)
    train_index = torch.nonzero(~is_excluded[labels] & ~is_validation[labels]).flatten().tolist()
    val_index = torch.nonzero(is_validation[labels]).flatten().tolist()
    if verbose:
        print(
            f"[split:{split_name()}] {getattr(dataset, 'modal', '?')}: {len(names)} concepts -> "
            f"{int((~is_excluded & ~is_validation).sum())} training, {int(is_validation.sum())} validation, "
            f"{int(is_excluded.sum())} held out | samples: {len(train_index)} training, {len(val_index)} validation"
        )
    val_subset = torch.utils.data.Subset(dataset, val_index) if val_index else None
    return torch.utils.data.Subset(dataset, train_index), val_subset


def apply_training_split(dataset, verbose: bool = True):
    """Training samples of the active split (see ``split_training_dataset``)."""
    return split_training_dataset(dataset, verbose)[0]


@torch.no_grad()
def validation_top1(forward, val_subset, device, batch_size: int = 128) -> float:
    """Single-trial image retrieval accuracy on the validation concepts.

    ``forward(data, subject_names, modality)`` returns the neural embeddings. Every
    validation trial is matched against the CLIP features of all validation images of
    its modality; the result is the fraction of trials whose own image ranks first.
    """
    base = val_subset.dataset
    loader = torch.utils.data.DataLoader(val_subset, batch_size=batch_size, shuffle=False, num_workers=0)
    features, image_index = [], []
    for batch in loader:
        modal, data, image_idx, subjects = batch[0], batch[1], batch[8], batch[9]
        output = forward(data.to(device).float(), subjects, modal[0])
        output = output[0] if isinstance(output, (tuple, list)) else output
        features.append(output.float().cpu())
        image_index.append(image_idx.cpu())
    features, image_index = torch.cat(features), torch.cat(image_index)
    images, target = torch.unique(image_index, return_inverse=True)
    gallery = base.img_features[images].float()
    if gallery.ndim == 3:
        gallery = gallery.mean(dim=1)
    predicted = (features @ gallery.T).argmax(dim=1)
    return float((predicted == target).float().mean().item())
