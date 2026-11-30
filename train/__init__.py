"""
BrainFLORA training scripts package.

- train_unified_encoder: unified encoder for retrieval (contrastive loss) and captioning
- train_reconstruction: reconstruction model (regression to the image embedding + diffusion prior)
- train_low_level: optional low-level branch for reconstruction
"""

__all__ = [
    'train_unified_encoder',
    'train_reconstruction',
    'train_low_level',
]
