"""Low-level reconstruction: neural signal -> SDXL-VAE latent (4 x 64 x 64).

The encoder and the latent regression follow the low-level pipeline of
EEG_Image_decode (``Generation/train_vae_latent_512_low_level_no_average.py``,
https://github.com/dongyangli-del/EEG_Image_decode). Here it also accepts MEG and
fMRI and several subjects, and the optional losses of the paper (contrastive, image
reconstruction, perceptual) can be switched on.
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

LATENT_SHAPE = (4, 64, 64)


def _upsampler(width: int) -> nn.Sequential:
    """Transposed-convolution decoder (1 x 1) -> (4, 64, 64), as in EEG_Image_decode."""
    channels = [width, 1024, 512, 256, 128, 64, 32]
    layers: list[nn.Module] = []
    for c_in, c_out in zip(channels[:-1], channels[1:]):
        layers += [nn.ConvTranspose2d(c_in, c_out, kernel_size=4, stride=2, padding=1), nn.BatchNorm2d(c_out), nn.ReLU(inplace=True)]
    layers += [nn.ConvTranspose2d(32, 16, kernel_size=1), nn.BatchNorm2d(16), nn.ReLU(inplace=True)]
    layers += [nn.ConvTranspose2d(16, LATENT_SHAPE[0], kernel_size=1)]
    return nn.Sequential(*layers)


class LowLevelEncoder(nn.Module):
    """Subject-wise linear layer followed by an upsampling CNN.

    ``x`` is ``(batch, channels, time)`` for EEG/MEG or ``(batch, voxels)`` for fMRI.
    For EEG (63 channels) the layout is the one of EEG_Image_decode:
    ``Linear(time, 128)`` per channel -> 63 * 128 = 8064 features -> upsampler.
    """

    def __init__(self, num_channels: int, sequence_length: int, subjects: list[str], hidden: int = 128, width: int = 8064):
        super().__init__()
        self.num_channels, self.sequence_length, self.subjects = num_channels, sequence_length, list(subjects)
        self.hidden = width if num_channels == 1 else hidden
        self.width = width
        self.subject_wise_linear = nn.ModuleDict({s: nn.Linear(sequence_length, self.hidden) for s in self.subjects})
        flat = num_channels * self.hidden
        self.to_width = nn.Identity() if flat == width else nn.Linear(flat, width)
        self.logit_scale = nn.Parameter(torch.ones([]) * np.log(1 / 0.07))
        self.upsampler = _upsampler(width)

    def config(self) -> dict:
        return {
            "num_channels": self.num_channels,
            "sequence_length": self.sequence_length,
            "subjects": self.subjects,
            "hidden": 128 if self.num_channels == 1 else self.hidden,
            "width": self.width,
        }

    def forward(self, x: torch.Tensor, subjects) -> torch.Tensor:
        if x.ndim == 2:
            x = x.unsqueeze(1)
        if isinstance(subjects, str):
            subjects = [subjects] * x.shape[0]
        subjects = [self.subjects[0]] * x.shape[0] if len(self.subjects) == 1 else list(subjects)
        features = x.new_zeros(x.shape[0], x.shape[1], self.hidden)
        for subject in set(subjects):
            if subject not in self.subject_wise_linear:
                raise KeyError(f"The low-level encoder was not trained on {subject}; it knows {self.subjects}.")
            rows = torch.tensor([i for i, s in enumerate(subjects) if s == subject], device=x.device)
            features[rows] = self.subject_wise_linear[subject](x[rows])
        features = self.to_width(features.flatten(1))
        return self.upsampler(features.view(features.shape[0], self.width, 1, 1))


def load_low_level_encoder(path, device="cpu") -> LowLevelEncoder:
    """Rebuild an encoder from a checkpoint written by ``train/train_low_level.py``."""
    state = torch.load(path, map_location="cpu", weights_only=False)
    model = LowLevelEncoder(**state["config"])
    model.load_state_dict(state["model"])
    return model.to(device).eval()


class LowLevelLoss(nn.Module):
    """Latent regression with optional contrastive, image and perceptual terms.

    ``latent`` is the only term by default, which is what worked best in the paper.
    The image and perceptual terms decode ``decode_samples`` latents of each batch with
    the frozen VAE (memory grows quickly with that number).
    """

    def __init__(
        self,
        vae=None,
        latent_loss: str = "mse",
        contrastive_weight: float = 0.0,
        image_weight: float = 0.0,
        perceptual_weight: float = 0.0,
        perceptual_net: str = "alex",
        decode_samples: int = 4,
    ):
        super().__init__()
        self.latent_fn = {"mse": F.mse_loss, "l1": F.l1_loss}[latent_loss]
        self.contrastive_weight, self.image_weight, self.perceptual_weight = contrastive_weight, image_weight, perceptual_weight
        self.decode_samples = decode_samples
        self.vae = [vae]  # in a list: the frozen VAE is not a sub-module of the loss
        self.lpips = None
        if perceptual_weight > 0:
            import lpips  # pip install lpips

            self.lpips = lpips.LPIPS(net=perceptual_net, verbose=False).eval().requires_grad_(False)
        if (image_weight > 0 or perceptual_weight > 0) and vae is None:
            raise ValueError("The image and perceptual losses need the VAE.")

    @property
    def needs_decoding(self) -> bool:
        return self.image_weight > 0 or self.perceptual_weight > 0

    def forward(self, predicted: torch.Tensor, target: torch.Tensor, logit_scale: torch.Tensor | None = None) -> dict[str, torch.Tensor]:
        terms = {"latent": self.latent_fn(predicted, target)}
        total = terms["latent"]
        if self.contrastive_weight > 0:
            a = F.normalize(predicted.flatten(1), dim=-1)
            b = F.normalize(target.flatten(1), dim=-1)
            scale = logit_scale.exp() if logit_scale is not None else 1.0
            logits = scale * a @ b.T
            labels = torch.arange(len(a), device=a.device)
            terms["contrastive"] = (F.cross_entropy(logits, labels) + F.cross_entropy(logits.T, labels)) / 2
            total = total + self.contrastive_weight * terms["contrastive"]
        if self.needs_decoding:
            vae = self.vae[0]
            n = min(self.decode_samples, predicted.shape[0])
            rows = torch.randperm(predicted.shape[0], device=predicted.device)[:n]
            image = vae.decode(predicted[rows].to(vae.dtype)).sample.float().clamp(-1, 1)
            with torch.no_grad():
                reference = vae.decode(target[rows].to(vae.dtype)).sample.float().clamp(-1, 1)
            if self.image_weight > 0:
                terms["image"] = F.l1_loss(image, reference)
                total = total + self.image_weight * terms["image"]
            if self.perceptual_weight > 0:
                terms["perceptual"] = self.lpips(image, reference).mean()
                total = total + self.perceptual_weight * terms["perceptual"]
        terms["total"] = total
        return terms
