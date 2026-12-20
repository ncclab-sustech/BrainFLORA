# BrainFLORA: reproduction

Configuration and results behind the [README](../README.md). Commands are run from the repository root.

[Data layout](#data-layout) · [Data splits](#data-splits) · [Retrieval](#retrieval) · [Reconstruction](#reconstruction-training) · [Known issues](#known-issues)

## Data Layout

```text
data/
├── THINGS_EEG/
│   ├── Preprocessed_data_250Hz/sub-01 ... sub-10
│   └── images_set/{training_images,test_images}
├── THINGS_MEG/
│   ├── preprocessed_newsplit/sub-01 ... sub-04
│   └── images_set_filter/{training_images,test_images}
└── fmri_dataset/
    ├── Preprocessed/sub-01 ... sub-03
    ├── Preprocessed_visual/sub-01 ... sub-03   # optional, see FMRI_VOXELS.md
    └── images/{train_images,test_images}
checkpoints/                      # from Hugging Face
data_preparing/*_features_*.pt    # CLIP target features, from Hugging Face
```

Paths are set in `configs/config.yaml`; the folders may be symbolic links.

## Data Splits

The split is selected with `BRAINFLORA_CONFIG` (default: `configs/config.yaml`).

| Config | EEG train / test | MEG train / test | fMRI train / test |
| --- | --- | --- | --- |
| `configs/config.yaml` (paper) | 1,654 / 200 concepts | 1,654 / 200 concepts | 720 concepts / 100 images |
| `configs/fmri_unseen.yaml` | – | – | 620 concepts / 100 images |
| `configs/clean.yaml` | 1,482 / 200 concepts | 1,482 concepts / 200 images | 461 concepts / 100 images |

- **Paper split**: the fMRI test images belong to trained concepts; the EEG and MEG test concepts are not trained.
- **`fmri_unseen`**: the fMRI test concepts are removed from training.
- **`clean`**: a test concept of any dataset is removed from all three training sets.
- **Validation**: every script holds out the concepts of `splits/val_concepts.txt` (149 for EEG and MEG, 45 for fMRI, in no test set) and saves the best model as `best_val.pth`. `--no-validation` trains on all concepts for a fixed number of epochs, as in the paper.

## Retrieval

| Model | Command | Batch | Loss | Epochs |
| --- | --- | --- | --- | --- |
| EEG encoder | `python Retrieval/train_retrieval.py --modality eeg` | 512 | 0.99 × image + 0.01 × text contrastive | 150 |
| MEG encoder | `python Retrieval/train_retrieval.py --modality meg` | 300 | image contrastive | 150 |
| fMRI encoder | `python Retrieval/train_retrieval.py --modality fmri` | 150 | 0.99 × image + 0.01 × text contrastive | 150 |
| Unified (projection on the frozen encoders) | `python train/train_unified_encoder.py --task retrieval --depth 2 --epochs 60 --no-validation --encoder_paths eeg=... meg=... fmri=...` | 250 | image contrastive | 60 |

Encoders: AdamW, learning rate 3e-4, L2-normalised CLIP targets. Evaluate with `python eval/reproduce_retrieval.py`.

Top-1 / Top-5 accuracy in %, mean over subjects (EEG and MEG: 200-way, fMRI: 100-way), paper split:

| Model | EEG | MEG | fMRI |
| --- | --- | --- | --- |
| BrainFLORA-uni, paper | 25.35 / 57.30 | 8.00 / 24.38 | 26.33 / 57.33 |
| BrainFLORA-uni, released checkpoints | 25.25 / 57.35 | 8.62 / 24.38 | 24.67 / 53.33 |
| BrainFLORA-multi, paper | 25.05 / 56.35 | 6.88 / 23.38 | 28.33 / 63.33 |
| BrainFLORA-multi, retrained on the released encoders | 25.85 / 57.20 | 8.75 / 22.88 | 25.00 / 55.33 |

fMRI encoder retrained with this code, mean ± standard deviation over seeds:

| Split | Training concepts | `best_val.pth` | Last epoch | Runs |
| --- | --- | --- | --- | --- |
| Paper, `--no-validation` | 720 | – | 19.9 ± 3.1 / 53.3 ± 3.2 | 7 |
| Paper | 675 | **24.4 ± 2.1 / 57.4 ± 5.1** | 21.2 ± 3.6 / 52.6 ± 4.6 | 3 |
| `fmri_unseen` | 575 | **20.3 ± 2.8 / 49.0 ± 1.5** | 15.4 ± 1.0 / 48.4 ± 3.4 | 3 |

fMRI retrieval of the single-modality and the multimodal model, `best_val.pth`, 3 seeds each:

| Split | BrainFLORA-uni | BrainFLORA-multi |
| --- | --- | --- |
| Paper | 24.4 ± 2.1 / 57.4 ± 5.1 | 27.2 ± 5.7 / 59.7 ± 6.7 |
| `fmri_unseen` | 20.3 ± 2.8 / 49.0 ± 1.5 | 21.2 ± 5.0 / 51.4 ± 4.2 |

- **Multi**: universal projection trained for 60 epochs on the frozen encoders (EEG and MEG: one validation-split encoder each; fMRI: the encoder of the same seed). In `fmri_unseen` the fMRI test concepts are removed from the training data of all three modalities.
- **Difference**: the paired Top-1 differences (multi − uni) are −1.0 / +3.0 / +6.3 (paper) and −1.0 / 0.0 / +3.7 (`fmri_unseen`), i.e. within the run-to-run variation.
- **Speed**: these runs computed the outputs of the frozen encoders once (evaluation mode). With the same encoders, `train/train_unified_encoder.py` gave 22.3 / 54.0 for seed 42 of the paper split (here: 21.0 / 52.0).

## Reconstruction Training

Reconstruction has its own objective and script; a retrieval checkpoint cannot drive the image generator.

| Part | Script | Setting |
| --- | --- | --- |
| Reconstruction model | `train/train_reconstruction.py` | frozen released encoders; MoE projection and diffusion prior trained with 30 × MSE + 1 × contrastive + 30 × prior loss; batch 250, 150 epochs, learning rate 3e-4 (prior 1e-3) |
| Low-level encoder (optional) | `train/train_low_level.py` | one per subject; MSE to the SDXL-VAE latent of the image |
| Image generation | `eval/FLORA_inference_reconst.py` | prior: 10 steps, guidance 2; SDXL-Turbo with IP-Adapter: 4 steps |
| Metrics | `eval/evaluate_reconstruction_metrics.py` | all 3,100 test images, mean over subjects |

```bash
# 1. reconstruction model (EEG + MEG + fMRI jointly); saves best_val.pth and prior_diffusion/best_val.pth
python train/train_reconstruction.py --modalities eeg meg fmri --output_dir outputs/reconstruction

# 2. images; without the checkpoint arguments the pair from Hugging Face is used
python eval/FLORA_inference_reconst.py \
  --encoder-checkpoint outputs/reconstruction/<run>/best_val.pth \
  --prior-checkpoint outputs/reconstruction/<run>/prior_diffusion/best_val.pth \
  --output-dir outputs/reconstruction_png_full

# 3. metrics
python eval/evaluate_reconstruction_metrics.py --recon-root outputs/reconstruction_png_full
```

### Low-Level Reconstruction

The low-level encoder predicts the VAE latent of the image, and the generation starts from it instead of from noise.

```bash
python train/train_low_level.py --modality eeg --subjects sub-08
python eval/FLORA_inference_reconst.py --modalities eeg --subjects sub-08 \
  --low-level-checkpoints eeg=<run>/best_val.pth --img2img-strength 0.5
```

`--low-level-alpha A` starts from `A × low-level latent + (1 − A) × latent of the high-level image` (default 1). The results below use 1 for EEG and MEG and 0.5 for fMRI, chosen on validation trials.

### Reconstruction Results

↑ higher is better, ↓ lower is better.

| Dataset | Pipeline | PixCorr ↑ | SSIM ↑ | AlexNet(2) ↑ | AlexNet(5) ↑ | Inception ↑ | CLIP ↑ | EffNet-B ↓ | SwAV ↓ |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| THINGS-EEG2 | High-level | 0.112 | 0.331 | 0.701 | 0.758 | 0.652 | 0.698 | 0.915 | 0.600 |
| | High-level + low-level | 0.176 | 0.411 | 0.718 | 0.770 | 0.653 | 0.704 | 0.915 | 0.582 |
| THINGS-MEG | High-level | 0.073 | 0.240 | 0.602 | 0.693 | 0.617 | 0.695 | 0.945 | 0.649 |
| | High-level + low-level | 0.118 | 0.345 | 0.611 | 0.699 | 0.621 | 0.710 | 0.940 | 0.631 |
| THINGS-fMRI | High-level | 0.093 | 0.301 | 0.706 | 0.778 | 0.704 | 0.759 | 0.906 | 0.604 |
| | High-level + low-level | 0.111 | 0.353 | 0.683 | 0.777 | 0.683 | 0.751 | 0.915 | 0.599 |

- **Model**: one run with the default settings (seed 42, paper split, validation-selected at epoch 72).
- **Weights**: the encoder/prior pair is on Hugging Face under `checkpoints/reconstruction_checkpoints/retrained/`; the low-level encoders are not uploaded.
- **Paper**: these numbers come from a new training run and are not directly comparable with the reconstruction table of the paper.

## Known Issues

- **Unified checkpoint**: `Unified_EEG+MEG+fMRI_EEG_01-27_02-32_60.pth` is not the BrainFLORA-multi model of the paper (21.30 / 8.25 / 20.67 Top-1); its fMRI encoder is an epoch-50 checkpoint. Retrain the projection with the command under [Retrieval](#retrieval).
- **Reconstruction checkpoint**: `reconstruction_checkpoints/150.pth` was trained with the retrieval loss; use `reconstruction_checkpoints/retrained/`.
- **fMRI training features**: the released `fMRI_ViT-H-14_features_train.pt` lists the 12 images of a concept in another order than the trials. The data loader computes its own file (`..._train_sorted.pt`); the released fMRI checkpoint is not affected.
- **MEG training folders**: in the paper split, the trials of 17 training concepts (1% of the training set) are paired with the images of a neighbouring concept. `configs/paper_fixed.yaml` uses the corrected order; the test set is not affected.
- **Training recipe**: between June and November 2026, `Retrieval/train_retrieval.py` used one recipe for all modalities (batch 100, image loss only). Results from that version are not comparable with the paper.
