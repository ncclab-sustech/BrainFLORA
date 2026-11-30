# BrainFLORA: reproduction notes

Details behind the [README](../README.md): data layout, data splits, training recipes, reproduction results and known issues of the released files. Commands are run from the repository root.

<p>
  <a href="#data-layout">Data layout</a> ·
  <a href="#data-splits">Data splits</a> ·
  <a href="#training">Training</a> ·
  <a href="#low-level-reconstruction">Low-level reconstruction</a> ·
  <a href="#reproduction-results">Results</a> ·
  <a href="#known-issues">Known issues</a>
</p>

## Data Layout

Expected layout under `data/` (paths can be changed in `configs/config.yaml`; folders may be symbolic links):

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
    └── images/{train_images,test_images}
checkpoints/                      # single-modality and unified checkpoints from Hugging Face
data_preparing/*_features_*.pt    # CLIP target features from Hugging Face (features/data_preparing)
```

## Data Splits

Every training and evaluation script reads its data paths, feature cache and split from one configuration file. `configs/config.yaml` is the default; select another one with the `BRAINFLORA_CONFIG` environment variable.

| Configuration | Purpose | EEG (train / test) | MEG (train / test) | fMRI (train / test) |
| --- | --- | --- | --- | --- |
| `configs/config.yaml` | **Paper split**: every number in the paper | 1,654 / 200 concepts | 1,654 / 200 concepts, re-split to the THINGS-EEG2 concepts | 720 concepts / 100 images; the test concepts are training concepts |
| `configs/fmri_unseen.yaml` | fMRI alone, test concepts removed from training | – | – | 620 concepts / 100 images |
| `configs/meg_original.yaml` | MEG alone, original THINGS-MEG protocol | – | 1,654 concepts / 200 images × 12 repetitions | – |
| `configs/clean.yaml` | **Concept-disjoint split** for joint training | 1,482 / 200 concepts | 1,482 concepts / 200 images × 12 repetitions | 461 concepts / 100 images |
| `configs/paper_fixed.yaml` | Control: paper split with corrected MEG folder numbering | as paper | as paper | as paper |
| `configs/fmri_control.yaml` | Control for `fmri_unseen`: 100 random concepts that are *not* test concepts removed | – | – | 620 concepts / 100 images |

The training-set sizes are those of the split. By default the validation concepts are taken out of them (EEG and MEG: 149 concepts, fMRI: 45 concepts); see [Model selection](#model-selection).

```bash
# paper split (default)
python Retrieval/train_retrieval.py --modality fmri

# fMRI without its test concepts in training
BRAINFLORA_CONFIG=configs/fmri_unseen.yaml python Retrieval/train_retrieval.py --modality fmri

# concept-disjoint split for all three modalities
BRAINFLORA_CONFIG=configs/clean.yaml python Retrieval/train_retrieval.py --modality eeg
```

### Model selection

A fixed number of training epochs is not a safe default: the single-modality encoders overfit, and the test accuracy of the last epoch varies by several points between random seeds. Every configuration therefore sets a validation set aside:

- `splits/val_concepts.txt` lists 149 THINGS concepts that are in **no** test set of the three datasets (the validation concepts of the Omni-THINGS global-concept protocol). They are removed from every training set: 149 concepts for EEG and MEG, the 45 of them that THINGS-fMRI contains for fMRI.
- After every epoch the training scripts compute the single-trial image-retrieval accuracy on the validation concepts and save the best model as `best_val.pth`. This is the checkpoint to evaluate on the test set. The test set is never used for selection.
- `--no-validation` trains on all concepts and keeps fixed-epoch checkpoints (`150.pth` for the encoders, `60.pth` for the universal projection). This is the protocol of the paper; use it only to reproduce the paper numbers.

<details>
<summary><b>What differs between the paper split and the concept-disjoint split</b></summary>

- **Paper split.** THINGS-EEG2 keeps its original split. The THINGS-MEG *training* trials are re-split to the THINGS-EEG2 concepts, so a MEG test concept has 12 trials of 12 different images; they are averaged and the first image is the retrieval target. THINGS-fMRI keeps its original split, in which the 100 test images belong to 100 of the 720 training concepts. In joint training, 87 of the 200 EEG/MEG test concepts are fMRI training concepts and 86 of the 100 fMRI test concepts are EEG/MEG training concepts. The paper split therefore measures retrieval of unseen *images*.
- **Concept-disjoint split.** Every dataset keeps its own original test set (for MEG: the 200 original test images, 12 repetitions each). A concept that is a test concept of **any** dataset is removed from **all three** training sets (372 concepts, `splits/clean_exclude_concepts.txt`). CLIP targets are recomputed with the deterministic OpenCLIP transform. This split measures retrieval of unseen *concepts* for all three modalities.

</details>

<details>
<summary><b>Building the concept-disjoint split from the raw data</b></summary>

```bash
# THINGS-MEG with its original split, from the official pre-processed epochs of ds004212
python utils/build_clean_split.py meg \
  --epochs-dir /path/to/ds004212/derivatives/preprocessed \
  --things-meg-images /path/to/THINGS_MEG/images_set \
  --check-against data/THINGS_MEG/preprocessed_newsplit

# lists of held-out concepts (already in splits/)
python utils/build_clean_split.py manifest

# CLIP target features of a configuration
BRAINFLORA_CONFIG=configs/clean.yaml python utils/precompute_features.py
```

The paper files are not modified. `--check-against` verifies that the rebuilt training trials are identical to the paper files.

</details>

## Training

Dataset paths, the feature cache and the split come from the active configuration (see [Data Splits](#data-splits)); command-line arguments override the paths. Each run writes `run_config.json` (configuration, split, recipe, number of training samples) and `metrics.json` next to its checkpoints.

Single-modality encoders are trained with the recipe of the released checkpoints (AdamW, learning rate 3e-4, 150 epochs, no gradient clipping):

| Modality | Batch size | Steps per epoch | Loss |
| --- | --- | --- | --- |
| EEG | 512 | 1,292 | 0.99 × image + 0.01 × text contrastive loss; L2-normalised CLIP targets |
| MEG | 300 | 264 | image contrastive loss; neural and CLIP features L2-normalised |
| fMRI | 150 | 172 | 0.99 × image + 0.01 × text contrastive loss; L2-normalised CLIP targets |

The steps per epoch are those of the full paper training sets; they are stored in the released checkpoints (`num_batches_tracked` of the BatchNorm layers) and fix the batch sizes.

Train retrieval encoders (each run saves `best_val.pth`; add `--no-validation` for the fixed-epoch protocol of the paper):

```bash
# EEG
python Retrieval/train_retrieval.py \
  --modality eeg \
  --gpu cuda:0 \
  --output-dir outputs/contrast

# MEG
python Retrieval/train_retrieval.py \
  --modality meg \
  --gpu cuda:0 \
  --output-dir outputs/contrast

# fMRI
python Retrieval/train_retrieval.py \
  --modality fmri \
  --gpu cuda:0 \
  --output-dir outputs/contrast
```

Train the unified encoder for retrieval on top of the three single-modality encoders (they stay frozen; only the universal projection is trained). With the released encoders, which were trained on all concepts, add `--no-validation`; the BrainFLORA-multi row of Table 1 is reproduced with `--depth 2 --epochs 60`:

```bash
python train/train_unified_encoder.py \
  --task retrieval \
  --modalities eeg meg fmri \
  --encoder_paths eeg=checkpoints/eeg_01-06_01-46_150.pth meg=checkpoints/meg_01-11_14-50_150.pth fmri=checkpoints/fmri_01-18_01-35_150.pth \
  --depth 2 \
  --epochs 60 \
  --no-validation \
  --gpu cuda:0 \
  --output_dir outputs/contrast
```

Evaluate your own checkpoints on all subjects with `eval/reproduce_retrieval.py --eeg-checkpoint ... --meg-checkpoint ... --fmri-checkpoint ... --unified-checkpoint ... --unified-depth 2`.

## Reconstruction Training

Retrieval and reconstruction are trained with different objectives and different scripts. All of them train the universal (MoE) projection on top of the frozen single-modality encoders.

| Task | Script | Objective | Output used at test time |
| --- | --- | --- | --- |
| Retrieval | `train/train_unified_encoder.py --task retrieval` | contrastive loss | cosine similarity to the image embeddings |
| Reconstruction | `train/train_reconstruction.py` | 30 × MSE to the image embedding + 1 × contrastive loss + 30 × diffusion-prior loss | prior sample → IP-Adapter → SDXL-Turbo |
| Captioning | `train/train_unified_encoder.py --task caption` | MSE to the CLIP patch tokens + contrastive loss + caption prior loss | prior tokens → Shikra |

A retrieval checkpoint ranks images well, but its embeddings are not on the scale of the image embeddings (norm of 24-44 instead of 22, MSE above that of an all-zero prediction), so the diffusion prior and the image generator cannot use them. The reconstruction objective regresses the embedding itself.

```bash
# joint EEG + MEG + fMRI reconstruction model on the released encoders
python train/train_reconstruction.py \
  --modalities eeg meg fmri \
  --gpu cuda:0 \
  --output_dir outputs/reconstruction

# reconstruct and evaluate with the trained pair (the training script prints this command)
python eval/FLORA_inference_reconst.py \
  --encoder-checkpoint outputs/reconstruction/<run>/best_val.pth \
  --prior-checkpoint outputs/reconstruction/<run>/prior_diffusion/best_val.pth \
  --output-dir outputs/reconstruction_png_full
```

- The modality encoders are frozen and kept in evaluation mode, so their outputs are computed once; an epoch (about 2,800 steps) then takes under a minute on one GPU. Loading the three training sets takes much longer than the training itself.
- The contrastive term is MixCo (temperature 0.006) for the first 10% of the epochs and soft-CLIP (`--clip-temp`, default 0.125) afterwards; the prior is trained from 33% of the epochs on. The weights are `--mse-weight`, `--clip-weight` and `--prior-weight`.
- Model selection: after every epoch the prior is sampled for 1,000 validation trials per modality, and the pair with the highest two-way identification accuracy of the prior sample is saved as `best_val.pth` and `prior_diffusion/best_val.pth`. `--no-validation` trains on all concepts and saves the last epoch.
- The released encoders were trained on all concepts, including the validation concepts, so with them the validation score is optimistic (it still does not involve the test set). For a validation set that no part of the model has seen, pass encoders that were trained with the validation split (`--encoder_paths eeg=<run>/best_val.pth ...`).

### Reconstruction results

All 3,100 test images (EEG 10 subjects × 200, MEG 4 × 200, fMRI 3 × 100), mean over subjects, computed with `eval/evaluate_reconstruction_metrics.py`. PixCorr, SSIM, AlexNet(2), AlexNet(5), Inception and CLIP: higher is better; EffNet-B and SwAV: lower is better.

| Dataset | Model | PixCorr | SSIM | AlexNet(2) | AlexNet(5) | Inception | CLIP | EffNet-B | SwAV |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| THINGS-EEG2 | released `reconstruction_checkpoints/150.pth` | 0.089 | 0.296 | 0.680 | 0.730 | 0.616 | 0.652 | 0.940 | 0.629 |
| | retrained | 0.112 | 0.331 | 0.701 | 0.758 | 0.652 | 0.698 | 0.915 | 0.600 |
| | retrained + low-level | 0.176 | 0.411 | 0.718 | 0.770 | 0.653 | 0.704 | 0.915 | 0.582 |
| THINGS-MEG | released `reconstruction_checkpoints/150.pth` | 0.064 | 0.226 | 0.573 | 0.630 | 0.591 | 0.622 | 0.965 | 0.676 |
| | retrained | 0.073 | 0.240 | 0.602 | 0.693 | 0.617 | 0.695 | 0.945 | 0.649 |
| | retrained + low-level | 0.118 | 0.345 | 0.611 | 0.699 | 0.621 | 0.710 | 0.940 | 0.631 |
| THINGS-fMRI | released `reconstruction_checkpoints/150.pth` | 0.067 | 0.301 | 0.607 | 0.634 | 0.584 | 0.606 | 0.956 | 0.665 |
| | retrained | 0.093 | 0.301 | 0.706 | 0.778 | 0.704 | 0.759 | 0.906 | 0.604 |
| | retrained + low-level (`--low-level-alpha 0.5`) | 0.111 | 0.353 | 0.683 | 0.777 | 0.683 | 0.751 | 0.915 | 0.599 |

- "Retrained": the command above with the default settings (released encoders, 150 epochs, seed 42); the validation-selected pair is from epoch 72. One run; the spread over seeds has not been measured.
- "Retrained + low-level": the same model, with one low-level encoder per subject (`train/train_low_level.py`, latent MSE, `best_val.pth`; the validation optimum is reached after 2-4 epochs for EEG and fMRI and 7-9 epochs for MEG) and `--img2img-strength 0.5`. The low-level branch raises PixCorr and SSIM for all datasets; the high-level metrics are kept for EEG and MEG, and AlexNet(2) and Inception drop slightly for fMRI.
- For fMRI the start latent is `0.5 × low-level latent + 0.5 × latent of the high-level-only image` (`--low-level-alpha 0.5`). The weight was chosen among 0.25, 0.5, 0.75 and 1 on 300 validation trials (100 per subject), not on the test set; 0.5 had the best score averaged over the eight metrics (each metric scaled to 0-1 across the candidates). With the low-level latent alone (`--low-level-alpha 1`, as for EEG and MEG) the fMRI row is 0.144 / 0.387 / 0.672 / 0.736 / 0.667 / 0.752 / 0.916 / 0.602: more low-level similarity, less high-level similarity. Changing only `--img2img-strength` gave no better setting on the validation trials (0.75 removes most of the low-level gain).
- THINGS-fMRI is used with its original split, in which the 100 test images belong to trained concepts; the EEG and MEG test concepts are not in the training sets. A zero-shot fMRI reconstruction model would need all three parts (fMRI encoder, reconstruction model, low-level encoders) trained with `BRAINFLORA_CONFIG=configs/fmri_unseen.yaml`; this has not been run.
- The released `reconstruction_checkpoints/150.pth` behaves like a retrieval checkpoint (see [Known Issues](#known-issues)); the retrained model replaces it for reconstruction. The retrained pair is on Hugging Face (`checkpoints/reconstruction_checkpoints/retrained/best_val.pth` and `.../retrained/prior_diffusion/best_val.pth`) and is the default of `eval/FLORA_inference_reconst.py`; pass `--encoder-checkpoint` / `--prior-checkpoint` for the older pair or for your own run. The low-level encoders (14 GB for the 17 subjects) are not uploaded; train them with `train/train_low_level.py`.
- These numbers are not directly comparable with the reconstruction table of the paper (a different training run; EffNet-B additionally depends on the input scaling of the metric network, and this script feeds images in [0, 1]).

Other settings of the same script, high-level branch only (EEG / MEG / fMRI):

| Setting | AlexNet(5) | Inception | CLIP | SwAV |
| --- | --- | --- | --- | --- |
| released encoders, validation-selected (the model above) | 0.758 / 0.693 / 0.778 | 0.652 / 0.617 / 0.704 | 0.698 / 0.695 / 0.759 | 0.600 / 0.649 / 0.604 |
| released encoders, `--no-validation`, epoch 150 | 0.755 / 0.689 / 0.787 | 0.650 / 0.621 / 0.689 | 0.697 / 0.679 / 0.760 | 0.605 / 0.647 / 0.606 |
| released encoders, `--epochs 30`, validation-selected | 0.780 / 0.692 / 0.770 | 0.677 / 0.631 / 0.683 | 0.720 / 0.695 / 0.750 | 0.603 / 0.655 / 0.621 |
| encoders trained with the validation split, validation-selected | 0.739 / 0.683 / 0.724 | 0.641 / 0.608 / 0.635 | 0.683 / 0.679 / 0.682 | 0.610 / 0.649 / 0.614 |

## Low-Level Reconstruction

An optional second branch for reconstruction, ported from [EEG_Image_decode](https://github.com/dongyangli-del/EEG_Image_decode): a small encoder (subject-wise linear layer + upsampling CNN) predicts the 4 × 64 × 64 SDXL-VAE latent of the image, and SDXL starts from this latent (image-to-image) instead of from noise. The high-level branch is unchanged.

```bash
# 1. train the low-level encoder (one subject, 200 epochs, latent MSE; best_val.pth is selected on the validation concepts)
python train/train_low_level.py --modality eeg --subjects sub-08

# 2. reconstruct with the low-level latent as initialisation (denoising strength 0.5, as in the paper)
python eval/FLORA_inference_reconst.py --modalities eeg --subjects sub-08 \
  --low-level-checkpoints eeg=checkpoints/low_level/eeg/<run>/best_val.pth --img2img-strength 0.5
```

| Option of `train/train_low_level.py` | Loss term | Default |
| --- | --- | --- |
| `--latent-loss {mse,l1}` | regression on the VAE latent (`l1` is what EEG_Image_decode used) | `mse` |
| `--contrastive-weight W` | contrastive loss between predicted and target latents | 0 (off) |
| `--image-weight W` | L1 loss between the decoded images | 0 (off) |
| `--perceptual-weight W` | LPIPS perceptual loss between the decoded images (`--perceptual-net alex\|vgg\|squeeze`) | 0 (off) |

- The latent loss alone is the setting of the paper. The image and perceptual losses decode `--decode-samples` latents per batch through the frozen VAE and need much more GPU memory.
- `--low-level-alpha A` of `eval/FLORA_inference_reconst.py` starts the generation from `A × low-level latent + (1 − A) × latent of the high-level-only image` instead of the low-level latent alone (default 1); it costs one extra generation per image.
- MEG and fMRI are supported with `--modality meg|fmri`; several subjects can be trained jointly (`--subjects sub-01 sub-02 ...`).
- `--vae` takes a Hugging Face SDXL model id or a local folder with the VAE; the VAE latents of the images are cached next to the CLIP features.
- The SDXL generators (`model/custom_pipeline*.py`) run with `diffusers==0.25.0` (see `requirements.txt`) and with current diffusers releases (tested with 0.39), where the built-in IP-Adapter-embedding and image-to-image interfaces are used.
- Status: low-level encoders have been trained for all 17 subjects and evaluated together with the retrained reconstruction model, see [Reconstruction results](#reconstruction-results). The validation loss of the latent encoder is lowest after a few epochs and rises afterwards, so `best_val.pth` is an early checkpoint; its latent mainly carries the coarse layout and colour of the image.

## Reproduction Results

Full-set retrieval accuracy in %, mean over subjects (EEG and MEG: 200-way; fMRI: 100-way), Top-1 / Top-5.

### Released checkpoints on the paper split

Evaluated with `eval/reproduce_retrieval.py`:

| Model | EEG | MEG | fMRI |
| --- | --- | --- | --- |
| BrainFLORA-uni, paper (Table 1) | 25.35 / 57.30 | 8.00 / 24.38 | 26.33 / 57.33 |
| BrainFLORA-uni, released checkpoints | 25.25 / 57.35 | 8.62 / 24.38 | 24.67 / 53.33 |
| BrainFLORA-multi, paper (Table 1) | 25.05 / 56.35 | 6.88 / 23.38 | 28.33 / 63.33 |
| BrainFLORA-multi, retrained on the released encoders (epoch 60) | 25.85 / 57.20 | 8.75 / 22.88 | 25.00 / 55.33 |
| BrainFLORA-multi, released checkpoint | 21.30 / 48.80 | 8.25 / 28.00 | 20.67 / 52.67 |

- The single-modality checkpoints match the paper closely.
- Retraining the universal projection on the released encoders (`train/train_unified_encoder.py --task retrieval --depth 2 --epochs 60`) reproduces the BrainFLORA-multi row; between epochs 10 and 60 the Top-1 accuracy stays within 25.8-28.5 (EEG), 7.8-9.3 (MEG) and 24.7-27.3 (fMRI).
- The released unified checkpoint does not reproduce that row; see [Known Issues](#known-issues).

### Retraining the fMRI encoder

THINGS-fMRI, 100-way retrieval over the 100 test images, 3 subjects (300 test samples; the 12 repetitions of a test image are averaged before the encoder). Mean ± standard deviation over training runs with different seeds.

| Training set | Training concepts | `best_val.pth` (selected on validation) | `150.pth` (last epoch) | Runs |
| --- | --- | --- | --- | --- |
| Paper split, released checkpoint | 720 | – | 24.67 / 53.33 | 1 |
| Paper split, `--no-validation` (protocol of the paper) | 720 | – | 19.9 ± 3.1 / 53.3 ± 3.2 | 7 |
| Paper split | 675 | **24.4 ± 2.1 / 57.4 ± 5.1** | 21.2 ± 3.6 / 52.6 ± 4.6 | 3 |
| `fmri_unseen`: test concepts removed | 575 | **20.3 ± 2.8 / 49.0 ± 1.5** | 15.4 ± 1.0 / 48.4 ± 3.4 | 3 |

- **The released checkpoint is reproduced when the model is selected on the validation set** (24.4 vs. 24.67 Top-1), although 45 validation concepts are held out of training. The last epoch is 3-5 points worse in both splits: the validation accuracy peaks between epochs 10 and 30 and decreases afterwards.
- **Testing on unseen concepts costs about 4 points Top-1 and 8 points Top-5** (paper split vs. `fmri_unseen`, a relative drop of 17% and 15%). The paper split measures retrieval of unseen *images* of trained concepts; `fmri_unseen` measures retrieval of unseen *concepts*.
- **Report the mean over seeds.** With 300 test samples, one run has a sampling error of 2-3 points, and two runs with the same seed do not give exactly the same model. All runs reach the same single-trial accuracy (6.3-7.3% Top-1 without averaging the repetitions); the differences appear only after averaging.

```bash
# paper split, model selected on the validation concepts
python Retrieval/train_retrieval.py --modality fmri --seed 1 --name paper_s1

# test concepts removed from training
BRAINFLORA_CONFIG=configs/fmri_unseen.yaml python Retrieval/train_retrieval.py --modality fmri --seed 1 --name unseen_s1

# evaluate the selected checkpoint on all subjects
python eval/reproduce_retrieval.py --models single --modalities fmri \
  --fmri-checkpoint checkpoints/retrieval_checkpoints/fmri/paper_s1/best_val.pth --no-paper-comparison
```

## Known Issues

<details open>
<summary><b>Released files</b></summary>

- **Unified checkpoint.** `Unified_EEG+MEG+fMRI_EEG_01-27_02-32_60.pth` on Hugging Face is not the model of the BrainFLORA-multi row of Table 1. Its EEG and MEG encoders are the released ones, but its fMRI encoder is the epoch-50 checkpoint of the same training run as `fmri_01-18_01-35_150.pth` (8,600 instead of 25,800 training steps; 18.67 instead of 24.67 Top-1 on its own), and it scores 21.30 / 8.25 / 20.67 Top-1. The reconstruction and caption checkpoints contain the same epoch-50 fMRI encoder. Retrain the universal projection as described above to reproduce the paper.
- **Reconstruction checkpoint.** `reconstruction_checkpoints/150.pth` on Hugging Face was trained with the contrastive (retrieval) loss, not with the reconstruction objective: its temperature parameter (0.0416; retrieval checkpoint: 0.0420) and the weights of its three encoders match the retrieval checkpoint, and its outputs have an MSE to the image embeddings of 0.6-0.7 (EEG), 1.1 (MEG) and 1.4 (fMRI), above the 0.48 of an all-zero prediction. With it, the prior samples carry little information about the image. Retrain the reconstruction model with `train/train_reconstruction.py`, see [Reconstruction Training](#reconstruction-training).
- **fMRI training features.** The fMRI trials of a concept are stored in file-name order of its 12 images, but the released `fMRI_ViT-H-14_features_train.pt` lists the 12 images of each concept in another (directory) order, so about 91% of the training trials would be paired with the CLIP feature of another image of the same concept. The released fMRI checkpoint is **not** affected: 93% of its training trials retrieve the image at the file-name position, i.e. it was trained with the correct pairing. The data loader now sorts the images, caches the features as `fMRI_ViT-H-14_features_train_sorted.pt` and no longer reads the released file. The test features are not affected.
- **MEG training folders.** In the THINGS-EEG2-aligned MEG re-split, the trials follow the THINGS concept order while the image folders are numbered alphabetically. The two orders differ for 17 training concepts (`camera1`, `camera2`, `camera_lens`, `chicken1`, `chicken2`, `chicken_wire`, `crystal1`, `crystal2`, `crystal_ball`, `hot-air_balloon`, `hot-water_bottle`, `hot_chocolate`, `hot_tub`, `ice-cream_cone`, `ice_cream`, `pepper2`, `pepper_mill`), whose trials (1% of the training set) are paired with the images of a neighbouring concept. The test set is not affected. The released MEG checkpoint was trained with this pairing. `utils/build_clean_split.py meg --check-against ...` prints the list, and `configs/paper_fixed.yaml` uses the corrected order.

</details>

<details>
<summary><b>Code history</b></summary>

- **Training recipe.** Between June and November 2026, `Retrieval/train_retrieval.py` trained all modalities with one recipe (batch size 100, image loss only, raw CLIP targets, gradient-norm clipping at 1.0) instead of the per-modality recipes listed under [Training](#training). Results obtained with that version should not be compared with the paper.
- **Feature extraction.** Before November 2026 the data loaders could only run with the released feature files (hard-coded proxies and GPU ids, image batches not moved to the GPU). They now compute missing features themselves; see `utils/precompute_features.py`.

</details>
