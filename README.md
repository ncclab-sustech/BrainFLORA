<h1 align="center" style="font-size: 1.8rem;">
  BrainFLORA: Uncovering Brain Concept Representation<br>
  via Multimodal Neural Embeddings
</h1>

<p align="center">
  <a href="https://arxiv.org/abs/2507.09747"><img src="https://img.shields.io/badge/Paper-arXiv%3A2507.09747-B31B1B.svg" alt="Paper"></a>
  <a href="https://huggingface.co/datasets/LidongYang/BrainFLORA"><img src="https://img.shields.io/badge/Data%20%26%20Checkpoints-Hugging%20Face-blue" alt="Hugging Face"></a>
  <a href="./LICENSE"><img src="https://img.shields.io/badge/License-MIT-green.svg" alt="License"></a>
</p>

<p align="center">
  <a href="https://dongyangli.site/">Dongyang Li</a>,
  <a href="https://github.com/wojiao-yc">Haoyang Qin</a>,
  <a href="https://www.wormforce.net/members/mingyang-wu">Mingyang Wu</a>,
  <a href="https://hedges0-0.github.io/">Chen Wei</a>,
  <a href="https://scholar.google.com/citations?user=UpP9hJ8AAAAJ&hl=en">Quanying Liu</a>
    <br>
  Southern University of Science and Technology
</p>


<p align="center">
  <img src="imgs/fig-overview_00.png" width="100%" alt="BrainFLORA overview">
</p>

<p align="center">
  <img src="imgs/fig-framework_00.png" width="100%" alt="BrainFLORA framework">
</p>

BrainFLORA is a reproducible multimodal neural embedding framework for EEG, MEG, and fMRI visual retrieval, image reconstruction, and image captioning. The repository provides unified command-line entry points for training, inference, and evaluation with the released checkpoints.

<p align="center">
  <a href="#installation">Installation</a> ·
  <a href="#data-and-checkpoints">Data</a> ·
  <a href="#data-splits">Splits</a> ·
  <a href="#quick-run-experiments">Run</a> ·
  <a href="#training">Train</a> ·
  <a href="#reproduction-results">Results</a> ·
  <a href="#known-issues">Known issues</a> ·
  <a href="#citation">Citation</a>
</p>

## News

- **2026-11-29**: Reproduction update. Added the data-split configurations (paper split, unseen-concept splits), [model selection on a validation set](#model-selection), the original per-modality training recipes, a re-evaluation of the released checkpoints and the [known issues](#known-issues) of the released files.
- **2026-06-19**: The codebase was reorganized and Hugging Face checkpoint weights were updated.
- **2025-12-21**: Preprocessed datasets and pretrained checkpoints were released on [Hugging Face](https://huggingface.co/datasets/LidongYang/BrainFLORA).
- **2025-07-15**: The [arXiv paper](https://arxiv.org/abs/2507.09747) was released.
- **2025-07-12**: The codebase was released.
- **2025-07-05**: BrainFLORA was accepted by ACM MM 2025.

## Installation

```bash
git clone https://github.com/ncclab-sustech/BrainFLORA.git
cd BrainFLORA

conda env create -f environment.yml
conda activate BrainFLORA
pip install -e .
```

If you prefer the setup script from the original repository:

```bash
bash setup.sh
conda activate BrainFLORA
pip install -e .
```

Caption evaluation may require optional metric packages such as `clip` and `pycocoevalcap`. Caption generation uses Shikra; download the model assets from the original Shikra project and place them locally:

```text
external_models/shikra-7b
external_models/mm_projector.bin
```

Shikra resources:

- Paper: [Shikra: Unleashing Multimodal LLM's Referential Dialogue Magic](https://arxiv.org/abs/2306.15195)
- Code and model instructions: [shikras/shikra](https://github.com/shikras/shikra)
- Hugging Face model page: [shikras/shikra-7b-delta-v1](https://huggingface.co/shikras/shikra-7b-delta-v1)

## Data and Checkpoints

Raw datasets used by the original project:

| Dataset | Link | Dataset | Link |
| --- | --- | --- | --- |
| THINGS-EEG1 | [OpenNeuro ds003825](https://openneuro.org/datasets/ds003825/versions/1.1.0) | THINGS-EEG2 | [OSF 3jk45](https://osf.io/3jk45/) |
| THINGS-MEG | [OpenNeuro ds004212](https://openneuro.org/datasets/ds004212/versions/2.0.0) | THINGS-fMRI | [OpenNeuro ds004192](https://openneuro.org/datasets/ds004192/versions/1.0.7) |
| THINGS-Images | [OSF rdxy2](https://osf.io/rdxy2) | | |

Use `data_preparing/` if you need to preprocess raw data yourself.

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

## Quick Run Experiments

Run pretrained checkpoint inference and evaluation for visual retrieval, reconstruction, and captioning.

### 1. Visual Retrieval

Evaluate retrieval checkpoints:

```bash
python eval/reproduce_retrieval.py \
  --device cuda:0 \
  --models single unified \
  --modalities eeg meg fmri \
  --batch-size 128 \
  --output-dir outputs/reproduction
```

Outputs:

```text
outputs/reproduction/retrieval_reproduction_metrics.csv
outputs/reproduction/retrieval_reproduction_metrics.json
outputs/reproduction/retrieval_reproduction_vs_paper.json
```

### 2. Visual Reconstruction

Generate reconstructed images with cached SDXL/IP-Adapter assets:

```bash
python eval/FLORA_inference_reconst.py \
  --device cuda:0 \
  --modalities eeg meg fmri \
  --prior-steps 10 \
  --image-steps 4 \
  --local-files-only \
  --skip-existing \
  --output-dir outputs/reconstruction_png_full \
  --summary-json outputs/reconstruction_png_full/reconstruction_png_full_summary.json
```

The full run contains 3100 generated images:

```text
EEG: 10 subjects x 200 images
MEG: 4 subjects x 200 images
fMRI: 3 subjects x 100 images
```

Evaluate reconstruction metrics:

```bash
python eval/evaluate_reconstruction_metrics.py \
  --recon-root outputs/reconstruction_png_full \
  --modalities eeg meg fmri \
  --gt-root /path/to/dataset_root \
  --output-dir outputs/reconstruction_metrics
```

### 3. Visual Captioning

Generate woPrior caption token embeddings and apply the caption diffusion prior:

```bash
python eval/FLORA_inference_caption_embeddings.py \
  --device cuda:0 \
  --stage all \
  --modalities eeg meg fmri \
  --features-root features/FLORA \
  --metrics-json outputs/caption_embedding/caption_woPrior_metrics.json \
  --summary-json outputs/caption_embedding/caption_prior_summary.json
```

Generate caption JSON/TXT files with Shikra:

```bash
python eval/shikra_caption.py \
  --device cuda:0 \
  --modalities eeg meg fmri \
  --conditions Prior woPrior \
  --embeddings-root features/FLORA \
  --output-root Caption \
  --shikra-path external_models/shikra-7b \
  --mm-projector-path external_models/mm_projector.bin \
  --local-files-only
```

Dry-run Shikra caption generation without loading the model:

```bash
python eval/shikra_caption.py \
  --modalities fmri \
  --conditions Prior \
  --subjects sub-01 \
  --embeddings-root features/FLORA \
  --dry-run
```

Evaluate caption metrics:

```bash
python Caption/evaluate_caption_metrics.py \
  --modalities eeg fmri \
  --conditions Prior woPrior \
  --candidate-pattern 'shikra_{tag}_sub_{subject}_caption.json' \
  --output-dir outputs/caption_metrics
```

The default references are:

```text
Caption/EEG_caption/caption_EEG_GT.json
Caption/fMRI_caption/caption_fMRI_GT.json
```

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

Train the unified encoder for reconstruction:

```bash
python train/train_unified_encoder.py \
  --task reconstruction \
  --modalities eeg meg fmri \
  --gpu cuda:0 \
  --output_dir outputs/contrast
```

Train the caption-aligned unified encoder:

```bash
python train/train_unified_encoder.py \
  --task caption \
  --use-caption \
  --modalities eeg meg fmri \
  --gpu cuda:0 \
  --output_dir outputs/contrast
```

Distributed reconstruction training:

```bash
accelerate launch train/train_unified_encoder.py \
  --task reconstruction \
  --distributed \
  --modalities eeg meg fmri \
  --output_dir outputs/contrast
```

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
| `clean`: test concepts of all three datasets removed | 416 | **15.6 ± 5.6 / 44.6 ± 3.7** | 11.8 ± 2.2 / 40.2 ± 7.5 | 3 |

- **The released checkpoint is reproduced when the model is selected on the validation set** (24.4 vs. 24.67 Top-1), although 45 validation concepts are held out of training. The last epoch is 3-5 points worse in every split: the validation accuracy peaks between epochs 10 and 30 and decreases afterwards.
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
- **fMRI training features.** The fMRI trials of a concept are stored in file-name order of its 12 images, but the released `fMRI_ViT-H-14_features_train.pt` lists the 12 images of each concept in another (directory) order, so about 91% of the training trials would be paired with the CLIP feature of another image of the same concept. The released fMRI checkpoint is **not** affected: 93% of its training trials retrieve the image at the file-name position, i.e. it was trained with the correct pairing. The data loader now sorts the images, caches the features as `fMRI_ViT-H-14_features_train_sorted.pt` and no longer reads the released file. The test features are not affected.
- **MEG training folders.** In the THINGS-EEG2-aligned MEG re-split, the trials follow the THINGS concept order while the image folders are numbered alphabetically. The two orders differ for 17 training concepts (`camera1`, `camera2`, `camera_lens`, `chicken1`, `chicken2`, `chicken_wire`, `crystal1`, `crystal2`, `crystal_ball`, `hot-air_balloon`, `hot-water_bottle`, `hot_chocolate`, `hot_tub`, `ice-cream_cone`, `ice_cream`, `pepper2`, `pepper_mill`), whose trials (1% of the training set) are paired with the images of a neighbouring concept. The test set is not affected. The released MEG checkpoint was trained with this pairing. `utils/build_clean_split.py meg --check-against ...` prints the list, and `configs/paper_fixed.yaml` uses the corrected order.

</details>

<details>
<summary><b>Code history</b></summary>

- **Training recipe.** Between June and November 2026, `Retrieval/train_retrieval.py` trained all modalities with one recipe (batch size 100, image loss only, raw CLIP targets, gradient-norm clipping at 1.0) instead of the per-modality recipes listed under [Training](#training). Results obtained with that version should not be compared with the paper.
- **Feature extraction.** Before November 2026 the data loaders could only run with the released feature files (hard-coded proxies and GPU ids, image batches not moved to the GPU). They now compute missing features themselves; see `utils/precompute_features.py`.

</details>

## Citation

```bibtex
@inproceedings{li2025brainflora,
  author = {Li, Dongyang and Qin, Haoyang and Wu, Mingyang and Wei, Chen and Liu, Quanying},
  title = {BrainFLORA: Uncovering Brain Concept Representation via Multimodal Neural Embeddings},
  year = {2025},
  isbn = {9798400720352},
  publisher = {Association for Computing Machinery},
  address = {New York, NY, USA},
  url = {https://doi.org/10.1145/3746027.3754996},
  doi = {10.1145/3746027.3754996},
  booktitle = {Proceedings of the 33rd ACM International Conference on Multimedia},
  pages = {5577--5586}
}

@article{li2024visual,
  title = {Visual Decoding and Reconstruction via EEG Embeddings with Guided Diffusion},
  author = {Li, Dongyang and Wei, Chen and Li, Shiying and Zou, Jiachen and Liu, Quanying},
  journal = {Advances in Neural Information Processing Systems},
  volume = {37},
  pages = {102822--102864},
  year = {2024}
}

@inproceedings{wei2024cocog,
  title = {CoCoG: controllable visual stimuli generation based on human concept representations},
  author = {Wei, Chen and Zou, Jiachen and Heinke, Dietmar and Liu, Quanying},
  booktitle = {Proceedings of the Thirty-Third International Joint Conference on Artificial Intelligence},
  pages = {3178--3186},
  year = {2024}
}
```

<!-- ## Acknowledge -->
<h2 style="border-bottom: 1px solid lightgray; margin-bottom: 5px;">😺Acknowledge</h2>

1.Thanks to Y Song et al. for their contribution in data set preprocessing and neural network structure, we refer to their work:"[Decoding Natural Images from EEG for Object Recognition](https://arxiv.org/pdf/2308.13234.pdf)". Yonghao Song, Bingchuan Liu, Xiang Li, Nanlin Shi, Yijun Wang, and Xiaorong Gao.

2.We also thank the authors of [SDRecon](https://github.com/yu-takagi/StableDiffusionReconstruction) for providing the codes and the results. Some parts of the training script are based on [MindEye](https://medarc-ai.github.io/mindeye/) and [MindEye2](https://github.com/MedARC-AI/MindEyeV2). Thanks for the awesome research works.

3.Here we provide the THING-EEG2 dataset cited in the paper: "[A large and rich EEG dataset for modeling human visual object recognition](https://www.sciencedirect.com/science/article/pii/S1053811922008758?via%3Dihub)". Alessandro T. Gifford, Kshitij Dwivedi, Gemma Roig, Radoslaw M. Cichy.


4.Another used THINGS-MEG and THINGS-fMRI data set provides a reference:"[THINGS-data, a multimodal collection of large-scale datasets for investigating object representations in human brain and behavior](https://elifesciences.org/articles/82580.pdf)". Hebart, Martin N., Oliver Contier, Lina Teichmann, Adam H. Rockter, Charles Y. Zheng, Alexis Kidder, Anna Corriveau, Maryam Vaziri-Pashkam, and Chris I. Baker.

5.We use the "[BrainHub](https://github.com/weihaox/BrainHub)" for visual caption evaluation from "[UMBRAE: Unified Multimodal Brain Decoding (ECCV 2024)](https://dl.acm.org/doi/abs/10.1007/978-3-031-72667-5_14)" Xia, Weihao and de Charette, Raoul and Oztireli, Cengiz and Xue, Jing-Hao.


Contact [Dongyang Li](https://github.com/dongyangli-del) if you have any questions or suggestions.

## License

This repository is released under the MIT license. See [LICENSE](./LICENSE) for details.
