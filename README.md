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

## News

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

## Data Splits

Two configurations are provided. Select one with the `BRAINFLORA_CONFIG` environment variable; every training and evaluation script reads its data paths, feature cache and split from it.

| | `configs/config.yaml` (paper) | `configs/clean.yaml` (concept-disjoint) |
| --- | --- | --- |
| THINGS-EEG2 | 1,654 training concepts, 200 test concepts (80 repetitions) | same test set; 1,333 training and 149 validation concepts |
| THINGS-MEG | training trials re-split to the THINGS-EEG2 concepts: 1,654 training concepts, 200 test concepts with 12 different exemplars each (averaged; the first exemplar is the retrieval target) | original THINGS-MEG test set: 200 images, 12 repetitions each (averaged); 1,333 training and 149 validation concepts |
| THINGS-fMRI | 720 training concepts; 100 test images (12 repetitions) whose concepts are also training concepts | same test set; 416 training and 45 validation concepts |
| Rule | splits as used for every number in the paper | a concept that is a test concept of **any** dataset is removed from **all three** training sets (372 concepts, `splits/clean_exclude_concepts.txt`); 149 further concepts are a validation set (`splits/clean_val_concepts.txt`) |
| CLIP targets | released feature files (OpenCLIP training transform) | recomputed with the deterministic OpenCLIP transform |
| Model selection | fixed number of epochs | checkpoint with the best retrieval accuracy on the validation concepts (`best_val.pth`); the test sets are never used |

```bash
# paper split (default)
python Retrieval/train_retrieval.py --modality eeg

# concept-disjoint split
BRAINFLORA_CONFIG=configs/clean.yaml python Retrieval/train_retrieval.py --modality eeg
```

For MEG on its own, `configs/meg_original.yaml` gives the usual THINGS-MEG protocol: the original 200 test images, and the 1,654 concepts that are not MEG test concepts for training.

Why a second split: with the paper split, the unified model is trained on concepts that are test concepts of another modality (87 of the 200 EEG/MEG test concepts are fMRI training concepts, and all 100 fMRI test concepts are fMRI training concepts, 86 of them also EEG/MEG training concepts). The paper split therefore measures retrieval of unseen *images*; only the clean split measures retrieval of unseen *concepts* for all three modalities.

To build the clean split from the raw data (the paper files are not modified):

```bash
# THINGS-MEG with its original split, from the official pre-processed epochs of ds004212
python utils/build_clean_split.py meg \
  --epochs-dir /path/to/ds004212/derivatives/preprocessed \
  --things-meg-images /path/to/THINGS_MEG/images_set \
  --check-against data/THINGS_MEG/preprocessed_newsplit

# list of held-out concepts (already in splits/)
python utils/build_clean_split.py manifest

# CLIP target features of the clean split
BRAINFLORA_CONFIG=configs/clean.yaml python utils/precompute_features.py
```

### Known issues of the paper data

These were found while rebuilding the splits. The paper configuration uses the released files unchanged; `configs/paper_fixed.yaml` is the paper split with both pairings corrected, and the clean configuration does not have these issues.

- **fMRI training targets.** The fMRI trials of a concept are stored in file-name order of its 12 images, but the released `fMRI_ViT-H-14_features_train.pt` lists the 12 images of each concept in directory order. With this file, about 91% of the fMRI training trials are paired with the CLIP feature of another image of the same concept. The test features are not affected. Retraining with the file as released gives 10.0-11.7% Top-1; putting the same features in file-name order (`configs/paper_fixed.yaml`) gives 15.3% (see [Reproduction Results](#reproduction-results)). The released fMRI checkpoint (24.7%) is well above both, so it was most likely not trained with the released ordering.
- **MEG training targets.** In the THINGS-EEG2-aligned MEG re-split, the trials follow the THINGS concept order while the image folders are numbered alphabetically. The two orders differ for 17 training concepts (`camera1`, `camera2`, `camera_lens`, `chicken1`, `chicken2`, `chicken_wire`, `crystal1`, `crystal2`, `crystal_ball`, `hot-air_balloon`, `hot-water_bottle`, `hot_chocolate`, `hot_tub`, `ice-cream_cone`, `ice_cream`, `pepper2`, `pepper_mill`), whose trials (1% of the training set) are paired with the images of a neighbouring concept. The test set is not affected. `utils/build_clean_split.py meg --check-against ...` prints the list.
- **MEG test trials.** In the paper split, the 12 MEG test trials of a concept are responses to 12 different images. They are averaged, and the first image is the retrieval target.

## Reproduction Results

Full-set retrieval accuracy in %, mean over subjects (EEG and MEG: 200-way; fMRI: 100-way). This section is updated as runs finish.

**Released checkpoints, re-evaluated** with `eval/reproduce_retrieval.py` on the paper split:

| Model | EEG Top-1 / Top-5 | MEG Top-1 / Top-5 | fMRI Top-1 / Top-5 |
| --- | --- | --- | --- |
| BrainFLORA-uni, paper (Table 1) | 25.35 / 57.30 | 8.00 / 24.38 | 26.33 / 57.33 |
| BrainFLORA-uni, released checkpoints | 25.25 / 57.35 | 8.62 / 24.38 | 24.67 / 53.33 |
| BrainFLORA-multi, paper (Table 1) | 25.05 / 56.35 | 6.88 / 23.38 | 28.33 / 63.33 |
| BrainFLORA-multi, released checkpoint (epoch 60) | 21.30 / 48.80 | 8.25 / 28.00 | 20.67 / 52.67 |

The single-modality checkpoints match the paper closely. The released unified checkpoint does not reproduce the BrainFLORA-multi row.

**Retrained from scratch** with the default settings of this repository (`Retrieval/train_retrieval.py`, 150 epochs, batch size 100, learning rate 3e-4, seed 42; last epoch unless stated):

| fMRI, single modality | Training concepts | Top-1 | Top-5 |
| --- | --- | --- | --- |
| Paper split, released feature file (`configs/config.yaml`), two runs | 720 | 10.00, 11.67 | 32.67, 36.67 |
| Paper split, corrected pairing (`configs/paper_fixed.yaml`) | 720 | 15.33 | 46.33 |
| Clean split (`configs/clean.yaml`), last epoch | 416 | 11.00 | 36.33 |
| Clean split, checkpoint selected on the validation concepts | 416 | 10.33 | 36.67 |

With 300 test trials, one trial is 0.33 points, and two runs of the same configuration differ by 1.7 points. Retraining with the default settings does not reach the released fMRI checkpoint (24.67); the settings that produced it are not recorded in this repository.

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

## Quick Training

Unified training scripts are provided for retraining and ablations. Dataset paths, the feature cache and the split come from the active configuration (`configs/config.yaml`, or the file named by `BRAINFLORA_CONFIG`; see [Data Splits](#data-splits)); CLI arguments override the paths.

Train retrieval encoders:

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

Each run writes `run_config.json` (configuration, split, number of training samples) and `metrics.json` next to its checkpoints.

Train the unified encoder for retrieval on top of the three single-modality encoders (they stay frozen; only the universal projection is trained). The released unified checkpoint uses `--depth 2`:

```bash
python train/train_unified_encoder.py \
  --task retrieval \
  --modalities eeg meg fmri \
  --encoder_paths eeg=checkpoints/eeg_01-06_01-46_150.pth meg=checkpoints/meg_01-11_14-50_150.pth fmri=checkpoints/fmri_01-18_01-35_150.pth \
  --depth 2 \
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
