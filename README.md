<h1 align="center" style="font-size: 1.8rem;">
  BrainFLORA: Uncovering Brain Concept Representation<br>
  via Multimodal Neural Embeddings
</h1>

<p align="center">
  <a href="https://doi.org/10.1145/3746027.3754996"><img alt="ACM MM 2025" src="https://img.shields.io/badge/ACM_MM-2025-0085ca?style=for-the-badge"></a>&nbsp;<a href="https://arxiv.org/abs/2507.09747"><img alt="arXiv 2507.09747" src="https://img.shields.io/badge/arXiv-2507.09747-b31b1b?style=for-the-badge"></a>&nbsp;<a href="https://huggingface.co/datasets/LidongYang/BrainFLORA"><img alt="Data and checkpoints on Hugging Face" src="https://img.shields.io/badge/%F0%9F%A4%97_Data_%26_Checkpoints-BrainFLORA-ffcc4d?style=for-the-badge"></a>&nbsp;<a href="./LICENSE"><img alt="License MITNC-1.0" src="https://img.shields.io/badge/License-MITNC--1.0-2ea44f?style=for-the-badge"></a>
</p>

<p align="center">
  <a href="https://dongyangli.site/">Dongyang Li</a><sup>*</sup>,
  <a href="https://github.com/wojiao-yc">Haoyang Qin</a><sup>*</sup>,
  <a href="https://www.wormforce.net/members/mingyang-wu">Mingyang Wu</a>,
  <a href="https://hedges0-0.github.io/">Chen Wei</a><sup>†</sup>,
  <a href="https://scholar.google.com/citations?user=UpP9hJ8AAAAJ&hl=en">Quanying Liu</a><sup>†</sup>
    <br>
  Southern University of Science and Technology
  <br>
  <sub><sup>*</sup>Co-first authors &nbsp;·&nbsp; <sup>†</sup>Corresponding authors</sub>
</p>

<p align="center">
  <b>BrainFLORA maps EEG, MEG and fMRI into one embedding space<br>for image retrieval, image reconstruction and image captioning.</b>
</p>

<p align="center">
  <img src="imgs/fig-overview_00.png" width="100%" alt="BrainFLORA overview">
</p>

<p align="center">
  <img src="imgs/fig-framework_00.png" width="100%" alt="BrainFLORA framework">
</p>

> **Actively maintained.** We keep improving this repository and the [Hugging Face release](https://huggingface.co/datasets/LidongYang/BrainFLORA). Issues and pull requests are welcome.

## News

- **2026-12-19**: Released a larger fMRI voxel set covering the whole visual cortex (14k–18k voxels per subject), with a voxel index for every input column ([fMRI voxels](docs/FMRI_VOXELS.md)).
- **2026-11-30**: The [arXiv paper](https://arxiv.org/abs/2507.09747) was updated (v3): concept localization and voxel-ablation analysis, reconstruction results with the current code, and the zero-shot fMRI split in the appendix.
- **2026-11-30**: Reconstruction has its own training script and an optional low-level branch; retrained reconstruction checkpoints are on Hugging Face ([results](#2-visual-reconstruction)).
- **2026-11-29**: Added a validation split for model selection and a [zero-shot split](#validation-and-zero-shot-split).
- **2026-06-19**: The codebase was reorganized and Hugging Face checkpoint weights were updated.
- **2025-12-21**: Preprocessed datasets and pretrained checkpoints were released on [Hugging Face](https://huggingface.co/datasets/LidongYang/BrainFLORA).
- **2025-07-15**: The [arXiv paper](https://arxiv.org/abs/2507.09747) was released.
- **2025-07-12**: The codebase was released.
- **2025-07-05**: BrainFLORA was accepted to ACM MM 2025.

## Installation

```bash
git clone https://github.com/ncclab-sustech/BrainFLORA.git
cd BrainFLORA

conda env create -f environment.yml   # or: bash setup.sh
conda activate BrainFLORA
pip install -e .
```

Captioning additionally needs [OpenAI CLIP](https://github.com/openai/CLIP) (`import clip`), `pycocoevalcap` and [Shikra](https://github.com/shikras/shikra) ([weights](https://huggingface.co/shikras/shikra-7b-delta-v1)), placed at `external_models/shikra-7b` and `external_models/mm_projector.bin`.

## Data and Checkpoints

Preprocessed data, CLIP features and pretrained checkpoints are on [Hugging Face](https://huggingface.co/datasets/LidongYang/BrainFLORA). Put them under `data/`, `data_preparing/` and `checkpoints/` ([layout](docs/REPRODUCTION.md#data-layout)), or set your own paths in `configs/config.yaml`. The fMRI voxels of each input column, and a larger visual-cortex voxel set, are described in [docs/FMRI_VOXELS.md](docs/FMRI_VOXELS.md).

Raw datasets, if you want to preprocess them yourself with `data_preparing/`:

| Dataset | Link | Dataset | Link |
| --- | --- | --- | --- |
| THINGS-EEG1 | [OpenNeuro ds003825](https://openneuro.org/datasets/ds003825/versions/1.1.0) | THINGS-EEG2 | [OSF 3jk45](https://osf.io/3jk45/) |
| THINGS-MEG | [OpenNeuro ds004212](https://openneuro.org/datasets/ds004212/versions/2.0.0) | THINGS-fMRI | [OpenNeuro ds004192](https://openneuro.org/datasets/ds004192/versions/1.0.7) |
| THINGS-Images | [OSF rdxy2](https://osf.io/rdxy2) | | |

## Quick Run Experiments

Evaluate the released checkpoints on visual retrieval, reconstruction and captioning.

### 1. Visual Retrieval

```bash
python eval/reproduce_retrieval.py \
  --device cuda:0 \
  --models single unified \
  --modalities eeg meg fmri \
  --batch-size 128 \
  --output-dir outputs/reproduction
```

### 2. Visual Reconstruction

Generate the reconstructions (3,100 images: EEG 10 subjects × 200, MEG 4 × 200, fMRI 3 × 100) with cached SDXL / IP-Adapter assets:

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

Optional low-level branch: train a VAE-latent encoder with `python train/train_low_level.py --modality eeg` and add `--low-level-checkpoints eeg=<run>/best_val.pth` to start SDXL from the predicted latent ([details](docs/REPRODUCTION.md#low-level-reconstruction)).

Evaluate the reconstruction metrics:

```bash
python eval/evaluate_reconstruction_metrics.py \
  --recon-root outputs/reconstruction_png_full \
  --modalities eeg meg fmri \
  --gt-root /path/to/dataset_root \
  --output-dir outputs/reconstruction_metrics
```

**Results with the current code** (appendix of the paper). The reconstruction model is retrained with `train/train_reconstruction.py`; the second row of each dataset adds the low-level branch. The retrained checkpoints are the default of `eval/FLORA_inference_reconst.py` ([details](docs/REPRODUCTION.md#reconstruction-training)).

<p align="center">
  <img src="imgs/tab-reconstruction_updated.png" width="100%" alt="Reconstruction metrics of the retrained BrainFLORA reconstruction model, with and without the low-level branch">
</p>

### 3. Visual Captioning

Generate the caption embeddings, with and without the diffusion prior:

```bash
python eval/FLORA_inference_caption_embeddings.py \
  --device cuda:0 \
  --stage all \
  --modalities eeg meg fmri \
  --features-root features/FLORA \
  --metrics-json outputs/caption_embedding/caption_woPrior_metrics.json \
  --summary-json outputs/caption_embedding/caption_prior_summary.json
```

Generate the captions with Shikra:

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

Evaluate the caption metrics:

```bash
python Caption/evaluate_caption_metrics.py \
  --modalities eeg fmri \
  --conditions Prior woPrior \
  --candidate-pattern 'shikra_{tag}_sub_{subject}_caption.json' \
  --output-dir outputs/caption_metrics
```

### 4. Concept Localization in fMRI

Where the fMRI encoder finds category concepts in the visual cortex (Fig. 10 of the paper): integrated-gradient maps on the cortical flat map, the code to redraw the figure, and a table of the voxel behind every column of the fMRI input. See [visualization/concept_localization](visualization/concept_localization/README.md).

## Quick Training

Train a single-modality retrieval encoder:

```bash
python Retrieval/train_retrieval.py \
  --modality fmri \
  --gpu cuda:0 \
  --output-dir outputs/contrast   # --modality eeg | meg | fmri
```

Train the unified encoder for retrieval on top of the three encoders (here: the released ones, paper setting):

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

Train the reconstruction model on top of the same three encoders. Reconstruction has its own objective (regression to the image embedding plus a diffusion prior) and its own script; a retrieval checkpoint cannot drive the image generator:

```bash
python train/train_reconstruction.py \
  --modalities eeg meg fmri \
  --gpu cuda:0 \
  --output_dir outputs/reconstruction
```

The script prints the `eval/FLORA_inference_reconst.py` command for the trained encoder/prior pair. For captioning use `train/train_unified_encoder.py --task caption --use-caption`; prefix that command with `accelerate launch` and add `--distributed` for multi-GPU training.

### Validation and Zero-Shot Split

Training holds out validation concepts and saves the best model as `best_val.pth` (`--no-validation` restores the fixed-epoch protocol of the paper). The zero-shot split additionally removes the fMRI test concepts from training:

```bash
BRAINFLORA_CONFIG=configs/fmri_unseen.yaml python Retrieval/train_retrieval.py --modality fmri
```

fMRI retrieval with the two splits (appendix of the paper):

<p align="center">
  <img src="imgs/tab-fmri_split.png" width="100%" alt="fMRI retrieval of BrainFLORA-uni and BrainFLORA-multi with the original split and with the zero-shot split">
</p>

Checkpoints of the zero-shot split will be released on Hugging Face; more in [docs/REPRODUCTION.md](docs/REPRODUCTION.md).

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

## Acknowledgements

- Data preprocessing and parts of the network follow [Decoding Natural Images from EEG for Object Recognition](https://arxiv.org/pdf/2308.13234.pdf) (Song et al.).
- Parts of the training code are based on [MindEye](https://medarc-ai.github.io/mindeye/) and [MindEye2](https://github.com/MedARC-AI/MindEyeV2); we also thank the authors of [SDRecon](https://github.com/yu-takagi/StableDiffusionReconstruction).
- Datasets: [THINGS-EEG2](https://www.sciencedirect.com/science/article/pii/S1053811922008758?via%3Dihub) (Gifford et al.) and [THINGS-MEG / THINGS-fMRI](https://elifesciences.org/articles/82580.pdf) (Hebart et al.).
- Caption evaluation uses [BrainHub](https://github.com/weihaox/BrainHub) from [UMBRAE](https://dl.acm.org/doi/abs/10.1007/978-3-031-72667-5_14) (Xia et al.).

## Contact

Questions and suggestions: open an issue or contact [Dongyang Li](https://github.com/dongyangli-del).

## License

The code in this repository is released under the MIT + NO CLAUDE License (MITNC-1.0). See [LICENSE](./LICENSE) for details.
Files adapted from other projects, such as `Caption/BrainHub/` (MIT, Weihao Xia), keep their upstream licences and headers.
Data and checkpoints on Hugging Face keep the licence stated on their card.
