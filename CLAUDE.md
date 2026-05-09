# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Overview

`stable-audio-tools` is a generative audio model framework supporting diffusion-based and language-model-based audio generation. It is config-driven: models, datasets, and training wrappers are all instantiated from JSON config files.

## Installation & Setup

```bash
pip install .          # install from source (dev mode)
# or
pip install stable-audio-tools
```

Requires Python 3.10 and PyTorch 2.5+ (for Flash Attention and Flex Attention support).

## Main Commands

**Training:**
```bash
python3 train.py --dataset-config <path/to/dataset.json> --model-config <path/to/model.json> --name <project-name>
```
Key training flags: `--batch-size`, `--num-gpus`, `--strategy` (ddp/deepspeed), `--checkpoint-every`, `--save-dir`, `--pretrained-ckpt-path`, `--use-ema`. Default hyperparameters live in `defaults.ini`.

**Inference (Gradio UI):**
```bash
python3 run_gradio.py --pretrained-name stabilityai/stable-audio-open-1.0
python3 run_gradio.py --model-config <path> --ckpt-path <path>
```

**Unwrap a training checkpoint** (required before inference or fine-tuning — strips optimizer state, EMA, discriminators):
```bash
python3 unwrap_model.py --model-config <path> --ckpt-path <path> --name <output-name>
```

**Pre-encode audio to latents** (speeds up training when using an autoencoder as pretransform):
```bash
python3 pre_encode.py --model-config <path> --ckpt-path <path> --input-dir <audio-dir> --output-dir <latents-dir>
```

## Architecture

The codebase uses a **factory + config pattern** throughout. Three factories drive the system:

| Factory function | Config key | Output |
|---|---|---|
| `models/factory.py: create_model_from_config()` | `model_type` | Model instance |
| `training/factory.py: create_training_wrapper_from_config()` | `training.type` | `LightningModule` |
| `data/dataset.py: create_dataloader_from_config()` | `dataset_type` | `DataLoader` |

### Key modules

**`stable_audio_tools/models/`** — all model definitions
- `factory.py` — central entry point; dispatches on `model_type`
- `diffusion.py` — `DiffusionModel`, `ConditionedDiffusionModel`; supports cross-attention, input-concat, global/prepend conditioning
- `autoencoders.py` — VAE and diffusion autoencoders
- `transformer.py` / `dit.py` — continuous/discrete transformers and Diffusion Transformers
- `conditioners.py` — pluggable multi-conditioner system (text, description, etc.)
- `pretransforms.py` — autoencoders used as latent-space transforms (enables two-stage training)
- `pretrained.py` — HuggingFace Hub integration (`get_pretrained_model()`)

**`stable_audio_tools/training/`** — PyTorch Lightning wrappers
- `diffusion.py` — `DiffusionUncondTrainingWrapper`, `DiffusionAutoencoderTrainingWrapper`, `DiffusionCondTrainingWrapper`
- `autoencoders.py` — `AutoencoderTrainingWrapper` (with EMA, perceptual/adversarial losses)
- `losses/` — audio reconstruction losses (auraloss), semantic losses, metrics

**`stable_audio_tools/data/`**
- `dataset.py` — supports local audio dirs, S3 WebDataset (`.tar`), and pre-encoded `.npy` latents + `.json` metadata
- Handles random/sequential cropping, custom metadata injection for conditioning

**`stable_audio_tools/inference/`**
- `generation.py` — high-level generation API
- `sampling.py` — diffusion solvers and sampling strategies (including `DistributionShift`)

**`stable_audio_tools/interface/`**
- `gradio.py` — Gradio web UI; handles model loading and generation

**`stable_audio_tools/configs/`** — reference JSON configs
- `model_configs/txt2audio/` — `stable_audio_1_0.json`, `stable_audio_2_0.json`
- `model_configs/autoencoders/` — VAE, encodec, DAC variants
- `dataset_configs/` — local and S3 WebDataset examples

## Two-Stage Training Pattern

A common workflow is:
1. Train an **autoencoder** (`model_type: "autoencoder"`)
2. Unwrap its checkpoint with `unwrap_model.py`
3. Use it as a **pretransform** in a diffusion model config (`pretransform.type: "autoencoder"`)
4. Train the diffusion model on pre-encoded latents (fast) or raw audio (slower)

See `docs/pretransforms.md` and `docs/pre_encoding.md` for details.

## Training Infrastructure

- **Multi-GPU**: PyTorch Lightning with `--strategy ddp` or `--strategy deepspeed`
- **Logging**: Weights & Biases (`wandb login` required; controlled via `--wandb-project`, `--wandb-entity`)
- **Checkpointing**: Automatic via Lightning; `ModelConfigEmbedderCallback` embeds the model config JSON into checkpoint metadata
- **EMA**: Enabled with `--use-ema`; EMA weights are saved alongside training weights

## No Automated Tests

There is no test suite, linting, or CI configuration in this repository.