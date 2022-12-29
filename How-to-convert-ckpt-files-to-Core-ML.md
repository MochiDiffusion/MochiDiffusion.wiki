## NOTE: This process is still being refined!!

Currently the process works and the generated images resemble the model but so far the generated images have poor quality for some reason. Having a better scheduler like Euler might help?

## Overview
We will go from `ckpt` -> `diffusers` -> `mlmodelc`

## Definitions
- ckpt: PyTorch Model Checkpoint
- diffusers: Diffusion pipeline by Hugging Face
- mlmodelc: Apple's Core ML models which run on its Neural Engine

## Steps

### Prepare Conda environment
1. Install [miniconda](https://docs.conda.io/en/latest/miniconda.html)
1. `git clone https://github.com/apple/ml-stable-diffusion.git`
1. `conda create -n coreml_stable_diffusion python=3.8 -y`
1. `conda activate coreml_stable_diffusion`
1. `cd ml-stable-diffusion`
1. `pip install -e .`
1. `pip install omegaconf`

### Convert `ckpt` -> `diffusers`
1. Download [this](https://github.com/huggingface/diffusers/raw/main/scripts/convert_original_stable_diffusion_to_diffusers.py) Python script
1. `python ./convert_original_stable_diffusion_to_diffusers.py --checkpoint_path ./CHECKPOINT_FILE.ckpt --device cpu --extract_ema --dump_path ./diffusers_model`

### Convert `diffusers` -> `mlmodelc`
1. `python -m python_coreml_stable_diffusion.torch2coreml --convert-unet --convert-text-encoder --convert-vae-decoder --model-version "./diffusers_model" --bundle-resources-for-swift-cli --chunk-unet --attention-implementation SPLIT_EINSUM -o "./MODEL-NAME_split-einsum_compiled"`