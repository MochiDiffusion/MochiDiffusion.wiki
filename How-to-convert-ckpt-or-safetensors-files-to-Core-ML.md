## Overview
Depending of your model input file, we will have 2 possibilities for conversions:
* `ckpt` -> `diffusers` -> `mlmodelc` 
* `safetensor` -> `ckpt` -> `diffusers` -> `mlmodelc`

When using the converted Core ML model with `DPM-Solver++` scheduler, lower steps (10-20) work significantly better.

If you think some type of weird caching is going on from previous conversions, rebooting your Mac will usually help (I've experienced this).

## Definitions
- ckpt: PyTorch Model Checkpoint
- safetensor : safe file, virus free variant of PyTorch model checkpoints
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

### Optional : initially convert a `safetensor` file, prior to `ckpt` conversion :
As an input, you may have a `safetensor` file instead of a `ckpt` one. Here is the way to convert it to `ckpt`.
1. `git clone https://github.com/diStyApps/Safe-and-Stable-Ckpt2Safetensors-Conversion-Tool-GUI.git`
2. `cd Safe-and-Stable-Ckpt2Safetensors-Conversion-Tool-GUI`
3. `conda env create -f conda.yaml`
4. `conda activate st_gui`
5. `python run_app_gui.py`

An interface will launch, and you will be able to convert your `safetensor` file to `ckpt`. The other way is possible too, FYI. It's super quick, only take a few seconds.

### Optional but strongly recommended : Add the default VAE to your fresh `ckpt` file
1. Download [this script](https://gist.github.com/saftle/c5e222c6231e7b19f01bb93ac9fcc191/raw/961d49481f472159c0696d929b10647b2c0cc158/replace_vae.py)
2. Put your `ckpt` file in this script folder
3. On line 8, in the `replace_vae.py` file, just change the name of the default .ckpt file with the file you just added
4. On line 11, Add a `vae` mention to differentiate your future embedded file, like `my-model-vae.ckpt` for example
5. Save your file and close it.
6. If you don't have it already on your Mac, download the [default stable diffusion vae](https://huggingface.co/stabilityai/sd-vae-ft-mse-original/resolve/main/vae-ft-mse-840000-ema-pruned.ckpt) and place it in this folder.
7. Go to Terminal and launch the script : `python replace_vae.py`
8. It's super quick, only take a few seconds.A new file will be generated, including your original `ckpt` file and the embedded `vae`. Take this new file for the newt step.

### Convert `ckpt` -> `diffusers` (takes 1 minute)
1. Download [this](https://github.com/huggingface/diffusers/raw/main/scripts/convert_original_stable_diffusion_to_diffusers.py) Python script
2. `python ./convert_original_stable_diffusion_to_diffusers.py --checkpoint_path ./CHECKPOINT_FILE.ckpt --device cpu --extract_ema --dump_path ./diffusers_model`

### Convert `diffusers` -> `mlmodelc` (takes 15-20 minutes)
1. `python -m python_coreml_stable_diffusion.torch2coreml --convert-unet --convert-text-encoder --convert-vae-decoder --model-version "./diffusers_model" --bundle-resources-for-swift-cli --attention-implementation SPLIT_EINSUM -o "./MODEL-NAME_split-einsum_compiled"`
   1. By default models will generate images as 512x512 if the script is run as is. To export as 512x768 do the following:
   1. Find and replace all instances of the lines where `sample_size` is located at and put `96` for height and `64` for width (or divide the size you want by `8`, example `768/8=96`. Just remember that the image size must be divisible by 64)
   1. Find and replace the line `default="ALL"` with `default="CPU_AND_GPU"` (found close to the end of the file)
   1. You must also use `--attention-implementation ORIGINAL`. You also wont need to add the `--chunk-unet` flag
2. The files you want are under the `Resources` folder, everything else you can discard