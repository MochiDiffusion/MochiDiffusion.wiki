## Overview
Depending on your model input file, we will have 2 possibilities for conversions:
* `ckpt` → `diffusers` → `mlmodelc` 
* `safetensors` → `ckpt` → `diffusers` → `mlmodelc`

When using the converted Core ML model with `DPM-Solver++` scheduler, lower steps (10-20) work significantly better.

If you think some type of weird caching is going on from previous conversions, rebooting your Mac will usually help.

All the code listed here is intended to be run via the Terminal app.

## Definitions
- ckpt: PyTorch Model Checkpoint
- diffusers: diffusion pipeline by Hugging Face
- mlmodelc: Apple's Core ML models which run on its Neural Engine
- safetensors: safe file, virus-free variant of PyTorch model checkpoints
- vae: variational autoencoder

## Requirements
- [Xcode](https://developer.apple.com/download/all/?q=Xcode)
- [Homebrew](https://brew.sh/): run `/bin/bash -c "$(curl -fsSL https://raw.githubusercontent.com/Homebrew/install/HEAD/install.sh)"/bin/bash -c "$(curl -fsSL https://raw.githubusercontent.com/Homebrew/install/HEAD/install.sh)"` and remember to follow the instructions under "Next steps"
- [Wget](https://www.gnu.org/software/wget/): after installing Homebrew, run `brew install wget`

## Steps

### Prepare Conda environment
1. Install [Miniconda](https://docs.conda.io/en/latest/miniconda.html)
1. `git clone https://github.com/apple/ml-stable-diffusion.git`
1. `conda create -n coreml_stable_diffusion python=3.8 -y`
1. `conda activate coreml_stable_diffusion`
1. `cd ml-stable-diffusion`
1. `pip install -e .`
1. `pip install omegaconf`

If you get the error `This package is incompatible with this version of macOS` while installing Miniconda: after the Software Licence Agreement, click on `Change Install Location...` and select `Install for me only`.

### Optional: initially convert a `safetensors` file, prior to `ckpt` conversion
As an input, you may have a `safetensors` file instead of a `ckpt` one. Here's how to convert it:
1. `git clone https://github.com/diStyApps/Safe-and-Stable-Ckpt2Safetensors-Conversion-Tool-GUI.git`
1. `cd Safe-and-Stable-Ckpt2Safetensors-Conversion-Tool-GUI`
1. `conda env create -f conda.yaml`
1. `conda activate st_gui`
1. `python run_app_gui.py`

An interface will launch, and you will be able to convert your `safetensors` file to `ckpt`. The other way is possible too, FYI. It's super quick, only takes a few seconds.

If you get the error `python3.7: command not found`, run `python --version` and change the python version to your current one in `Safe-and-Stable-Ckpt2Safetensors-Conversion-Tool-GUI/conda.yaml`.

### Optional: add a custom `vae`
- If your `vae` is in `bin` format, just convert the `ckpt` to `diffusers` as shown in [Convert ckpt → diffusers](https://github.com/godly-devotion/MochiDiffusion/wiki/How-to-convert-ckpt-or-safetensors-files-to-Core-ML/_edit#convert-ckpt--diffusers-takes-1-minute), and then replace the `vae` in the `diffusers_model/vae` folder before converting to `mlmodelc`.
- If your `vae` is in `pt` or `ckpt` format, do the following:
   1. Download [this script](https://gist.github.com/saftle/c5e222c6231e7b19f01bb93ac9fcc191/raw/961d49481f472159c0696d929b10647b2c0cc158/replace_vae.py)
   1. Put your `ckpt` file in the same folder as the script
   1. On line 8, in the `replace_vae.py` file, just change the name of the default `ckpt` file with the file you just added
   1. On line 11, add a `vae` mention to differentiate your future embedded file, like `my-model-vae.ckpt` for example
   1. Save the file and close it
   1. Download the [default stable diffusion vae](https://huggingface.co/stabilityai/sd-vae-ft-mse-original/resolve/main/vae-ft-mse-840000-ema-pruned.ckpt), or your preferred one, and place it in the same folder of the script
   1. Go to Terminal, navigate to the folder via `cd /YOUR_PATH` (you can also type `cd ` and then drag the folder into Terminal), and launch the script with `python replace_vae.py`
   1. A new file will be generated, including your original `ckpt` file and the embedded `vae`. Take this new file to the next step

### Convert `ckpt` → `diffusers` (takes 1 minute)
1. Download [this](https://github.com/huggingface/diffusers/raw/main/scripts/convert_original_stable_diffusion_to_diffusers.py) Python script
1. Put the script in the same location as the `ckpt` you want to convert
1. Activate the conda coreml_stable_diffusion environment via `conda activate coreml_stable_diffusion`
1. Navigate to the folder where the script is located via `cd /YOUR_PATH` (you can also type `cd ` and then drag the folder into Terminal)
1. `python ./convert_original_stable_diffusion_to_diffusers.py --checkpoint_path ./CHECKPOINT_FILE.ckpt --device cpu --extract_ema --dump_path ./diffusers_model`
   1. Change `CHECKPOINT_FILE.ckpt` of the above command with your `ckpt` name, or rename your `ckpt` file to `CHECKPOINT_FILE`

### Convert `diffusers` → `mlmodelc` (takes 15-20 minutes)
If you're doing this right after the previous step, ignore points 1 and 2.
1. Activate the conda coreml_stable_diffusion environment via `conda activate coreml_stable_diffusion`
1. Navigate to the folder where the script is located via `cd /YOUR_PATH` (you can also type `cd ` and then drag the folder into Terminal)
1. Now you can convert either to `split-einsum` (can be used with `CPU & Neural Engine`, `CPU & GPU`, and `ALL`) or `original` (can be used with `CPU & GPU`, and `ALL`):
      1. For `split-einsum` run `python -m python_coreml_stable_diffusion.torch2coreml --convert-unet --convert-text-encoder --convert-vae-decoder --convert-vae-encoder --model-version "./diffusers_model" --bundle-resources-for-swift-cli --attention-implementation SPLIT_EINSUM -o "./MODEL-NAME_split-einsum_compiled"`
      1. For `original` run `python -m python_coreml_stable_diffusion.torch2coreml --compute-unit CPU_AND_GPU --convert-unet --convert-text-encoder --convert-vae-encoder --convert-vae-decoder --model-version "./diffusers_model" --bundle-resources-for-swift-cli --attention-implementation ORIGINAL -o "./MODEL-NAME_split-einsum_compiled"`
         1. Only when converting to `original`, you can modify the output size from 512x512 to 512x76 or 768x512, by simply adding `--latent-h 96 --latent-w 64` for 512x768, and `--latent-h 64 --latent-w 96` for 768x512. You can also input a custom size, just divide it by `8` (e.g. `768/8=96`). Note that the chosen image size must be divisible by `64`
1. The needed files will be created in the `Resources` folder, everything else can be discarded

As of today, original versions with output sizes greater than 512x768 or 768x512, work really slowly on lower-performance machines or not at all. 768x768 versions had been tested with a time of ~1min/step with M1 (and some kernel panics), ~1s/step with M1 Max 32GPU, and 1024x1024 versions just can't be run ([MPSNDArray Error: product of dimension sizes > 2**31](https://pullanswer.com/questions/mps-mpsndarray-error-product-of-dimension-sizes-2-31)).

If you get the error `xcrun: error: unable to find utility "coremlcompiler", not a developer tool or in PATH`, and you are sure both Xcode and Xcode Command Line Tools are installed, open Xcode and go to `Settings...` → `Locations`, then click on the `Command Line Tools` drop-down menu and reselect the Command Line Tools version.