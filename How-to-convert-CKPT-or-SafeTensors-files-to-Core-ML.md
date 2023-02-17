# Overview

Depending on your model input file, we will have two possibilities for conversions:
- CKPT → Diffusers → MLMODELC
- SafeTensors → CKPT → Diffusers → MLMODELC

When using the converted Core ML model with the DPM-Solver++ scheduler, lower steps (10-20) work significantly better.

If you think some type of weird caching is going on from previous conversions, rebooting your Mac will usually help.

All the code listed here is intended to be run via the Terminal app.

# Definitions

- CKPT: PyTorch Lightning Checkpoint
- Diffusers: diffusion pipeline by Hugging Face
- MLMODELC: Apple's Core ML models which run on its Neural Engine
- SafeTensors: safe file, a virus-free variant of PyTorch Lightning Checkpoint
- VAE: variational autoencoder

# Requirements

- Homebrew: run `/bin/bash -c "$(curl -fsSL https://raw.githubusercontent.com/Homebrew/install/HEAD/install.sh)"/bin/bash -c "$(curl -fsSL https://raw.githubusercontent.com/Homebrew/install/HEAD/install.sh)"`, and remember to follow the instructions under "Next steps"
- Wget: after installing Homebrew, run `brew install wget`
- [Xcode](https://developer.apple.com/download/all/?q=Xcode)

# Steps

## Prepare Conda environment

1. Install [Miniconda](https://docs.conda.io/en/latest/miniconda.html)
1. `git clone https://github.com/apple/ml-stable-diffusion.git`
1. `conda create -n coreml_stable_diffusion python=3.8 -y`
1. `conda activate coreml_stable_diffusion`
1. `cd ml-stable-diffusion`
1. `pip install -e .`
1. `pip install omegaconf`

If you get the error "This package is incompatible with this version of macOS" while installing Miniconda: after the Software Licence Agreement, click on "Change Install Location..." and select "Install for me only".

## Optional: initially convert a SafeTensors file prior to CKPT conversion

As an input, you may have a SafeTensors file instead of a CKPT one. Here's how to convert it:
1. `git clone https://github.com/diStyApps/Safe-and-Stable-Ckpt2Safetensors-Conversion-Tool-GUI.git`
1. `cd Safe-and-Stable-Ckpt2Safetensors-Conversion-Tool-GUI`
1. `conda env create -f conda.yaml`
1. `conda activate st_gui`
1. `python run_app_gui.py`

An interface will launch, and you will be able to convert your SafeTensors file to CKPT. The other way is possible too. It's super quick and only takes a few seconds.

If you get the error `ResolvePackageNotFound: - Python=3.7`, run `python --version` and change the python version to your current one in the `Safe-and-Stable-Ckpt2Safetensors-Conversion-Tool-GUI/conda.yaml` file.

## Optional: add a custom VAE

If your VAE is in BIN format, convert the CKPT file to Diffusers as shown in [Convert CKPT → Diffusers](https://github.com/godly-devotion/MochiDiffusion/wiki/How-to-convert-ckpt-or-safetensors-files-to-Core-ML/_edit#convert-ckpt--diffusers-takes-1-minute), be sure that the name of your VAE is `diffusion_pytorch_model.bin` (if not, rename it), and then replace the existing VAE in the `diffusers/vae` folder before converting to MLMODELC.

If your VAE is in PT or CKPT format, do the following:
1. Download [this script](https://gist.github.com/saftle/c5e222c6231e7b19f01bb93ac9fcc191/raw/961d49481f472159c0696d929b10647b2c0cc158/replace_vae.py)
1. Put your CKPT file in the same folder as the script
1. Download the [default Stable Diffusion VAE](https://huggingface.co/stabilityai/sd-vae-ft-mse-original/resolve/main/vae-ft-mse-840000-ema-pruned.ckpt) or your preferred one, and place it in the same folder as the script and the CKPT file
1. On line 8, in the `replace_vae.py` file, change the name of the default CKPT file with the file you just added
1. On line 11, add a `VAE` mention differentiating your future embedded file, for example: `MODEL-NAME-VAE.ckpt`
1. Save the file and close it
1. Activate the conda environment via `conda activate coreml_stable_diffusion`
1. Navigate to the folder where the script is located via `cd /YOUR-PATH` (you can also type `cd ` and then drag the folder into Terminal), and launch the script with `python replace_vae.py`
1. A new CKPT file with the VAE embedded will be generated

## Convert CKPT → Diffusers

This process takes ~1min to complete.

1. Download [this](https://github.com/huggingface/diffusers/raw/main/scripts/convert_original_stable_diffusion_to_diffusers.py) Python script
1. Put the script in the same folder as the CKPT you want to convert
1. Activate the conda environment via `conda activate coreml_stable_diffusion`
1. Navigate to the folder where the script is located via `cd /YOUR-PATH` (you can also type `cd ` and then drag the folder into the Terminal app)
1. `python ./convert_original_stable_diffusion_to_diffusers.py --checkpoint_path "./model.ckpt" --device cpu --extract_ema --dump_path "./diffusers"`
      1. Change `model.ckpt` of the above command with your model name, or rename your file to "model.ckpt"

If you get the error `ModuleNotFoundError: No module named 'pytorch_lightning'`: while the conda `coreml_stable_diffusion` environment is active, run `pip install pytorch_lightning`.

## Convert Diffusers → MLMODELC

This process takes ~15-20min to complete.

If you're doing this right after the previous step, ignore points 1 and 2.

1. Activate the conda environment via `conda activate coreml_stable_diffusion`
1. Navigate to the folder where the `diffusers` folder is located via `cd /YOUR-PATH` (you can also type `cd ` and then drag the folder into the Terminal app)
1. Now you can convert either to `SPLIT_EINSUM` (compatible with all compute units) or `ORIGINAL` (only compatible with CPU & GPU):
      1. For `SPLIT_EINSUM` run `python -m python_coreml_stable_diffusion.torch2coreml --convert-vae-decoder --convert-vae-encoder --convert-unet --convert-text-encoder --model-version "./diffusers" --bundle-resources-for-swift-cli --attention-implementation SPLIT_EINSUM -o "./model_split-einsum"`
      1. For `ORIGINAL` run `python -m python_coreml_stable_diffusion.torch2coreml --compute-unit CPU_AND_GPU --convert-vae-decoder --convert-vae-encoder --convert-unet --convert-text-encoder --model-version "./diffusers" --bundle-resources-for-swift-cli --attention-implementation ORIGINAL -o "./model_original"`
         1. Only when converting to `ORIGINAL`, it's possible to modify the output size from 512x512 to 512x768 or 768x512, by simply adding `--latent-w 64 --latent-h 96` for 512x768, and `--latent-w 96 --latent-h 64` for 768x512. You can also input a custom size, just divide it by `8` (e.g. `768/8=96`). Note that the chosen image size must return a whole number when divided by `64`
      1. You can have the output folder named as your model name by changing `model` in the previous commands (e.g. `"./MODEL-NAME_original"`)
1. The needed files will be created in the `Resources` folder. Everything else can be discarded

As of today, `ORIGINAL` versions with output sizes greater than 512x768 or 768x512, work slowly on lower-performance machines or do not work at all. 768x768 models had been tested with a time of ~1min/step with M1 (and some kernel panics), ~1s/step with M1 Max 32GPU, and 1024x1024 models just can't be run ([MPSNDArray Error: product of dimension sizes > 2**31](https://pullanswer.com/questions/mps-mpsndarray-error-product-of-dimension-sizes-2-31)).

If you get the error `xcrun: error: unable to find utility "coremlcompiler", not a developer tool or in PATH`, and you are sure both Xcode and Xcode Command Line Tools are installed, open Xcode and go to "Settings..." → "Locations", then click on the "Command Line Tools" drop-down menu and reselect the Command Line Tools version.

# Resources

If you don't feel like typing every command line when doing a conversion, you can download [this ZIP file](https://github.com/godly-devotion/MochiDiffusion/files/10742936/CKPT-to-CoreML-scripts.zip) containing all the following Shell Script files:
- convert_to_all: convert CKPT → Diffusers; Diffusers → `ORIGINAL`, `ORIGINAL` 512x768, `ORIGINAL` 768x512, and `SPLIT_EINSUM`
- convert_to_diffusers: convert CKPT → Diffusers only
- convert_to_original: convert Diffusers → `ORIGINAL` only
- convert_to_original_512x768: convert Diffusers → `ORIGINAL` 512x768 only
- convert_to_original_768x512: convert Diffusers → `ORIGINAL` 768x512 only
- convert_to_split-einsum: convert Diffusers → `SPLIT_EINSUM` only

Before running the scripts, open them with a code editor (TextEdit works too) since there is some folder path that needs to be specified. They are full of comments to guide you throughout the whole process.\
To open them with the Terminal App, right-click on one of the files → "Get Info" → "Open with" → select the Terminal app, and click on "Change All". You can also open the Terminal app and drag the script into its window, then press Enter.