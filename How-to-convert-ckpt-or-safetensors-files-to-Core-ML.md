## Overview
Depending of your model input file, we will have 2 possibilities for conversions:
* `ckpt` → `diffusers` → `mlmodelc` 
* `safetensors` → `ckpt` → `diffusers` → `mlmodelc`

When using the converted Core ML model with `DPM-Solver++` scheduler, lower steps (10-20) work significantly better.

If you think some type of weird caching is going on from previous conversions, rebooting your Mac will usually help.

All the code listed here is intended to be run via the Terminal app.

## Definitions
- ckpt: PyTorch Model Checkpoint
- diffusers: diffusion pipeline by Hugging Face
- mlmodelc: Apple's Core ML models which run on its Neural Engine
- safetensors: safe file, virus free variant of PyTorch model checkpoints
- vae: variational autoencoder

## Requirements
- [Xcode](https://developer.apple.com/download/all/?q=Xcode)
- [Homebrew](https://brew.sh/): run `/bin/bash -c "$(curl -fsSL https://raw.githubusercontent.com/Homebrew/install/HEAD/install.sh)"/bin/bash -c "$(curl -fsSL https://raw.githubusercontent.com/Homebrew/install/HEAD/install.sh)"` and remember to follow the instructions under "Next steps"
- [Wget](https://www.gnu.org/software/wget/): after installing Homebrew, run `brew install wget`

## Steps

### Prepare Conda environment
1. Install [Miniconda](https://docs.conda.io/en/latest/miniconda.html)
   1. If you get the error `This package is incompatible with this version of macOS`: after the Software Licence Agreement, click on `Change Install Location...` and select `Install for me only`
2. `git clone https://github.com/apple/ml-stable-diffusion.git`
3. `conda create -n coreml_stable_diffusion python=3.8 -y`
4. `conda activate coreml_stable_diffusion`
5. `cd ml-stable-diffusion`
6. `pip install -e .`
7. `pip install omegaconf`

### Optional: initially convert a `safetensors` file, prior to `ckpt` conversion
As an input, you may have a `safetensors` file instead of a `ckpt` one. Here's how to convert it:
1. `git clone https://github.com/diStyApps/Safe-and-Stable-Ckpt2Safetensors-Conversion-Tool-GUI.git`
2. `cd Safe-and-Stable-Ckpt2Safetensors-Conversion-Tool-GUI`
   1. Type `python --version` and change the python version to your current one in `Safe-and-Stable-Ckpt2Safetensors-Conversion-Tool-GUI/conda.yaml`
3. `conda env create -f conda.yaml`
4. `conda activate st_gui`
5. `python run_app_gui.py`

An interface will launch, and you will be able to convert your `safetensors` file to `ckpt`. The other way is possible too, FYI. It's super quick, only take a few seconds.

### Optional: add a custom VAE
- If your `vae` is in `bin` format, just convert the `ckpt` to `diffusers` as shown in [Convert ckpt → diffusers](https://github.com/godly-devotion/MochiDiffusion/wiki/How-to-convert-ckpt-or-safetensors-files-to-Core-ML/_edit#convert-ckpt--diffusers-takes-1-minute), and then replace the `vae` in the `diffusers_model/vae` folder before converting to `mlmodelc`.
- If your `vae` is in `pt` or `ckpt` format, do the following:
   1. Download [this script](https://gist.github.com/saftle/c5e222c6231e7b19f01bb93ac9fcc191/raw/961d49481f472159c0696d929b10647b2c0cc158/replace_vae.py)
   2. Put your `ckpt` file in the same folder of the script
   3. On line 8, in the `replace_vae.py` file, just change the name of the default `ckpt` file with the file you just added
   4. On line 11, add a `vae` mention to differentiate your future embedded file, like `my-model-vae.ckpt` for example
   5. Save the file and close it
   6. Download the [default stable diffusion vae](https://huggingface.co/stabilityai/sd-vae-ft-mse-original/resolve/main/vae-ft-mse-840000-ema-pruned.ckpt), or your preferred one, and place it in the same folder of the script
   7. Go to Terminal, navigate to the folder via `cd /YOUR_PATH` (you can also type `cd ` and then drag the folder into Terminal) and launch the script with `python replace_vae.py`
   8. A new file will be generated, including your original `ckpt` file and the embedded `vae`. Take this new file to the next step

### Convert `ckpt` → `diffusers` (takes 1 minute)
1. Download [this](https://github.com/huggingface/diffusers/raw/main/scripts/convert_original_stable_diffusion_to_diffusers.py) Python script
2. Put the script in the same location of the `ckpt` you want to convert
3. Activate the conda coreml_stable_diffusion environment via `conda activate coreml_stable_diffusion`
4. Navigate to the folder where the script is located via `cd /YOUR_PATH` (you can also type `cd ` and then drag the folder into Terminal)
5. `python ./convert_original_stable_diffusion_to_diffusers.py --checkpoint_path ./CHECKPOINT_FILE.ckpt --device cpu --extract_ema --dump_path ./diffusers_model`
   1. Change `CHECKPOINT_FILE.ckpt` of the above command with your `ckpt` name, or rename you `ckpt` file to `CHECKPOINT_FILE`

### Convert `diffusers` → `mlmodelc` (takes 15-20 minutes)
If you're doing this right after the previous step, ignore points 1 and 2.
1. Activate the conda coreml_stable_diffusion environment via `conda activate coreml_stable_diffusion`
2. Navigate to the folder where the script is located via `cd /YOUR_PATH` (you can also type `cd ` and then drag the folder into Terminal)
3. `python -m python_coreml_stable_diffusion.torch2coreml --convert-unet --convert-text-encoder --convert-vae-decoder --model-version "./diffusers_model" --bundle-resources-for-swift-cli --attention-implementation SPLIT_EINSUM -o "./MODEL-NAME_split-einsum_compiled"`
   1. If you get the error `xcrun: error: unable to find utility "coremlcompiler", not a developer tool or in PATH`, and you are sure both Xcode and Xcode Command Line Tools are installed, open Xcode and go to `Settings...` → `Locations`, then click on the `Command Line Tools` drop down menu and reselect it
   2. By default models will generate images as 512x512 if the `ml-stable-diffusion/python_coreml_stable_diffusion/torch2coreml.py` script is run as is. To export as 512x768 do the following:
      1. Open the `torch2coreml.py` file and replace all instances of the lines where `sample_size` is located at and put `96` for height and `64` for width (or divide the size you want by `8`, for example: `768/8=96`. Just remember that the image size must be divisible by 64)
      2. Find and replace the line `default="ALL"` with `default="CPU_AND_GPU"` (found close to the end of the file)
      3. You must also use `--attention-implementation ORIGINAL` in the command instead of `--attention-implementation SPLIT_EINSUM`. You also wont need to add the `--chunk-unet` flag
4. The files you want are under the `Resources` folder, everything else you can discard