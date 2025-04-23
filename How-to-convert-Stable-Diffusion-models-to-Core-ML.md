# Overview

Mochi Diffusion works with MLMODELC files, which are native to Apple's Core ML. To obtain an MLMODELC file, you need to first convert the original Stable Diffusion model (CKPT or SafeTensors) to Diffusers, and then convert the Diffusers to MLMODELC.

- [Requirements](#requirements)
- [SD model → Diffusers](#sd-model--diffusers)
- [Diffusers → MLMODELC](#diffusers--mlmodelc)
- [Troubleshooting](#troubleshooting)
- [Resources](#resources)

# Requirements

1. Install Homebrew and remember to follow the instructions under "Next steps"
   
   ```bash
   /bin/bash -c "$(curl -fsSL https://raw.githubusercontent.com/Homebrew/install/HEAD/install.sh)"
   ```
   
1. Download and install [Xcode](https://developer.apple.com/download/all/?q=Xcode)

1. Select Xcode as the active Command Line Tools provider.

    There are two ways to achieve this.

    1. In Terminal, run the following command:

        ```bash
        sudo xcode-select -s /Applications/Xcode.app
        ```

    1. Or open Xcode, go to the Xcode menu / Settings... / Locations and select your Xcode version in the "Command Line Tools" picker.

1. Download and Install [uv](https://docs.astral.sh/uv/)

    ```bash
    brew install uv
    ```
   
1. Clone Mochi Diffusion repo

     ```bash
     git clone https://github.com/MochiDiffusion/MochiDiffusion.git
     ```

1. Set up conversion environment

     ```bash
     cd ./MochiDiffusion/conversion
     uv venv
    ./download-script.sh
     ```

[↑ Back to top](#top)

# SD model → Diffusers

This process takes ~1min to complete.

1. Move or copy the SD model to the `conversion/` folder

1. Set the name of the model in a var before you run these next commands

e.g. `MODEL_NAME=Inkpunk-Diffusion` if the model file is Inkpunk-Diffusion.safetensors
   
1. Now you have two options:
   
   1. If your model is in CKPT format, run
   
      ```bash
       uv run python convert_original_stable_diffusion_to_diffusers.py \
        --checkpoint_path ${MODEL_NAME}.ckpt \
        --device cpu \
        --extract_ema \
        --dump_path ${MODEL_NAME}_diffusers
      ```
   
   1. If your model is in SafeTensors format, run
      
      ```bash
       uv run python convert_original_stable_diffusion_to_diffusers.py \
        --checkpoint_path ${MODEL_NAME}.safetensors \
        --from_safetensors \
        --device cpu \
        --extract_ema \
        --dump_path ${MODEL_NAME}_diffusers
      ```

### Important Notes

- When exclusively converting SDXL 1.0 models, be sure to include the following flag: `--pipeline_class_name StableDiffusionXLPipeline`
- Starting with diffusers 0.29.0, there is a default `max_shard_size` of 10GB. If your model is large (SDXL, Pony, etc), the unet files will exceed this limit and it will split them. The next conversion step isn't able to handle this and it will error out. To get around this you can either...
  - ... add the `--half` flag to the commands above if you can accept the loss in precision.
  - ... or edit line 188 of the conversion script to increase the `max_shard_size`.
    - ORIGINAL: `pipe.save_pretrained(args.dump_path, safe_serialization=args.to_safetensors)`
    - UPDATED: `pipe.save_pretrained(args.dump_path, safe_serialization=args.to_safetensors, max_shard_size="15GB")`
      - (15GB is just an example, use whatever size is appropriate for your task and hardware capabilities)

[↑ Back to top](#top)

# Diffusers → MLMODELC

This process takes ~25 minutes to complete.

Each conversion script actually runs twice to make 2 different types of one particular component.  This enables the converted models to work with and without the ControlNet feature.
   
1. Now you have two options:
   
   1. `SPLIT_EINSUM`, which is compatible with all compute units
      
      ```bash
      uv run python -m python_coreml_stable_diffusion.torch2coreml \
        --convert-vae-decoder \
        --convert-vae-encoder \
        --convert-unet \
        --unet-support-controlnet \
        --convert-text-encoder \
        --model-version ${MODEL_NAME}_diffusers \
        --bundle-resources-for-swift-cli \
        --attention-implementation SPLIT_EINSUM \
        -o ${MODEL_NAME}_split-einsum & \
      uv run python -m python_coreml_stable_diffusion.torch2coreml \
        --convert-unet \
        --model-version ${MODEL_NAME}_diffusers \
        --bundle-resources-for-swift-cli \
        --attention-implementation SPLIT_EINSUM \
        -o ${MODEL_NAME}_split-einsum
      ```
   
   1. `ORIGINAL`, which is only compatible with `CPU & GPU`
      
      ```bash
      uv run python -m python_coreml_stable_diffusion.torch2coreml \
        --compute-unit CPU_AND_GPU \
        --convert-vae-decoder \
        --convert-vae-encoder \
        --convert-unet \
        --unet-support-controlnet \
        --convert-text-encoder \
        --model-version ${MODEL_NAME}_diffusers \
        --bundle-resources-for-swift-cli \
        --attention-implementation ORIGINAL -o ${MODEL_NAME}_original &&
      uv run python -m python_coreml_stable_diffusion.torch2coreml \
        --compute-unit CPU_AND_GPU \
        --convert-unet \
        --model-version ${MODEL_NAME}_diffusers \
        --bundle-resources-for-swift-cli \
        --attention-implementation ORIGINAL -o ${MODEL_NAME}_original
      ```
      
      1. Only when using the `ORIGINAL` implementation, it's possible to modify the output image size by adding the `--latent-w <SIZE>` and `--latent-h <SIZE>` flags. For example:
        ```bash
        uv run python -m python_coreml_stable_diffusion.torch2coreml \
          --latent-w 64 --latent-h 96 \
          --compute-unit CPU_AND_GPU \
          --convert-vae-decoder \
          --convert-vae-encoder \
          --convert-unet \
          --unet-support-controlnet \
          --convert-text-encoder \
          --model-version ${MODEL_NAME}_diffusers \
          --bundle-resources-for-swift-cli \
          --attention-implementation ORIGINAL -o ${MODEL_NAME}_original_512x768 &&
        uv run python -m python_coreml_stable_diffusion.torch2coreml \
          --latent-w 64 --latent-h 96 \
          --compute-unit CPU_AND_GPU \
          --convert-unet \
          --model-version ${MODEL_NAME}_diffusers \
          --bundle-resources-for-swift-cli \
          --attention-implementation ORIGINAL -o ${MODEL_NAME}_original_512x768
        ```
         
        The chosen image size must be divisible by `64`. Also, you have to specify it divided by `8` (e.g. `768/8=96`).\
        In the example above, the model will always output images at a resolution of 512x768
   
1. The needed files will be created under the `${MODEL_NAME}/Resources` folder. Everything else can be discarded

### Important Notes

- When exclusively converting SDXL 1.0 models, be sure to include the following flag: `--xl-version`
- As of today, `ORIGINAL` implementations with output sizes greater than 512x768 or 768x512, work slowly on lower-performance machines or do not work at all. 768x768 models had been tested with a time of ~1min/step with M1 (and some kernel panics), ~1s/step with M1 Max 32 GPU, and 1024x1024 models just can't be run ([MPSNDArray error: product of dimension sizes > 2**31](https://github.com/pytorch/pytorch/issues/84039)).
  - The issue with 1024x1024 models is reported as resolved with the release of an API update with MacOS 15.0: ([MPSNDArray error: product of dimension sizes > 2**31](https://github.com/pytorch/pytorch/issues/84039#issuecomment-2555262441))

[↑ Back to top](#top)

# Troubleshooting

#### Terminal errors

- `xcrun: error: unable to find utility "coremlcompiler", not a developer tool or in PATH`: open Xcode and go to "Settings..." → "Locations" then click on the "Command Line Tools" drop-down menu and reselect the Command Line Tools version
  
- `zsh: killed python`: your Mac has run out of memory. Close some memory-hungry applications you may have open and do the process again. Still not working? Reboot. Still not working? Use `nice -n 10` before the command. Still not working? Well, `SPLIT_EINSUM` conversions tend to be the more demanding, so while converting, close all the other apps and leave your Mac melting alone

#### Terminal warnings

- If you get any of these
  
  ```
  TracerWarning: Converting a tensor to a Python boolean might cause the trace to be incorrect. We can't record the data flow of Python values, so this value will be treated as a constant in the future. This means that the trace might not generalize to other inputs!
  ```
  
  ```bash
  WARNING:__main__:Casted the `beta`(value=0.0) argument of `baddbmm` op from int32 to float32 dtype for conversion!
  ```
  
  ```bash
  WARNING:coremltools:Tuple detected at graph output. This will be flattened in the converted model.
  ```
  
  ```bash
  WARNING:coremltools:Saving value type of int64 into a builtin type of int32, might lose precision!
  ```
  
  You're fine

[↑ Back to top](#top)

# Resources

### Scripts
- [SD to Core ML](https://github.com/Zabriskije/SD-to-CoreML) by Zabriskije
- [CoreML model conversion script(s)](https://github.com/MDMAchine/coreml-model-conversion-script) by MDMAchine

### VAEs
- [Core ML VAEs](https://github.com/Zabriskije/CoreML-VAEs) (also on [Hugging Face](https://huggingface.co/Zabriskije/CoreML-VAEs)) by Zabriskije

[↑ Back to top](#top)