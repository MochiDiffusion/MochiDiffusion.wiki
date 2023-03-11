# Overview
Depending on the VAE format, we will have several embedding possibilities:

- [VAE in MLMODELC format](#vae-in-mlmodelc-format)
- [VAE in BIN format](#vae-in-bin-format)
- [VAE in PT or CKPT format](#vae-in-pt-or-ckpt-format)
  - [Starting from a SafeTensors model](starting-from-a-safetensors-model)
  - [Starting from a CKPT model](#starting-from-a-ckpt-model)

# VAE in MLMODELC format

Simply replace the `VAEDecoder.mlmodelc` and `VAEEncoder.mlmodelc` files in your model folder. You can do that with VAEs found in [other models](https://huggingface.co/coreml), or the ones [found here](https://huggingface.co/zabriskije/coreml-vaes).

[↑ Back to top](#top)

# VAE in BIN format

Convert your model to Diffusers as shown in [SD model → Diffusers](https://github.com/godly-devotion/MochiDiffusion/wiki/How-to-convert-Stable-Diffusion-models-to-Core-ML/#sd-model--diffusers), and replace the existing VAE in the `<YOUR-DIFFUSERS-NAME>/vae` folder before [converting to MLMODELC](https://github.com/godly-devotion/MochiDiffusion/wiki/How-to-convert-Stable-Diffusion-models-to-Core-ML/#diffusers--mlmodelc).
It's also possible to find models already converted as Diffusers, especially on [Hugging Face](https://huggingface.co).

[↑ Back to top](#top)

# VAE in PT or CKPT format

## Starting from a SafeTensors model

Conversion to CKPT is required.\
You can do that either by using online tools such as [this one](https://huggingface.co/spaces/coreml/converter) or [this one](https://huggingface.co/spaces/camenduru/converter), or do as follows:

```bash
git clone https://github.com/diStyApps/Safe-and-Stable-Ckpt2Safetensors-Conversion-Tool-GUI.git
```
```bash
cd Safe-and-Stable-Ckpt2Safetensors-Conversion-Tool-GUI
```
Change the Python version to 3.8 in the `Safe-and-Stable-Ckpt2Safetensors-Conversion-Tool-GUI/conda.yaml` file
```bash
conda env create -f conda.yaml
```
```bash
conda activate st_gui
```
```bash
python run_app_gui.py
```
An interface will launch, and you will be able to convert your SafeTensors file to CKPT.

## Starting from a CKPT model

1. Download [this script](https://gist.github.com/saftle/c5e222c6231e7b19f01bb93ac9fcc191/raw/961d49481f472159c0696d929b10647b2c0cc158/replace_vae.py)
1. Put your CKPT and your VAE in the same folder as the script
1. On line 8 of the `replace_vae.py` file, change the CKPT and VAE names with yours
1. On line 11, change the name of the future embedded file. For example: `<MODEL-NAME-VAE>.ckpt`
1. Save the file and close it
1. Activate the Conda environment
   
   ```bash
   conda activate coreml_stable_diffusion
   ```
   
1. Navigate to the folder where the script is located via `cd /<YOUR-PATH>` (you can also type `cd ` and then drag the folder into Terminal), and launch the script
   
   ```bash
   python replace_vae.py
   ```
   
1. A new CKPT file with the VAE embedded will be generated
1. [Convert your new CKPT to MLMODELC](https://github.com/godly-devotion/MochiDiffusion/wiki/How-to-convert-Stable-Diffusion-models-to-Core-ML)

[↑ Back to top](#top)