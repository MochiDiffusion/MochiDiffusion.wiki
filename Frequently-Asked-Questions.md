1. [What's a Core ML model?](#whats-a-core-ml-model)
1. [Where can I find pre-compiled Core ML models?](#where-can-i-find-pre-compiled-core-ml-models)
1. [How do I convert a model to Core ML?](#how-do-i-convert-a-model-to-core-ml)
1. [I get some warnings while converting. Is this normal?](#i-get-some-warnings-while-converting-is-this-normal)
1. [Zsh killed python — should I call the police?](#zsh-killed-python--should-i-call-the-police)
1. [How can I set a custom resolution?](#how-can-i-set-a-custom-resolution)
1. [Will image-to-image be implemented?](#will-image-to-image-be-implemented)
1. [Can I use a custom upscaler?](#can-i-use-a-custom-upscaler)
2. [What is DPM-Solver++ and PNDM?](#what-is-dpm-solver-and-pndm)
1. [Why are the steps capped at 50?](#why-are-the-steps-capped-at-50)
1. [Why do my images look different from *software name*?](#why-do-my-images-look-different-from-software-name)
2. [Where can I propose new ideas?](#where-can-i-propose-new-ideas)

<hr>

## What's a Core ML model?

It is a PyTorch-trained model (`saftetensors`, `ckpt`, etc.) converted to an Apple formatted model file (`.mlmodelc` in this case).
It runs way smoother, faster, and more efficiently than PyTorch models on silicon Macs since it can take full advantage of internal hardware dedicated exclusively to ML.

There are two types of Core ML models:
- `split-einsum` — provides a good balance between speed and low memory usage. It can be used with the `CPU + Neural Engine`, `CPU & GPU`, or `All` (all combined) option
- `original` — faster on M1 Pro, Max, and higher, but will use more memory. It can only be used with the `CPU & GPU` option

[↑ Back to top](#top)

## Where can I find pre-compiled Core ML models?

We have a dedicated [Hugging Face community](https://huggingface.co/coreml) exclusively for that. If you don't find the model you are looking for, ask on the #models channel in our [Discord server](https://discord.gg/x2kartzxGv), or read the next question to be able to compile it by yourself — then share it with us!

[↑ Back to top](#top)

## How do I convert a model to Core ML?

All of this is thoroughly explained in the wiki section [How to convert ckpt or safetensors files to Core ML](https://github.com/godly-devotion/MochiDiffusion/wiki/How-to-convert-ckpt-or-safetensors-files-to-Core-ML). If after reading carefully and fiddling around a bit you still have questions, feel free to ask some expert on [Discord](https://discord.gg/x2kartzxGv).

[↑ Back to top](#top)

## I get some warnings while converting. Is this normal?

If you get any of these:

```
TracerWarning: Converting a tensor to a Python boolean might cause the trace to be incorrect. We can't record the data flow of Python values, so this value will be treated as a constant in the future. This means that the trace might not generalize to other inputs!
```

```zsh
WARNING:__main__:Casted the `beta`(value=0.0) argument of `baddbmm` op from int32 to float32 dtype for conversion!
```

```zsh
WARNING:coremltools:Tuple detected at graph output. This will be flattened in the converted model.
```

```zsh
WARNING:coremltools:Saving value type of int64 into a builtin type of int32, might lose precision!
```

```zsh
WARNING:coremltools:Tuple detected at graph output. This will be flattened in the converted model.
```

You're fine.

[↑ Back to top](#top)

## Zsh killed python — should I call the police?

Don't yet. It is most likely that your Mac has run out of memory. Close some memory-hungry applications you may have opened and do the process again. Still not working? Reboot. If it still fails multiple times in a row, try executing the conversion commands one by one, like this:

```bash
python -m python_coreml_stable_diffusion.torch2coreml --convert-vae-encoder -o <output-mlpackages-directory> && \
python -m python_coreml_stable_diffusion.torch2coreml --convert-vae-decoder -o <output-mlpackages-directory> && \
python -m python_coreml_stable_diffusion.torch2coreml --convert-unet -o <output-mlpackages-directory> && \
python -m python_coreml_stable_diffusion.torch2coreml --convert-text-encoder -o <output-mlpackages-directory> && \
python -m python_coreml_stable_diffusion.torch2coreml --convert-safety-checker -o <output-mlpackages-directory> &&
```

If zsh keeps killing pythons after that, you can call the police on our [Discord server](https://discord.gg/x2kartzxGv).

[↑ Back to top](#top)

## How can I set a custom resolution?

As of now, custom resolution via software is not supported by Core ML models. You can only convert `original` versions to a desired resolution as mentioned in [Convert diffusers → mlmodelc](https://github.com/godly-devotion/MochiDiffusion/wiki/How-to-convert-ckpt-or-safetensors-files-to-Core-ML#convert-diffusers--mlmodelc-takes-15-20-minutes). Once converted, the model will output images at the chosen image size. You can [blame Apple](https://github.com/apple/ml-stable-diffusion/issues) for that 👹

[↑ Back to top](#top)

## Will image-to-image be implemented?

Apple just briefly [released an update](https://github.com/apple/ml-stable-diffusion/releases/tag/0.2.0) for image-to-image, so we will be adding it to Mochi Diffusion soon.

[↑ Back to top](#top)

## Can I use a custom upscaler?

We have already implemented RealESRGAN in the app, but we're planning to add a custom upscaler option soon.

[↑ Back to top](#top)

## What is DPM-Solver++ and PNDM?

They are the schedulers (also known as samplers) doing the dirty work of converting noise into images. We recommend using DPM-Solver++, which gives awesome results starting from as low as 10 steps only.

For a more technical reading, you can take a look at the Hugging Face pages for [DPM-Solver++](https://huggingface.co/docs/diffusers/api/schedulers/multistep_dpm_solver) and [PNDM](https://huggingface.co/docs/diffusers/main/en/api/schedulers/pndm) respectively.

[↑ Back to top](#top)

## Why are the steps capped at 50?

We found that improvements after 40-50 steps are negligible, especially with DPM-Solver++. If we get a lot of requests about a higher step limit, we may consider adding it.

[↑ Back to top](#top)

## Why do my images look different from *software name*?

This is well detailed in Apple's `ml-stable-diffusion` [FAQ #8](https://github.com/apple/ml-stable-diffusion#-faq), but here's a TL;DR version:

- Different random number generator
- Every hardware process the images differently
- Variations while converting to Core ML
- Quantization from FP32 to FP16

Other than that, note that prompt weights are not supported right now for Core ML models. So if you were using parentheses or brackets, remove them from your prompts. You can [blame Apple](https://github.com/apple/ml-stable-diffusion/issues) for that 👹

It is also a safe idea to always check with the `CPU & GPU` option if things get better.

[↑ Back to top](#top)

## Where can I propose new ideas?

We have made a [Discord server](https://discord.gg/x2kartzxGv) for that!

Before proposing new ideas, be sure that any of those aren't already cooking:

- Improved search capabilities
- Images auto-save (including gallery history when quitting)
- Gallery multiselection via mouse
- Custom upscaler option
- Image-to-image

For bugs: search if they have already been pointed out in the [issues on GitHub](https://github.com/godly-devotion/MochiDiffusion/issues). If not, feel free to open a new one.

[↑ Back to top](#top)