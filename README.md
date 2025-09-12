# Interactive Diffusion for Medical Image Segmentation via Scribble-Conditioned Guidance

<img src="img/structure.png" alt="Model structure" align="right" width="600">

**Built on the MedSegDiff diffusion backbone, we introduce a ControlNet-style conditional branch driven by user scribbles. An adjustable scribble-weight balances robustness and controllability, and a lightweight Gradio UI is provided for interactive segmentation.**

<br clear="right"/>

## Interactive UI Overview

<!-- Built on the MedSegDiff diffusion backbone, we introduce a ControlNet-style conditional branch driven by user scribbles. An adjustable scribble-weight balances robustness and controllability, and a lightweight Gradio UI is provided for interactive segmentation. -->

<!-- ![Model structure](img/structure.png)   -->
![User interface](img/UI.png)

## Key Features
- **Controllable interaction:** Users provide semantic guidance via scribbles; the scribble-weight is adjustable, exhibiting “low weight = robust; high weight = controllable” behaviour.
- **Diffusion backbone:** MedSegDiff acts as the generative prior, ensuring global consistency and detail fidelity, and supporting iterative refinement.
- **Interaction-friendly latency:** With a fixed configuration we achieve interactive latency (P95 < 2 s) with Dice > 0.90.
- **Cross-domain warm start:** In the ISIC → PH² setting, single-interaction Dice improves from 0.8967 to 0.9163 (+0.0196), closing ~69.5% of the cross-domain gap compared with re-inference without scribbles.
- **Out-of-the-box demo:** Gradio interface (upload, scribble/edit, weight control, visualisation) and a demo video for quick start.
- **Multi-GPU training supported.**

## Resources
<!-- - Demo video: link  
- Model weights: link -->

<!-- [![Demo video](https://img.shields.io/badge/Demo-Video-blue)](https://example.com/demo)
[![Model weights](https://img.shields.io/badge/Weights-Download-brightgreen)](https://example.com/weights) -->

- Demo video: [watch now][demo]
- Model weights: [download][weights]

[demo]: https://drive.google.com/drive/folders/1QVGmKsFvNdL8tS6KhxASoXh6EFIcLaiu?usp=drive_link
[weights]: https://drive.google.com/file/d/1yRMew02UgfEM6XqeqNFcApsIZ36B5W3a/view?usp=sharing


## Requirements

**Install**
```bash
pip install -r requirement.txt
````

**Reference stack (tested)**
- Ubuntu **22.04 LTS** (x86_64), glibc 2.35  
- Python **3.12**  
- NVIDIA GPU (≥ **12 GB** VRAM recommended)  
- CUDA **12.8** + driver (`nvidia-smi` should show *CUDA Version: 12.8*)  
- PyTorch **2.8.0** (**cu128** build)

**Out of scope**

* CPU-only execution
* Windows / WSL / macOS
* Mismatched CUDA/PyTorch (non-12.8 or non-cu128)
* Divergent Python/CUDA versions

> **Heads-up:** We plan to publish a **Hugging Face Space** so you can try the demo in your browser with **no local set-up**. Watch this repo for updates.


## Quick Start (Gradio UI)

```bash
python corelib64/entrypoint.py
```

The UI launches on `0.0.0.0:6006`. Our cloud set-up binds to 0.0.0.0 (all interfaces) on port 6006 so the UI can be reached from your laptop through the server’s network. This is convenient for remote training/annotation where the process runs on a GPU VM.


## Inference

Programmatic base inference is in `corelib64/segmentation_pipeline.py` and control-guided inference in `corelib64/control_guided_pipeline.py`.
These do not emit explicit artefacts by default because they are wired to the frontend. If you wish to test locally, call their exported functions directly from your own scripts.


## Training

You may use the provided weights or re-train from scratch.

Training driver: `corelib64/driver.py`

Example (adjust paths and hyper-parameters to your dataset):

```bash
python corelib64/driver.py \
  --data_path /path/to/datasets \
  --img_folder Train/ISBI2016_ISIC_Part3B_Training_Data \
  --csv_file Train/ISBI2016_ISIC_Part3B_Training_GroundTruth.csv \
  --batch_size 32 \
  --epochs 50 \
  --save_every 5 \
  --image_size 128
```

**Notes**

* Ensure sufficient GPU memory. Consider gradient accumulation and mixed-precision.
* For multi-GPU, use `torchrun` or your launcher of choice; distributed training assumes NCCL on Linux.


## To-do

☑️ Deploy on Hugging Face Spaces


## Thanks

This repository draws substantial inspiration or code from: [openai/improved-diffusion][imp], [LuChengTHU/dpm-solver][dpm], [lucidrains/med-seg-diff-pytorch][msd], [lllyasviel/ControlNet][cn], [ImprintLab/MedSegDiff][med]

[imp]: https://github.com/openai/improved-diffusion
[dpm]: https://github.com/LuChengTHU/dpm-solver
[msd]: https://github.com/lucidrains/med-seg-diff-pytorch
[cn]: https://github.com/lllyasviel/ControlNet
[med]: https://github.com/ImprintLab/MedSegDiff

