# Setup Model Notes

This document will track the exact commands used to set up DiffusionPen.

We are intentionally documenting commands as we go. ML projects often fail
because small environment details are forgotten. A setup document makes the
project repeatable for your future self.

Important repository note:

- the GitHub repository should not include large pretrained weights
- the GitHub repository should not include raw IAM data
- after cloning, you must rerun these setup steps locally

## Current Machine

From Phase 1:

```text
Machine: MacBook Air, Apple M5
Memory: 16 GB
OS: macOS 26.4.1
Python: 3.10.20 inside .venv
Git: installed
Conda: not installed
PyTorch: installed in Phase 4
CUDA: not available
Apple MPS: backend is built, but not available in this environment
```

## Activate The Environment

Always activate the project environment before running Python commands:

```bash
cd /Users/vaishnav/Documents/Workspace/text-to-handwriting
source .venv/bin/activate
python --version
```

Expected:

```text
Python 3.10.20
```

## Phase 3 Preview: Clone DiffusionPen

We will clone the official DiffusionPen repository into:

```text
external_models/diffusionpen/
```

We will keep the original repository code separate from our own project code.
This makes upgrades, debugging, and learning easier.

## Phase 3: Clone DiffusionPen

Completed command:

```bash
git clone https://github.com/koninik/DiffusionPen.git external_models/diffusionpen
```

Cloned repository:

```text
URL: https://github.com/koninik/DiffusionPen.git
Branch: main
Commit: 059e2f2
Local path: external_models/diffusionpen/
```

Why this location matters:

- `external_models/diffusionpen/` is third-party code.
- `src/` is for our own wrapper code later.
- Keeping them separate makes debugging easier.
- Keeping them separate helps us avoid accidentally rewriting the official model.

Important files found in the DiffusionPen repository:

```text
external_models/diffusionpen/README.md
external_models/diffusionpen/train.py
external_models/diffusionpen/style_encoder_train.py
external_models/diffusionpen/unet.py
external_models/diffusionpen/feature_extractor.py
external_models/diffusionpen/utils/
```

Official pretrained resources mentioned by the repository:

```text
saved_iam_data/
style_models/
diffusionpen_iam_model_path/
```

The official README says these folders should be placed in the main
DiffusionPen code directory:

```text
external_models/diffusionpen/
```

Official sampling commands from the DiffusionPen README:

```bash
python train.py --save_path ./diffusionpen_iam_model_path --style_path ./style_models/iam_style_diffusionpen.pth --train_mode sampling --sampling_mode single_sampling
```

```bash
python train.py --save_path ./diffusionpen_iam_model_path --style_path ./style_models/iam_style_diffusionpen.pth --train_mode sampling --sampling_mode paragraph
```

We are not running these commands yet. First we need Phase 4 dependencies and
Phase 5 pretrained weights.

## Phase 4 Preview: Install Dependencies

We will inspect the DiffusionPen repository instructions first.

If the repository supports pip, we will use the project `.venv`.
If the repository strongly requires Conda, we will pause and discuss before
installing Conda because your machine does not currently have it.

## Phase 4: Install Dependencies

The DiffusionPen repository does not include a top-level `requirements.txt` or
`environment.yml`, so we inspected imports in the official code.

Main dependency imports found:

```text
torch
torchvision
diffusers
transformers
timm
numpy
Pillow
scikit-image
opencv-python
tqdm
einops
wandb
```

We recorded these in the project-level `requirements.txt`.

Install command used:

```bash
source .venv/bin/activate
pip install -r requirements.txt
```

Installed key versions:

```text
torch==2.12.0
torchvision==0.27.0
diffusers==0.38.0
transformers==5.8.1
timm==1.0.27
numpy==2.2.6
Pillow==12.2.0
scikit-image==0.25.2
opencv-python==4.13.0.92
tqdm==4.67.3
einops==0.8.2
wandb==0.27.0
```

Verification commands used:

```bash
python tools/check_environment.py
```

```bash
python -c "import torch; import torchvision; print(torch.__version__); print(torchvision.__version__)"
```

```bash
python -c "import numpy, PIL, skimage, cv2, tqdm, einops, timm, wandb; from diffusers import AutoencoderKL, DDIMScheduler; from transformers import CanineModel, CanineTokenizer; print('diffusionpen dependency imports ok')"
```

```bash
pip check
```

Verification result:

```text
PyTorch installed: yes
PyTorch version: 2.12.0
CUDA available: no
Apple Silicon MPS backend built: yes
Apple Silicon MPS available: no
pip check: No broken requirements found.
DiffusionPen dependency imports: ok
DiffusionPen local module imports: ok
```

Important Mac note:

The installed PyTorch build includes the MPS backend, but this environment
currently reports MPS as unavailable. That means official inference may need to
run on CPU locally, or we may need free Google Colab if CPU inference is too
slow or if DiffusionPen requires CUDA-style behavior.

Important DiffusionPen code note:

The official `train.py` defaults to:

```text
--device cuda:0
```

That default is for NVIDIA GPUs. On this MacBook, CUDA is not available.
During Phase 6 we will need to handle the device setting carefully.

## Phase 5 Preview: Pretrained Weights

Model weights are the learned parameters of the model. The code tells Python
how the model is shaped, but the weights contain what the model learned.

DiffusionPen cannot generate useful handwriting without the correct pretrained
weights in the expected folders.

We will document:

- where the weights come from
- where they are placed
- how to verify they exist
- common download or path errors

## Phase 5: Download Pretrained Weights

We downloaded the minimal set needed for official DiffusionPen inference rather
than the entire Hugging Face repository.

Why not download everything:

- the full DiffusionPen Hugging Face bundle is about 10 GB
- `optim.pt` is for training resume, not inference
- extra style model variants are not needed for the official sampling command
- the Stable Diffusion repository contains duplicate VAE weight formats

### DiffusionPen Hugging Face Dry Run

Dry run command:

```bash
source .venv/bin/activate
hf download konnik/DiffusionPen --include "saved_iam_data/*" --include "style_models/*" --include "diffusionpen_iam_model_path/models/*" --local-dir external_models/diffusionpen --dry-run
```

Dry run result:

```text
9 files, about 10.0 GB total
```

### Stable Diffusion Dry Run

Dry run command:

```bash
hf download stable-diffusion-v1-5/stable-diffusion-v1-5 --include "vae/*" --include "scheduler/*" --local-dir external_models/diffusionpen/stable-diffusion-v1-5 --dry-run
```

Dry run result:

```text
6 files, about 1.0 GB total
```

### Actual Files Downloaded

DiffusionPen files:

```bash
hf download konnik/DiffusionPen diffusionpen_iam_model_path/models/ckpt.pt diffusionpen_iam_model_path/models/ema_ckpt.pt style_models/iam_style_diffusionpen.pth saved_iam_data/train_word_IAM.pt --local-dir external_models/diffusionpen
```

Stable Diffusion files:

```bash
hf download stable-diffusion-v1-5/stable-diffusion-v1-5 vae/config.json vae/diffusion_pytorch_model.safetensors scheduler/scheduler_config.json --local-dir external_models/diffusionpen/stable-diffusion-v1-5
```

### Files Present After Download

```text
external_models/diffusionpen/diffusionpen_iam_model_path/models/ckpt.pt
external_models/diffusionpen/diffusionpen_iam_model_path/models/ema_ckpt.pt
external_models/diffusionpen/style_models/iam_style_diffusionpen.pth
external_models/diffusionpen/saved_iam_data/train_word_IAM.pt
external_models/diffusionpen/stable-diffusion-v1-5/scheduler/scheduler_config.json
external_models/diffusionpen/stable-diffusion-v1-5/vae/config.json
external_models/diffusionpen/stable-diffusion-v1-5/vae/diffusion_pytorch_model.safetensors
```

Approximate sizes observed locally:

```text
ckpt.pt                        648 MB
ema_ckpt.pt                    648 MB
iam_style_diffusionpen.pth      10 MB
train_word_IAM.pt              4.9 GB
VAE safetensors                319 MB
```

Total `external_models/diffusionpen/` size after Phase 5:

```text
about 6.6 GB
```

### Important Caveat For Phase 6

The pretrained files are in place, but the official sampling code still reads
additional IAM paths inside `train.py`, including:

```text
./utils/splits_words/iam_train_val.txt
./iam_data/words
./iam_data/ascii/words.txt
./iam_data/ascii/forms.txt
```

This means pretrained checkpoints alone may not be enough for the official
sampling command. The repository appears to rely on raw IAM word images for
style image lookup during sampling.

So Phase 6 will test the official command honestly. If it fails due to missing
IAM raw data, we will document that exact blocker and decide the smallest clean
next step.

## Phase 6 Preview: Official Inference

Before writing app code, we will run the official sample or inference command
recommended by DiffusionPen.

Only after that works will we create our own wrapper code.
