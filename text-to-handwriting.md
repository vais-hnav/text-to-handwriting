# Text to Handwriting

Turn typed text into handwriting-style page images using DiffusionPen, your own
reference samples, and a local web app.

This project wraps the open-source DiffusionPen model in a cleaner, more usable
workflow:

- upload handwriting reference samples
- optionally label samples with the exact text they contain
- type the text you want to generate
- render a handwriting-style page locally
- preview and download the result

The app is designed for personal, legitimate use. It is not intended for
signature forgery, impersonation, deceptive documents, or bypassing identity
verification.

## What This Project Is

This repository has two layers:

1. `external_models/diffusionpen/`
   The upstream DiffusionPen code, kept separate so the model logic is not
   mixed into the app.
2. `src/` and `app.py`
   Our wrapper, storage layer, page layout logic, and local web interface.

The current app uses a local FastAPI server with:

- guest mode and local accounts
- reference sample uploads
- labelled sample collection
- DiffusionPen-based generation
- page preview and PNG download
- health and readiness endpoints for deployment

## Why DiffusionPen

DiffusionPen is the chosen model for this project because it provides a strong
open-source handwriting generation baseline without requiring us to train a
model from scratch.

This repository focuses on:

- getting pretrained inference working reliably
- adapting it for local reference-driven generation
- improving usability around uploads, layout, and output quality
- keeping the code understandable for learning and iteration

## How It Works

At a high level:

1. You upload handwriting reference images.
2. The app preprocesses those images and feeds them into DiffusionPen's style
   path.
3. Typed text is split into generation units for the pretrained model.
4. Generated word images are normalized together so short words do not appear
   disproportionately large.
5. The normalized outputs are laid out onto a page and saved as a PNG.

Labelled samples are stored as:

```text
handwriting image + exact transcription
```

That label is valuable for future fine-tuning or evaluation, but it does not
automatically retrain the model during normal generation.

## Features

- local, offline-first app flow once model assets are present
- DiffusionPen inference wrapper
- custom handwriting reference uploads
- labelled sample capture for future supervised data
- guest sessions and local account support
- generation history and downloadable outputs
- Apple Silicon MPS support when PyTorch exposes it
- basic production-ready controls:
  health checks, secure cookie config, upload limits, session cleanup, and env
  based settings

## Tech Stack

- Python 3.10
- FastAPI
- Jinja2 templates
- PyTorch
- Diffusers
- Transformers
- Pillow
- SQLite
- DiffusionPen

## Quick Start

### 1. Create and activate the virtual environment

```bash
python3.10 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### 2. Set up DiffusionPen assets

This repository does not commit large pretrained weights, raw IAM data, or
generated local data.

Follow:

- [`docs/setup_model.md`](docs/setup_model.md)
- [`docs/troubleshooting.md`](docs/troubleshooting.md)

to clone the model repo, install dependencies, and download the required
weights into `external_models/diffusionpen/`.

### 3. Check the environment

```bash
python tools/check_environment.py
```

This prints Python, OS, Git, Conda, disk, and PyTorch device details,
including Apple MPS availability on Apple Silicon.

### 4. Run the app

```bash
uvicorn app:app --host 127.0.0.1 --port 8501
```

Open:

```text
http://127.0.0.1:8501
```

## App Workflow

1. Start in guest mode or create a local account.
2. Upload one or more handwriting samples.
3. Optionally add labelled samples with the exact written text.
4. Type the text you want to generate.
5. Choose a speed preset.
6. Generate, preview, and download the output page.

Current defaults:

- up to 5 uploads per request
- up to 24 stored samples per owner
- `Fast`, `Balanced`, and `Sharper` generation presets

## Production Notes

This app is still a local-first project, but it now supports deployment-oriented
configuration through environment variables.

Common settings:

```bash
export APP_ENV=production
export APP_HOST=0.0.0.0
export APP_PORT=8501
export SESSION_COOKIE_SECURE=true
export PRELOAD_MODEL=true
uvicorn app:app --host "$APP_HOST" --port "$APP_PORT"
```

Operational endpoints:

```text
/healthz
/readyz
```

## Repository Layout

```text
text-to-handwriting/
  app.py
  requirements.txt
  README.md

  docs/
    setup_model.md
    troubleshooting.md
    data_collection_guide.md

  external_models/
    diffusionpen/

  src/
    __init__.py
    config.py
    image_utils.py
    local_store.py
    model_engine.py
    text_generation.py

  static/
  templates/
  tools/
```

Useful docs:

- [`docs/setup_model.md`](docs/setup_model.md)
- [`docs/troubleshooting.md`](docs/troubleshooting.md)
- [`docs/data_collection_guide.md`](docs/data_collection_guide.md)

## What Is Not Committed

To keep the repository practical:

- large pretrained model weights are ignored
- raw IAM data is ignored
- local uploads and generated outputs are ignored
- the SQLite app database is ignored
- virtual environments and caches are ignored

After cloning on another machine, rerun the model setup steps locally.

## Current Status

Working today:

- pretrained DiffusionPen inference
- local reference-based generation
- paragraph-aware output scaling
- labelled sample collection
- local web app with accounts, history, and downloads

Not in scope yet:

- full model fine-tuning workflow
- multi-user hosted auth system
- signature-specific generation
- deceptive or verification-related use cases

## License and Upstream Credit

This project depends on DiffusionPen and keeps the upstream code in
`external_models/diffusionpen/`.

Please review the upstream repository and license files before redistributing or
building on top of the model code.
