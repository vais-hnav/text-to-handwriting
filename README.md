# Handwriting ML App

This project will convert typed text into handwriting-style images using
DiffusionPen.

We are building it slowly and safely:

1. Check the local ML environment.
2. Create a clean project structure.
3. Clone the official DiffusionPen repository.
4. Install DiffusionPen dependencies.
5. Download pretrained weights.
6. Run the official DiffusionPen inference command.
7. Only after inference works, build our own Python wrapper and Streamlit app.

The first goal is not the app. The first goal is to prove pretrained
DiffusionPen inference works.

That milestone is complete. The project now includes:

1. A working local DiffusionPen setup.
2. A Python wrapper that accepts custom reference images.
3. A polished local FastAPI web app with guest mode, accounts, uploads, generation, preview, and download.

## Current Constraints

- Python-first because DiffusionPen and ML inference are Python-based.
- Other languages or UI tools are allowed later if they clearly help.
- No paid APIs or paid cloud services.
- No external AI APIs.
- Run locally when possible.
- Use free Google Colab only if local inference is not practical.
- Use DiffusionPen as the selected model.
- Do not train from scratch.
- Keep third-party model code separate from our own code.

## Project Layout

```text
text-to-handwriting/
  README.md
  app.py
  requirements.txt

  external_models/
    diffusionpen/

  data/
    reference_samples/
    input_texts/

  output/

  src/
    __init__.py
    model_engine.py
    image_utils.py
    text_generation.py
    config.py

  tools/
    check_environment.py

  docs/
    setup_model.md
    data_collection_guide.md
    troubleshooting.md
```

Some files in this layout will be created in later phases. We are not building
the app until the official DiffusionPen inference command works.

## Run The App

Activate the virtual environment and start the local web server:

```bash
cd /Users/vaishnav/Documents/Workspace/text-to-handwriting
source .venv/bin/activate
uvicorn app:app --host 127.0.0.1 --port 8501
```

The app lets you:

- continue as a guest
- create a local account
- sign in to a local account
- type text
- upload up to 5 handwriting reference images per request
- keep up to 24 reference images per account or guest session by default
- upload labelled samples by pairing a handwriting image with the exact text written in it
- generate a handwritten page image
- preview the result
- download the generated PNG

Generation speed options:

- `Fast`: 12 diffusion steps
- `Balanced`: 20 diffusion steps
- `Sharper`: 32 diffusion steps

The app batches words together and uses Apple Silicon MPS when available.
Generated words are then laid out as one paragraph using a shared character
scale, so short words do not appear oversized compared with longer words.

Labelled samples are stored locally and preferred first as style references.
They do not automatically fine-tune DiffusionPen yet, but they give us the
right dataset shape for optional future fine-tuning.

Local app data is stored under:

```text
data/app.sqlite3
data/uploads/
data/generations/
```

## Production Notes

The app now supports deployment-oriented environment variables:

```bash
export APP_ENV=production
export APP_HOST=0.0.0.0
export APP_PORT=8501
export SESSION_COOKIE_SECURE=true
export PRELOAD_MODEL=true
uvicorn app:app --host "$APP_HOST" --port "$APP_PORT"
```

Health endpoints:

```text
/healthz
/readyz
```

Important repository note:

- large model weights are not committed
- raw IAM data is not committed
- local uploads, generations, and SQLite data are not committed

After cloning the repo on another machine, follow `docs/setup_model.md` to
recreate the DiffusionPen model folders locally.

## Python Environment

This project uses a local virtual environment:

```bash
source .venv/bin/activate
python --version
```

Expected Python version:

```text
Python 3.10.20
```

## Environment Check

Run:

```bash
python tools/check_environment.py
```

This prints:

- Python version
- operating system
- Mac hardware details
- Git and Conda status
- disk space
- PyTorch, CUDA, and Apple Silicon MPS status

## Model Status

The official DiffusionPen sampling workflow has already been verified locally.
Sample outputs from the official repository are in:

```text
external_models/diffusionpen/image_samples/
```

The custom wrapper path for uploaded reference images has also been verified.
Example generated files are in:

```text
output/
```

## Safety Scope

This project is for personal and legitimate use only. We will not build
features for forging signatures, impersonating people, bypassing verification,
or creating deceptive documents.
