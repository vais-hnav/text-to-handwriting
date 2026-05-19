# Troubleshooting

This document collects problems and fixes as we encounter them.

## Python Version Is Wrong

Symptom:

```text
python --version
```

prints a version other than Python 3.10.

Fix:

```bash
cd /Users/vaishnav/Documents/Workspace/text-to-handwriting
source .venv/bin/activate
python --version
```

If it still shows the wrong version, the virtual environment may need to be
recreated using Python 3.10.

## Conda Is Not Installed

Current status:

```text
Conda installed: no
```

This is not a problem yet. We are using Python `venv`.

If DiffusionPen strongly depends on Conda, we will decide later whether to
install Miniforge or use free Google Colab.

## CUDA Is Not Available

On the MacBook Air M5, this is expected.

CUDA is NVIDIA's GPU system. Apple Silicon Macs use Apple's GPU stack instead.
For PyTorch, the relevant backend is usually called MPS.

## Apple MPS Cannot Be Checked Yet

If PyTorch is not installed, the environment script cannot check MPS.

After installing PyTorch, run:

```bash
python tools/check_environment.py
```

Expected useful result:

```text
Apple Silicon MPS available: yes
```

If MPS is not available, local inference may still run on CPU, but it can be
slow.

## Apple MPS Backend Is Built But Not Available

Current Phase 4 result:

```text
mps built: True
mps available: False
```

This means the installed PyTorch package knows about Apple's MPS backend, but
PyTorch does not currently see it as usable from this environment.

Impact:

- CUDA is not available on Apple Silicon Macs.
- MPS is not currently available.
- Local inference may have to run on CPU.
- If CPU inference is too slow or fails, free Google Colab is our fallback.

We will not solve this until needed. The first dependency goal was to install
and import the packages successfully, and that is complete.

## PyTorch Is Not Installed

Earlier status before Phase 4:

```text
PyTorch installed: no
```

After Phase 4, PyTorch is installed in `.venv`.

Check with:

```bash
python tools/check_environment.py
```

## Out Of Memory

Possible symptoms:

- Python process crashes
- process gets killed
- model loading fails
- generation starts but stops unexpectedly

Possible fixes:

- reduce batch size
- use smaller sample settings if the repo supports them
- close other apps
- use free Google Colab for inference

## Model Weight Path Errors

Possible symptoms:

- file not found
- checkpoint not found
- missing `.pt`, `.pth`, or `.ckpt` file
- model loads but output is broken

Likely cause:

The pretrained weights are missing or placed in the wrong folder.

Fix:

Check `docs/setup_model.md` once Phase 5 is complete.

## Large Hugging Face Download Gets Stuck

Possible symptoms:

- download starts but stops making visible progress
- `.incomplete` files remain in `.cache/huggingface/download/`
- one file finishes but another large file never appears

What happened in this project:

- a combined DiffusionPen download stalled
- retrying the remaining files one by one worked better

Practical fix:

1. Verify which files already landed in the real target folders.
2. Stop the stuck download process if needed.
3. Remove stale `.lock` files left by the dead process.
4. Retry the missing files one at a time with `hf download`.

This is especially useful for very large Hugging Face files like:

```text
saved_iam_data/train_word_IAM.pt
```

## Official Sampling May Still Need Raw IAM Files

Even after downloading pretrained weights, the DiffusionPen sampling code still
references paths such as:

```text
./iam_data/words
./iam_data/ascii/words.txt
./iam_data/ascii/forms.txt
```

Possible symptom in Phase 6:

- file not found errors pointing into `iam_data/`

Likely cause:

The official code uses raw IAM files to look up style reference images during
sampling, even though the preprocessed `.pt` dataset cache is present.

This is not a dependency-install problem. It is a data-layout assumption in the
official repository.

## Local Web App

Start the polished local app with:

```bash
source .venv/bin/activate
uvicorn app:app --host 127.0.0.1 --port 8501
```

Open:

```text
http://127.0.0.1:8501
```

If port `8501` is already busy, use another port:

```bash
uvicorn app:app --host 127.0.0.1 --port 8502
```

Useful operational endpoints:

```text
/healthz
/readyz
```

App data is local:

```text
data/app.sqlite3
data/uploads/
data/generations/
```

If generation fails, first check:

- at least one handwriting sample is uploaded
- the text is short enough for word-level generation
- PyTorch can see MPS with `python tools/check_environment.py`

## Upload Limit Errors

Current defaults:

- up to 5 files per upload request
- up to 24 stored samples per owner
- about 8 MB per uploaded file

These can be changed with environment variables such as:

```text
MAX_UPLOAD_FILES
MAX_SAMPLES_PER_OWNER
MAX_UPLOAD_BYTES
```

## Generation Feels Slow

Check the app device label. On this MacBook it should show:

```text
mps
```

If it shows `cpu`, PyTorch is not using the Apple GPU.

Speed controls in the app:

- `Fast`: 12 denoising steps
- `Balanced`: 20 denoising steps
- `Sharper`: 32 denoising steps

The first generation after a server restart may still feel slower because
PyTorch and MPS warm up model kernels. After warmup, short prompts should be
much faster.

## Short Words Look Too Large

DiffusionPen's pretrained IAM model generates word-sized images. A short word
can naturally fill the same `256x64` model canvas as a long word.

The app fixes this during page layout by processing the full prompt as one
paragraph unit. It estimates one shared character width from the generated
words and rescales every word before placing it on the page.

If this still looks odd, use cleaner reference samples and avoid mixing very
different handwriting styles in the same generation.

## Labelled Sample Does Not Improve Output Immediately

This is expected.

A labelled sample stores:

```text
image + exact transcription
```

Current DiffusionPen inference uses the image as the style reference. The label
is saved so we can build a clean dataset for optional future fine-tuning or
evaluation. For the best immediate quality, keep labelled samples short,
cleanly cropped, high contrast, and from the same handwriting style.

## Upload Says The Image Is Invalid

The app accepts real PNG and JPG image files. It normalizes uploads to PNG
internally so the reference bank is consistent.

If upload fails:

- make sure the file opens in Preview
- avoid screenshots with transparent backgrounds
- export the image again as PNG or JPG
- keep the file under normal photo size
