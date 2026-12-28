# Text to Handwriting

Turn typed text into a handwritten page using samples of your own writing. The app uses DiffusionPen to generate words in a similar style, arranges them on a page, and lets you preview and download a PNG.

## Try it locally

1. Set up [Python 3.10 and the project dependencies](text-to-handwriting.md#quick-start). The pretrained weights are a [separate download](docs/setup_model.md#phase-5-download-pretrained-weights).
2. In the activated environment, run `uvicorn app:app --host 127.0.0.1 --port 8501`.
3. Open [the app](http://127.0.0.1:8501) as a guest. Upload a handwriting sample, type a sentence and generate a page.

Use only writing you have permission to reproduce. Avoid signatures and impersonation.

[How generation works](text-to-handwriting.md) · [Troubleshooting](docs/troubleshooting.md)
