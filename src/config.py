from __future__ import annotations

import os
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
EXTERNAL_MODEL_ROOT = PROJECT_ROOT / "external_models" / "diffusionpen"
OUTPUT_DIR = PROJECT_ROOT / "output"
REFERENCE_SAMPLE_DIR = PROJECT_ROOT / "data" / "reference_samples"

MODEL_SAVE_PATH = EXTERNAL_MODEL_ROOT / "diffusionpen_iam_model_path"
STYLE_MODEL_PATH = EXTERNAL_MODEL_ROOT / "style_models" / "iam_style_diffusionpen.pth"
STABLE_DIFFUSION_PATH = EXTERNAL_MODEL_ROOT / "stable-diffusion-v1-5"
TRAIN_WORD_CACHE = EXTERNAL_MODEL_ROOT / "saved_iam_data" / "train_word_IAM.pt"

IMAGE_WIDTH = 256
IMAGE_HEIGHT = 64
REFERENCE_IMAGE_COUNT = 5
DDIM_STEPS = 20
FAST_DDIM_STEPS = 12
QUALITY_DDIM_STEPS = 32
BATCH_SIZE = 4
MAX_WORD_LENGTH = 40

PAGE_WIDTH = 1600
PAGE_HEIGHT = 2200
PAGE_MARGIN_X = 120
PAGE_MARGIN_Y = 140
PAGE_LINE_GAP = 36
PAGE_WORD_GAP = 20
PAGE_RENDERED_WORD_HEIGHT = 58
PAGE_DEFAULT_CHAR_WIDTH = 22
PAGE_MIN_CHAR_WIDTH = 14
PAGE_MAX_CHAR_WIDTH = 30
PAGE_BACKGROUND = "white"


def env_bool(name: str, default: bool) -> bool:
    value = os.getenv(name)
    if value is None:
        return default
    return value.strip().lower() in {"1", "true", "yes", "on"}


APP_ENV = os.getenv("APP_ENV", "development").strip().lower()
HOST = os.getenv("APP_HOST", "127.0.0.1")
PORT = int(os.getenv("APP_PORT", "8501"))
PRELOAD_MODEL = env_bool("PRELOAD_MODEL", True)
SESSION_COOKIE_NAME = os.getenv("SESSION_COOKIE_NAME", "handwriting_session")
SESSION_COOKIE_SECURE = env_bool("SESSION_COOKIE_SECURE", APP_ENV == "production")
SESSION_COOKIE_MAX_AGE = int(os.getenv("SESSION_COOKIE_MAX_AGE", str(60 * 60 * 24 * 30)))
MAX_UPLOAD_PIXELS = int(os.getenv("MAX_UPLOAD_PIXELS", "12000000"))
MAX_UPLOAD_BYTES = int(os.getenv("MAX_UPLOAD_BYTES", str(8 * 1024 * 1024)))
MAX_UPLOAD_FILES = int(os.getenv("MAX_UPLOAD_FILES", "5"))
MAX_SAMPLES_PER_OWNER = int(os.getenv("MAX_SAMPLES_PER_OWNER", "24"))
MAX_TRANSCRIPTION_CHARS = int(os.getenv("MAX_TRANSCRIPTION_CHARS", "120"))
MAX_PROMPT_CHARS = int(os.getenv("MAX_PROMPT_CHARS", "320"))
MAX_PROMPT_WORDS = int(os.getenv("MAX_PROMPT_WORDS", "40"))
READY_SAMPLE_LIMIT = int(os.getenv("READY_SAMPLE_LIMIT", "8"))
SESSION_RETENTION_DAYS = int(os.getenv("SESSION_RETENTION_DAYS", "30"))
DEFAULT_SEED = int(os.getenv("DEFAULT_SEED", "7"))
