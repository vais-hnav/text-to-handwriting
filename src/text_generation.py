from __future__ import annotations

import re
from pathlib import Path
from typing import Sequence

from PIL import Image

from . import config
from .image_utils import layout_page, normalize_words_for_paragraph, save_image
from .model_engine import DiffusionPenEngine


def split_text_for_generation(text: str) -> list[str]:
    if len(text) > config.MAX_PROMPT_CHARS:
        raise ValueError(f"Please keep the prompt under {config.MAX_PROMPT_CHARS} characters.")
    tokens = re.findall(r"\S+", text.strip())
    if not tokens:
        raise ValueError("Please enter some text to generate.")
    if len(tokens) > config.MAX_PROMPT_WORDS:
        raise ValueError(f"Please keep the prompt under {config.MAX_PROMPT_WORDS} words.")
    return tokens


def generate_page(
    engine: DiffusionPenEngine,
    text: str,
    reference_images: Sequence[Image.Image | bytes | str | Path],
    seed: int = config.DEFAULT_SEED,
    steps: int = config.DDIM_STEPS,
    batch_size: int = config.BATCH_SIZE,
) -> tuple[Image.Image, list[Image.Image], list[str]]:
    tokens = split_text_for_generation(text)
    generated_words: list[Image.Image] = []

    for start in range(0, len(tokens), batch_size):
        token_batch = tokens[start:start + batch_size]
        results = engine.generate_words(token_batch, reference_images, seed=seed + start, steps=steps)
        generated_words.extend(result.image for result in results)

    page = layout_page(generated_words, tokens)
    return page, generated_words, tokens


def save_generation_outputs(
    page_image: Image.Image,
    word_images: Sequence[Image.Image],
    tokens: Sequence[str],
    output_dir: Path = config.OUTPUT_DIR,
) -> dict[str, Path]:
    output_dir.mkdir(parents=True, exist_ok=True)
    saved_paths: dict[str, Path] = {}
    page_path = save_image(page_image, output_dir / "generated_page.png")
    saved_paths["page"] = page_path

    words_dir = output_dir / "generated_words"
    words_dir.mkdir(parents=True, exist_ok=True)
    normalized_words = normalize_words_for_paragraph(word_images, tokens)
    for token, image in zip(tokens, normalized_words):
        safe_token = re.sub(r"[^A-Za-z0-9_-]+", "_", token).strip("_") or "token"
        saved_paths[f"word:{token}"] = save_image(image, words_dir / f"{safe_token}.png")
    return saved_paths
