from __future__ import annotations

from io import BytesIO
from pathlib import Path
from typing import Sequence

import numpy as np
import torch
from PIL import Image, ImageOps
from torchvision import transforms

from . import config


def open_image(source: Image.Image | bytes | str | Path) -> Image.Image:
    if isinstance(source, Image.Image):
        return source.convert("RGB")
    if isinstance(source, (str, Path)):
        return Image.open(source).convert("RGB")
    if isinstance(source, bytes):
        return Image.open(BytesIO(source)).convert("RGB")
    raise TypeError(f"Unsupported image source type: {type(source)!r}")


def normalize_reference_count(images: Sequence[Image.Image], target_count: int = config.REFERENCE_IMAGE_COUNT) -> list[Image.Image]:
    if not images:
        raise ValueError("At least one reference image is required.")

    normalized = [image.convert("RGB") for image in images]
    if len(normalized) >= target_count:
        return normalized[:target_count]

    while len(normalized) < target_count:
        normalized.append(normalized[len(normalized) % len(images)].copy())
    return normalized[:target_count]


def resize_and_pad_reference(image: Image.Image, width: int = config.IMAGE_WIDTH, height: int = config.IMAGE_HEIGHT) -> Image.Image:
    image = image.convert("RGB")
    src_width, src_height = image.size
    if src_height == 0 or src_width == 0:
        raise ValueError("Reference image has invalid size.")

    scaled_width = max(1, int(src_width * height / src_height))
    resized = image.resize((scaled_width, height), Image.Resampling.LANCZOS)

    if scaled_width <= width:
        return ImageOps.pad(resized, size=(width, height), color="white")

    while resized.width > width:
        resized = resized.resize((max(width, resized.width - 20), height), Image.Resampling.LANCZOS)
    canvas = Image.new("RGB", (width, height), "white")
    offset_x = max(0, (width - resized.width) // 2)
    canvas.paste(resized, (offset_x, 0))
    return canvas


def build_reference_tensor(
    images: Sequence[Image.Image | bytes | str | Path],
    transform: transforms.Compose,
    device: str,
) -> torch.Tensor:
    pil_images = [resize_and_pad_reference(crop_whitespace(open_image(image))) for image in images]
    normalized = normalize_reference_count(pil_images)
    tensor_images = [transform(image) for image in normalized]
    return torch.stack(tensor_images).to(device)


def crop_whitespace(image: Image.Image, threshold: int = 235) -> Image.Image:
    gray = image.convert("L")
    array = np.array(gray)
    coords = np.argwhere(array < threshold)
    if coords.size == 0:
        return image
    top_left = coords.min(axis=0)
    bottom_right = coords.max(axis=0) + 1
    cropped = array[top_left[0]:bottom_right[0], top_left[1]:bottom_right[1]]
    cropped = np.where(cropped >= threshold, 255, cropped).astype(np.uint8)
    return Image.fromarray(cropped).convert("RGB")


def visible_char_count(text: str) -> int:
    visible_chars = [char for char in text if not char.isspace()]
    return max(1, len(visible_chars))


def estimate_paragraph_char_width(
    word_images: Sequence[Image.Image],
    tokens: Sequence[str],
    target_height: int = config.PAGE_RENDERED_WORD_HEIGHT,
) -> int:
    candidates: list[tuple[int, float]] = []
    for image, token in zip(word_images, tokens):
        cropped = crop_whitespace(image)
        if cropped.height == 0:
            continue
        char_count = visible_char_count(token)
        width_at_target_height = cropped.width * (target_height / cropped.height)
        candidates.append((char_count, width_at_target_height / char_count))

    if not candidates:
        return config.PAGE_DEFAULT_CHAR_WIDTH

    _, char_width = max(candidates, key=lambda item: item[0])
    return int(
        min(
            config.PAGE_MAX_CHAR_WIDTH,
            max(config.PAGE_MIN_CHAR_WIDTH, round(char_width)),
        )
    )


def normalize_words_for_paragraph(
    word_images: Sequence[Image.Image],
    tokens: Sequence[str],
    target_height: int = config.PAGE_RENDERED_WORD_HEIGHT,
) -> list[Image.Image]:
    char_width = estimate_paragraph_char_width(word_images, tokens, target_height)
    normalized: list[Image.Image] = []

    for image, token in zip(word_images, tokens):
        cropped = crop_whitespace(image)
        char_count = visible_char_count(token)
        target_width = max(8, int(char_count * char_width))
        normalized.append(cropped.resize((target_width, target_height), Image.Resampling.LANCZOS))

    return normalized


def layout_page(
    word_images: Sequence[Image.Image],
    tokens: Sequence[str] | None = None,
    page_width: int = config.PAGE_WIDTH,
    page_height: int = config.PAGE_HEIGHT,
    margin_x: int = config.PAGE_MARGIN_X,
    margin_y: int = config.PAGE_MARGIN_Y,
    word_gap: int = config.PAGE_WORD_GAP,
    line_gap: int = config.PAGE_LINE_GAP,
) -> Image.Image:
    page = Image.new("RGB", (page_width, page_height), config.PAGE_BACKGROUND)
    x = margin_x
    y = margin_y
    line_height = config.PAGE_RENDERED_WORD_HEIGHT
    laid_out_images = (
        normalize_words_for_paragraph(word_images, tokens)
        if tokens is not None
        else [crop_whitespace(image) for image in word_images]
    )

    for image in laid_out_images:
        if x + image.width > page_width - margin_x:
            x = margin_x
            y += line_height + line_gap

        if y + image.height > page_height - margin_y:
            raise ValueError("Generated text does not fit on a single page with current settings.")

        paste_y = y + max(0, line_height - image.height)
        page.paste(image, (x, paste_y))
        x += image.width + word_gap

    return page


def save_image(image: Image.Image, output_path: Path) -> Path:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    image.save(output_path)
    return output_path
