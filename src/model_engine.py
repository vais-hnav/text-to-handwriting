from __future__ import annotations

import random
import sys
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from typing import Sequence

import torch
from diffusers import AutoencoderKL, DDIMScheduler
from PIL import Image
from torch import nn
from torchvision import transforms
from transformers import CanineModel, CanineTokenizer

from . import config
from .image_utils import build_reference_tensor

EXTERNAL_MODEL_ROOT = str(config.EXTERNAL_MODEL_ROOT)
if EXTERNAL_MODEL_ROOT not in sys.path:
    sys.path.insert(0, EXTERNAL_MODEL_ROOT)

from feature_extractor import ImageEncoder  # type: ignore  # noqa: E402
from unet import UNetModel  # type: ignore  # noqa: E402


class SingleDeviceWrapper(nn.Module):
    """Preserve the `.module` access pattern expected by DiffusionPen checkpoints."""

    def __init__(self, module: nn.Module):
        super().__init__()
        self.module = module

    def forward(self, *args, **kwargs):
        return self.module(*args, **kwargs)


@dataclass
class GenerationResult:
    image: Image.Image
    text: str
    device: str
    seed: int


class DiffusionPenEngine:
    def __init__(self, device: str | None = None) -> None:
        self.device = device or self.detect_device()
        self.args = SimpleNamespace(
            device=self.device,
            img_size=(config.IMAGE_HEIGHT, config.IMAGE_WIDTH),
            channels=4,
            emb_dim=320,
            num_heads=4,
            num_res_blocks=1,
            interpolation=False,
            mix_rate=None,
            latent=True,
            color=True,
        )
        self.transform = transforms.Compose(
            [
                transforms.ToTensor(),
                transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5)),
            ]
        )
        self.tokenizer: CanineTokenizer | None = None
        self.text_encoder: nn.Module | None = None
        self.unet: nn.Module | None = None
        self.vae: nn.Module | None = None
        self.noise_scheduler: DDIMScheduler | None = None
        self.style_extractor: nn.Module | None = None

    @staticmethod
    def detect_device() -> str:
        if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            return "mps"
        if torch.cuda.is_available():
            return "cuda:0"
        return "cpu"

    def load(self) -> "DiffusionPenEngine":
        if self.unet is not None:
            return self

        self.tokenizer = CanineTokenizer.from_pretrained("google/canine-c")
        text_encoder = CanineModel.from_pretrained("google/canine-c")
        self.text_encoder = SingleDeviceWrapper(text_encoder).to(self.device).eval()

        unet_core = UNetModel(
            image_size=self.args.img_size,
            in_channels=self.args.channels,
            model_channels=self.args.emb_dim,
            out_channels=self.args.channels,
            num_res_blocks=self.args.num_res_blocks,
            attention_resolutions=(1, 1),
            channel_mult=(1, 1),
            num_heads=self.args.num_heads,
            num_classes=339,
            context_dim=self.args.emb_dim,
            vocab_size=79,
            text_encoder=self.text_encoder,
            args=self.args,
        )
        self.unet = SingleDeviceWrapper(unet_core).to(self.device).eval()

        checkpoint = torch.load(
            config.MODEL_SAVE_PATH / "models" / "ema_ckpt.pt",
            map_location=self.device,
        )
        self.unet.load_state_dict(checkpoint)

        vae_core = AutoencoderKL.from_pretrained(config.STABLE_DIFFUSION_PATH, subfolder="vae")
        self.vae = SingleDeviceWrapper(vae_core).to(self.device).eval()
        self.vae.requires_grad_(False)

        self.noise_scheduler = DDIMScheduler.from_pretrained(
            config.STABLE_DIFFUSION_PATH,
            subfolder="scheduler",
        )

        style_extractor = ImageEncoder(
            model_name="mobilenetv2_100",
            num_classes=0,
            pretrained=True,
            trainable=False,
        )
        state_dict = torch.load(config.STYLE_MODEL_PATH, map_location=self.device)
        filtered_state = {
            key: value
            for key, value in state_dict.items()
            if key in style_extractor.state_dict()
            and style_extractor.state_dict()[key].shape == value.shape
        }
        style_extractor.load_state_dict({**style_extractor.state_dict(), **filtered_state})
        self.style_extractor = style_extractor.to(self.device).eval()
        self.style_extractor.requires_grad_(False)
        return self

    def generate_word(
        self,
        text: str,
        reference_images: Sequence[Image.Image | bytes | str | Path],
        seed: int = config.DEFAULT_SEED,
        steps: int = config.DDIM_STEPS,
    ) -> GenerationResult:
        result = self.generate_words([text], reference_images, seed=seed, steps=steps)[0]
        return result

    def generate_words(
        self,
        texts: Sequence[str],
        reference_images: Sequence[Image.Image | bytes | str | Path],
        seed: int = config.DEFAULT_SEED,
        steps: int = config.DDIM_STEPS,
    ) -> list[GenerationResult]:
        self.load()
        cleaned_texts = [text.strip() for text in texts if text.strip()]
        if not cleaned_texts:
            raise ValueError("Text cannot be empty.")
        long_tokens = [text for text in cleaned_texts if len(text) > config.MAX_WORD_LENGTH]
        if long_tokens:
            raise ValueError(
                f"DiffusionPen word generation works best with {config.MAX_WORD_LENGTH} characters or fewer."
            )

        random.seed(seed)
        torch.manual_seed(seed)

        assert self.tokenizer is not None
        assert self.unet is not None
        assert self.vae is not None
        assert self.noise_scheduler is not None
        assert self.style_extractor is not None

        style_images = build_reference_tensor(reference_images, self.transform, self.device)
        with torch.inference_mode():
            style_features = self.style_extractor(style_images).to(self.device)
            batch_size = len(cleaned_texts)
            style_features = style_features.repeat(batch_size, 1)
            text_features = self.tokenizer(
                list(cleaned_texts),
                padding="max_length",
                truncation=True,
                return_tensors="pt",
                max_length=40,
            ).to(self.device)

            latents = torch.randn(
                (batch_size, 4, config.IMAGE_HEIGHT // 8, config.IMAGE_WIDTH // 8),
                device=self.device,
            )
            self.noise_scheduler.set_timesteps(steps)

            dummy_label = torch.zeros(batch_size, dtype=torch.long, device=self.device)
            for time_step in self.noise_scheduler.timesteps:
                t = torch.full((batch_size,), time_step.item(), device=self.device, dtype=torch.long)
                noisy_residual = self.unet(
                    latents,
                    t,
                    text_features,
                    dummy_label,
                    style_extractor=style_features,
                )
                latents = self.noise_scheduler.step(noisy_residual, time_step, latents).prev_sample

            image = self.vae.module.decode((1 / 0.18215) * latents).sample
            image = (image / 2 + 0.5).clamp(0, 1).cpu()
            pil_images = [transforms.ToPILImage()(single).convert("RGB") for single in image]

        return [
            GenerationResult(image=pil_image, text=text, device=self.device, seed=seed)
            for pil_image, text in zip(pil_images, cleaned_texts)
        ]
