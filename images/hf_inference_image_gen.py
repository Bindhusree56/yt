"""
HF image generation via hysts/SDXL Space.
Used as the primary path in generate_image_with_fallback (utils/common.py).

The HF Inference API (api-inference.huggingface.co) requires paid credits
for image generation on this account, so we use the free SDXL Space instead.
"""

import os
from dotenv import load_dotenv

load_dotenv()


def generate_and_save_image(prompt: str, save_path: str) -> str:
    """Generate an image using the SDXL Space and save it to save_path.

    Args:
        prompt: text prompt
        save_path: path to save the PNG/WebP
    Returns:
        save_path
    """
    from images.image_gen import generate_image_from_prompt
    generate_image_from_prompt(prompt=prompt, save_path=save_path)
    return save_path
