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
    """Generate an image from a text prompt using Qwen/Qwen-Image (fal-ai provider) and save it.

    Args:
        prompt: text prompt
        save_path: absolute or relative path to save PNG
    Returns:
        The save_path
    """
    os.makedirs(os.path.dirname(save_path) or ".", exist_ok=True)
    client = _get_client()
    image = client.text_to_image(prompt, model="Qwen/Qwen-Image")
    image.save(save_path)
    return save_path
