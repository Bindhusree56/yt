"""Shared utility functions used across the AI Story Video Generator pipeline."""

import os
import time
import asyncio
from typing import Optional
from contextlib import contextmanager


@contextmanager
def pushd(new_dir: str):
    """Context manager for temporarily changing the current working directory."""
    old = os.getcwd()
    os.makedirs(new_dir, exist_ok=True)
    os.chdir(new_dir)
    try:
        yield
    finally:
        os.chdir(old)


def run_tts(text: str, voice: str, out_path: str) -> None:
    """Generate audio from text using Edge TTS (synchronous wrapper)."""
    from voicegeneration.voice_gen import generate_audio as tts_generate_audio
    asyncio.run(tts_generate_audio(text=text, voice=voice, output_file=out_path))


def generate_image_with_fallback(prompt: str, save_path: str) -> None:
    """Generate an image with automatic two-tier fallback.

    Delegates entirely to image_gen.generate_image_from_prompt.
    Raises RuntimeError if all attempts fail.
    """
    from images.image_gen import generate_image_from_prompt
    generate_image_from_prompt(prompt=prompt, save_path=save_path)


def generate_video_with_retries(
    image_path: str, prompt: str, duration_seconds: float, label: str = "video"
) -> str:
    """Generate a video from an image with automatic retries and backoff.

    Uses environment variables for configuration:
        VIDEO_GEN_WAIT_SECONDS: Seconds to wait between failed attempts (default: 5)
        VIDEO_GEN_MAX_RETRIES: Maximum number of outer retry attempts (default: 1)
    """
    from images.image_to_video import generate_video_from_image

    wait_s = float(os.getenv("VIDEO_GEN_WAIT_SECONDS", "5"))
    max_retries = int(os.getenv("VIDEO_GEN_MAX_RETRIES", "1"))
    attempt = 0
    last_err: Optional[Exception] = None

    while attempt <= max_retries:
        if attempt > 0 and wait_s > 0:
            print(
                f"Waiting {wait_s:.1f}s before retrying {label} (attempt {attempt+1}/{max_retries+1})..."
            )
            time.sleep(wait_s)
        try:
            name, _meta = generate_video_from_image(
                image_path=image_path,
                prompt=prompt,
                duration_seconds=duration_seconds,
                max_retries=1,
            )
            return name
        except Exception as e:
            last_err = e
            attempt += 1
            if attempt <= max_retries:
                print(
                    f"{label} generation failed (attempt {attempt}/{max_retries+1}): {e}. Retrying..."
                )

    raise RuntimeError(
        f"{label} generation failed after {attempt} attempts: {last_err}"
    )
