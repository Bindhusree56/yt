"""
Image generation with dual-tier fast Hugging Face Spaces:
  1. Primary: black-forest-labs/FLUX.1-schnell (super fast FLUX 1024x1024, ~3s)
  2. Fallback: AP123/SDXL-Lightning (fast 4-step SDXL 1024x1024, ~4s)

Includes automatic ZeroGPU quota recovery: if an HF token hits its daily quota,
it automatically falls back to anonymous client requests so generation never blocks.
"""

import os
import time
from dotenv import load_dotenv

load_dotenv()

_PRIMARY_SPACE = os.getenv("IMAGE_GEN_SPACE", "black-forest-labs/FLUX.1-schnell")
_FALLBACK_SPACE = "AP123/SDXL-Lightning"


def _generate_with_flux(prompt: str, seed: int = 0, randomize_seed: bool = True, space_name: str = _PRIMARY_SPACE, use_token: bool = True) -> str:
    from gradio_client import Client
    hf_token = os.getenv("HF_TOKEN") if use_token else None
    client = Client(space_name, hf_token=hf_token)
    result = client.predict(
        prompt=prompt,
        seed=int(seed),
        randomize_seed=bool(randomize_seed),
        width=1024,
        height=1024,
        num_inference_steps=4,
        api_name="/infer",
    )
    if isinstance(result, (tuple, list)):
        img_info = result[0]
    else:
        img_info = result

    if isinstance(img_info, dict) and "path" in img_info:
        return img_info["path"]
    elif isinstance(img_info, str):
        return img_info
    else:
        raise ValueError(f"Unexpected result format from FLUX Space: {type(img_info)}: {img_info}")


def _generate_with_sdxl_lightning(prompt: str, space_name: str = _FALLBACK_SPACE, use_token: bool = True) -> str:
    from gradio_client import Client
    hf_token = os.getenv("HF_TOKEN") if use_token else None
    client = Client(space_name, hf_token=hf_token)
    result = client.predict(
        prompt,
        "4-Step",
        api_name="/generate_image",
    )
    if isinstance(result, dict) and "path" in result:
        return result["path"]
    elif isinstance(result, str):
        return result
    else:
        raise ValueError(f"Unexpected result format from SDXL-Lightning: {type(result)}: {result}")


def generate_image_from_prompt(
    prompt: str,
    seed: int = 0,
    randomize_seed: bool = True,
    save_path: str = "generated_image.png",
    space_name: str = None,
    max_retries: int = 2,
    retry_wait: float = 3.0,
    **_kwargs,
) -> int:
    """
    Generate an image using FLUX.1-schnell or SDXL-Lightning.
    Gracefully handles ZeroGPU quota limits by retrying anonymously if needed.
    """
    from PIL import Image

    primary = space_name or _PRIMARY_SPACE
    os.makedirs(os.path.dirname(os.path.abspath(save_path)), exist_ok=True)

    # 1. Primary with token, then anonymous if ZeroGPU quota exceeded
    for use_token in [True, False]:
        token_label = "with HF_TOKEN" if use_token else "anonymous (ZeroGPU bypass)"
        try:
            print(f"[image_gen] Trying {primary} ({token_label})...")
            temp_path = _generate_with_flux(prompt=prompt, seed=seed, randomize_seed=randomize_seed, space_name=primary, use_token=use_token)
            Image.open(temp_path).save(save_path)
            print(f"[image_gen] Saved to {save_path} via {primary}")
            return seed
        except Exception as e:
            err_msg = str(e)
            print(f"[image_gen] {primary} ({token_label}) failed: {err_msg[:120]}")
            if "ZeroGPU" not in err_msg and "quota" not in err_msg.lower() and use_token:
                # If it's a general network glitch, retry once with sleep
                time.sleep(retry_wait)

    # 2. Fallback to SDXL-Lightning with token, then anonymous
    print(f"[image_gen] Falling back to {_FALLBACK_SPACE}...")
    last_err = None
    for use_token in [True, False]:
        token_label = "with HF_TOKEN" if use_token else "anonymous"
        try:
            print(f"[image_gen] Trying {_FALLBACK_SPACE} ({token_label})...")
            temp_path = _generate_with_sdxl_lightning(prompt=prompt, space_name=_FALLBACK_SPACE, use_token=use_token)
            Image.open(temp_path).save(save_path)
            print(f"[image_gen] Saved to {save_path} via {_FALLBACK_SPACE}")
            return seed
        except Exception as e:
            last_err = e
            print(f"[image_gen] {_FALLBACK_SPACE} ({token_label}) failed: {e}")
            time.sleep(retry_wait)

    raise RuntimeError(
        f"[image_gen] Both primary ({primary}) and fallback ({_FALLBACK_SPACE}) failed. Last error: {last_err}"
    )


if __name__ == "__main__":
    generate_image_from_prompt(
        "A cute puppy playing in a meadow with flowers, cinematic sunlight",
        save_path="/tmp/test_direct.png",
    )
    print("Done generating direct test.")
