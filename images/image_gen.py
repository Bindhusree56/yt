"""
Image generation with multi-tier free providers:
  1. Primary:  black-forest-labs/FLUX.1-schnell HF Space (1024x1024, ~3s, uses ZeroGPU quota)
  2. Fallback: AP123/SDXL-Lightning HF Space (1024x1024, ~4s, uses ZeroGPU quota)
  3. Fallback: AI Horde (aihorde.net) — completely free community GPU network,
               no ZeroGPU quota, works anonymously (apikey="0000000000") or with AI_HORDE_API_KEY.

Set IMAGE_PROVIDER=aihorde in .env to skip HF Spaces and use AI Horde directly.
"""

import io
import os
import time
import requests
from dotenv import load_dotenv

load_dotenv()

_PRIMARY_SPACE = os.getenv("IMAGE_GEN_SPACE", "black-forest-labs/FLUX.1-schnell")
_FALLBACK_SPACE = "AP123/SDXL-Lightning"
_AI_HORDE_API = "https://aihorde.net/api/v2"


def _generate_with_flux(
    prompt: str,
    seed: int = 0,
    randomize_seed: bool = True,
    space_name: str = _PRIMARY_SPACE,
    use_token: bool = True,
) -> str:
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
    img_info = result[0] if isinstance(result, (tuple, list)) else result
    if isinstance(img_info, dict) and "path" in img_info:
        return img_info["path"]
    if isinstance(img_info, str):
        return img_info
    raise ValueError(f"Unexpected result format from FLUX Space: {type(img_info)}: {img_info}")


def _generate_with_sdxl_lightning(
    prompt: str,
    space_name: str = _FALLBACK_SPACE,
    use_token: bool = True,
) -> str:
    from gradio_client import Client

    hf_token = os.getenv("HF_TOKEN") if use_token else None
    client = Client(space_name, hf_token=hf_token)
    result = client.predict(prompt, "4-Step", api_name="/generate_image")
    if isinstance(result, dict) and "path" in result:
        return result["path"]
    if isinstance(result, str):
        return result
    raise ValueError(f"Unexpected result format from SDXL-Lightning: {type(result)}: {result}")


def _generate_with_aihorde(prompt: str, timeout_s: int = 120) -> bytes:
    """Generate an image via AI Horde (free, no ZeroGPU quota) and return image bytes."""
    api_key = os.getenv("AI_HORDE_API_KEY", "").strip() or "0000000000"
    headers = {
        "apikey": api_key,
        "Client-Agent": "ai-story-video-generator:1.0",
    }
    # Anonymous key "0000000000" allows up to 576x576 without kudos; output is upscaled cleanly to 1024x1024.
    payload = {
        "prompt": prompt,
        "params": {
            "width": 576,
            "height": 576,
            "steps": 20,
            "n": 1,
        },
        "nsfw": False,
        "r2": True,
    }
    resp = requests.post(
        f"{_AI_HORDE_API}/generate/async",
        headers=headers,
        json=payload,
        timeout=20,
    )
    if resp.status_code != 202:
        raise RuntimeError(f"AI Horde submit failed ({resp.status_code}): {resp.text[:300]}")

    job_id = resp.json()["id"]
    deadline = time.time() + timeout_s
    while time.time() < deadline:
        time.sleep(2.5)
        chk = requests.get(f"{_AI_HORDE_API}/generate/check/{job_id}", timeout=15).json()
        if chk.get("faulted"):
            raise RuntimeError("AI Horde generation job faulted.")
        if chk.get("done"):
            status = requests.get(f"{_AI_HORDE_API}/generate/status/{job_id}", timeout=20).json()
            gens = status.get("generations") or []
            if not gens:
                raise RuntimeError("AI Horde returned no generations.")
            img_ref = gens[0].get("img", "")
            if img_ref.startswith("http"):
                dl = requests.get(img_ref, timeout=30)
                dl.raise_for_status()
                return dl.content
            import base64
            return base64.b64decode(img_ref)

    raise TimeoutError(f"AI Horde job {job_id} timed out after {timeout_s}s.")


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
    Generate an image using FLUX.1-schnell, SDXL-Lightning, or AI Horde (free fallback).
    Saves to save_path and returns the seed.
    """
    from PIL import Image

    provider = os.getenv("IMAGE_PROVIDER", "auto").strip().lower()
    primary = space_name or _PRIMARY_SPACE
    os.makedirs(os.path.dirname(os.path.abspath(save_path)), exist_ok=True)
    last_err: Exception | None = None

    if provider != "aihorde":
        hf_token = os.getenv("HF_TOKEN")
        # 1. Primary with token, then anonymous if ZeroGPU quota exceeded
        token_modes = [True, False] if hf_token else [False]
        for use_token in token_modes:
            token_label = "with HF_TOKEN" if use_token else "anonymous"
            try:
                print(f"[image_gen] Trying {primary} ({token_label})...")
                temp_path = _generate_with_flux(
                    prompt=prompt,
                    seed=seed,
                    randomize_seed=randomize_seed,
                    space_name=primary,
                    use_token=use_token,
                )
                Image.open(temp_path).save(save_path)
                print(f"[image_gen] Saved to {save_path} via {primary}")
                return seed
            except Exception as e:
                last_err = e
                err_msg = str(e)
                print(f"[image_gen] {primary} ({token_label}) failed: {err_msg[:120]}")
                if "ZeroGPU" not in err_msg and "quota" not in err_msg.lower() and use_token:
                    time.sleep(retry_wait)

        # 2. Fallback to SDXL-Lightning with token, then anonymous
        print(f"[image_gen] Falling back to {_FALLBACK_SPACE}...")
        for use_token in token_modes:
            token_label = "with HF_TOKEN" if use_token else "anonymous"
            try:
                print(f"[image_gen] Trying {_FALLBACK_SPACE} ({token_label})...")
                temp_path = _generate_with_sdxl_lightning(
                    prompt=prompt,
                    space_name=_FALLBACK_SPACE,
                    use_token=use_token,
                )
                Image.open(temp_path).save(save_path)
                print(f"[image_gen] Saved to {save_path} via {_FALLBACK_SPACE}")
                return seed
            except Exception as e:
                last_err = e
                print(f"[image_gen] {_FALLBACK_SPACE} ({token_label}) failed: {e}")

    # 3. Free non-ZeroGPU fallback: AI Horde (aihorde.net)
    try:
        print("[image_gen] Using AI Horde (free, no ZeroGPU quota)...")
        img_bytes = _generate_with_aihorde(prompt=prompt)
        img = Image.open(io.BytesIO(img_bytes)).convert("RGB")
        if img.size != (1024, 1024):
            img = img.resize((1024, 1024), Image.LANCZOS)
        img.save(save_path)
        print(f"[image_gen] Saved to {save_path} via AI Horde")
        return seed
    except Exception as e:
        last_err = e
        print(f"[image_gen] AI Horde failed: {e}")

    raise RuntimeError(
        f"[image_gen] All free image providers failed ({primary}, {_FALLBACK_SPACE}, AI Horde). "
        f"Last error: {last_err}"
    )


if __name__ == "__main__":
    generate_image_from_prompt(
        "A cute puppy playing in a meadow with flowers, cinematic sunlight",
        save_path="/tmp/test_direct.png",
    )
    print("Done generating direct test.")
