import os
import time
import shutil
from gradio_client import Client, handle_file
from dotenv import load_dotenv

load_dotenv()

_PRIMARY_SPACE = os.getenv("VIDEO_GEN_SPACE", "zerogpu-aoti/wan2-2-fp8da-aoti-faster")
_FALLBACK_SPACE = os.getenv("VIDEO_GEN_FALLBACK_SPACE", "linoyts/wan2-2-i2v-rCM")


def _extract_video_path(result) -> str:
    """Extract local video filepath from Gradio predict output (str or dict)."""
    if isinstance(result, str) and result:
        return result
    if isinstance(result, dict):
        for key in ("video", "path"):
            val = result.get(key)
            if isinstance(val, str) and val:
                return val
            if isinstance(val, dict) and isinstance(val.get("path"), str):
                return val["path"]
    raise ValueError(f"Unexpected return format from Space: {result!r}")


def _call_video_space(
    space_name: str,
    hf_token: str | None,
    image_path: str,
    prompt: str,
    steps: int,
    duration_seconds: float | None,
    negative_prompt: str | None,
    guidance_scale: float,
    guidance_scale_2: float,
    seed: int,
    randomize_seed: bool,
    api_name: str,
) -> tuple[str, int]:
    client = Client(space_name, hf_token=hf_token)
    inputs = {
        "input_image": handle_file(image_path),
        "prompt": prompt,
        "steps": steps,
        "randomize_seed": randomize_seed,
        "seed": seed,
        "guidance_scale": guidance_scale,
        "guidance_scale_2": guidance_scale_2,
    }
    if duration_seconds is not None:
        inputs["duration_seconds"] = duration_seconds
    if negative_prompt is not None:
        inputs["negative_prompt"] = negative_prompt

    res = client.predict(**inputs, api_name=api_name)
    if isinstance(res, (tuple, list)) and len(res) >= 2:
        result, used_seed = res[0], res[1]
    else:
        result, used_seed = res, seed

    remote_video_path = _extract_video_path(result)
    seed_int = int(used_seed) if isinstance(used_seed, (int, float)) else seed
    print(f"[image_to_video] Received video from {space_name}: {remote_video_path}, seed: {seed_int}")

    output_filename = f"generated_{seed_int}.mp4"
    shutil.copy(remote_video_path, output_filename)
    print(f"[image_to_video] Saved as: {output_filename}")
    return output_filename, seed_int


def generate_video_from_image(
    image_path: str,
    prompt: str,
    steps: int = 4,
    duration_seconds: float = None,
    negative_prompt: str = None,
    guidance_scale: float = 1.0,
    guidance_scale_2: float = 1.0,
    seed: int = 42,
    randomize_seed: bool = True,
    space_name: str = None,
    api_name: str = "/generate_video",
    max_retries: int = 2,
    retry_wait: float = 5.0,
) -> tuple:
    """
    Calls a Wan 2.2 I2V Space's generate_video endpoint and downloads the resulting video.
    Tries primary Space (with token, then anonymous if ZeroGPU quota hit) and falls back
    to _FALLBACK_SPACE if primary fails or is unavailable.
    Returns (local_video_path, seed_used).
    """
    hf_token_video = os.getenv("HF_TOKEN_VIDEO") or os.getenv("HF_TOKEN")
    if not hf_token_video:
        raise EnvironmentError(
            "HF_TOKEN_VIDEO (or HF_TOKEN) is not set. Add it to your .env file. "
            "Required for Hugging Face Space image-to-video generation."
        )

    primary = space_name or _PRIMARY_SPACE
    spaces_to_try = [primary]
    if not space_name and _FALLBACK_SPACE and _FALLBACK_SPACE != primary:
        spaces_to_try.append(_FALLBACK_SPACE)

    last_err: Exception = RuntimeError("No attempts made")
    for sp in spaces_to_try:
        for attempt in range(1, max_retries + 1):
            for use_token in (True, False):
                if not use_token:
                    # Only fall back to anonymous if the authenticated attempt hit ZeroGPU quota
                    if "ZeroGPU" not in str(last_err) and "quota" not in str(last_err).lower():
                        break
                    print(f"[image_to_video] Retrying {sp} anonymously after ZeroGPU quota limit...")
                try:
                    return _call_video_space(
                        space_name=sp,
                        hf_token=hf_token_video if use_token else None,
                        image_path=image_path,
                        prompt=prompt,
                        steps=steps,
                        duration_seconds=duration_seconds,
                        negative_prompt=negative_prompt,
                        guidance_scale=guidance_scale,
                        guidance_scale_2=guidance_scale_2,
                        seed=seed,
                        randomize_seed=randomize_seed,
                        api_name=api_name,
                    )
                except Exception as e:
                    last_err = e
                    err_str = str(e)
                    print(f"[image_to_video] {sp} attempt {attempt}/{max_retries} (auth={use_token}) failed: {err_str[:200]}")
                    # Don't waste retries on missing/404 Space
                    if "404" in err_str or "Repository Not Found" in err_str:
                        break
            if "404" in str(last_err) or "Repository Not Found" in str(last_err):
                break
            if attempt < max_retries:
                time.sleep(retry_wait)

    raise RuntimeError(
        f"[image_to_video] Video generation failed across Spaces {spaces_to_try}. "
        f"Last error: {last_err}"
    )


if __name__ == "__main__":
    img_path = "generated_image.png"
    prompt_text = (
        "From a low-angle, the lion is seen lunging forward in pursuit, its body low to the ground, "
        "as the bear's legs blur while running through the dense underbrush with trees framing the scene, "
        "in a cinematic naturalistic illustration style with a cohesive color palette, "
        "soft rim lighting, and volumetric atmosphere."
    )
    video_path, video_seed = generate_video_from_image(
        image_path=img_path,
        prompt=prompt_text,
        steps=6,
        duration_seconds=3.5,
        guidance_scale=1.2,
        seed=100,
        randomize_seed=False,
    )
    print(f"Done! Video available at: {video_path}")
