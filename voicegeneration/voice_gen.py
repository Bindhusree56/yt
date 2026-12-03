import asyncio
import os
import edge_tts

_VOICE_FALLBACKS = {
    "en-IN-NeerjaNeural": ["en-IN-NeerjaExpressiveNeural", "en-IN-PrabhatNeural"],
    "hi-IN-SwaraNeural": ["hi-IN-MadhurNeural"],
}
_LOCALE_FALLBACKS = {
    "en-IN": ["en-IN-NeerjaExpressiveNeural", "en-IN-PrabhatNeural"],
    "hi-IN": ["hi-IN-MadhurNeural"],
    "en-US": ["en-US-AriaNeural", "en-US-JennyNeural", "en-US-GuyNeural"],
}
_GLOBAL_FALLBACK_VOICES = [
    "en-IN-NeerjaExpressiveNeural",
    "en-US-AriaNeural",
    "en-US-JennyNeural",
    "en-IN-PrabhatNeural",
]


async def _synthesize(text: str, voice: str, output_file: str, rate: str = "+10%") -> None:
    communicator = edge_tts.Communicate(text=text, voice=voice, rate=rate)
    await communicator.save(output_file)


async def generate_audio(text, voice="en-US-AriaNeural", output_file="output.mp3"):
    os.makedirs(os.path.dirname(os.path.abspath(output_file)), exist_ok=True)

    # Build ordered candidate voices: requested voice -> explicit/locale fallbacks -> global fallbacks
    candidates = [voice]
    for fb in _VOICE_FALLBACKS.get(voice, []):
        if fb not in candidates:
            candidates.append(fb)
    locale = "-".join(voice.split("-")[:2]) if isinstance(voice, str) else ""
    for fb in _LOCALE_FALLBACKS.get(locale, []):
        if fb not in candidates:
            candidates.append(fb)
    for fb in _GLOBAL_FALLBACK_VOICES:
        if fb not in candidates:
            candidates.append(fb)

    last_err: Exception | None = None
    for idx, candidate in enumerate(candidates):
        max_attempts = 2 if idx == 0 else 1
        for attempt in range(1, max_attempts + 1):
            try:
                await _synthesize(text=text, voice=candidate, output_file=output_file)
                if idx > 0:
                    print(
                        f"[tts] Warning: voice '{voice}' failed ({last_err}); "
                        f"used fallback voice '{candidate}'."
                    )
                return
            except Exception as e:
                last_err = e
                print(
                    f"[tts] voice '{candidate}' attempt {attempt}/{max_attempts} failed: {e}"
                )
                if attempt < max_attempts:
                    await asyncio.sleep(1.5)

    raise RuntimeError(
        f"TTS generation failed for voice '{voice}' and all fallbacks ({candidates}): {last_err}"
    )


def main():
    prompt_text = "His selfless acts inspired his classmates to also start helping others, creating a ripple effect of kindness in the community."
    selected_voice = "en-IN-PrabhatNeural"
    asyncio.run(generate_audio(text=prompt_text, voice=selected_voice, output_file="generated_speech.mp3"))


if __name__ == "__main__":
    main()
