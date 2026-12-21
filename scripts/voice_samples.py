"""Send the same line in several voices to Telegram so you can pick one by ear.

    python scripts/voice_samples.py               # free Kokoro voices
    python scripts/voice_samples.py --chatterbox  # also Chatterbox, an expressive model with an emotion setting
"""
from __future__ import annotations

import argparse
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import soundfile as sf

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from content_agent import approval, tts  # noqa: E402

TEXT = ("Wait. You're still paying for that? Nope! Your phone already does it for free. "
        "Here's the crazy part: almost nobody knows where this setting is. Follow for more!")
OUT = Path("media/voices")

KOKORO = [  # (label, voice, speed)
    ("1 - current voice (am_michael)", "am_michael", 1.08),
    ("2 - am_fenrir", "am_fenrir", 1.12),
    ("3 - am_puck", "am_puck", 1.12),
    ("4 - am_liam", "am_liam", 1.12),
    ("5 - bm_fable (British)", "bm_fable", 1.10),
]


def send(label: str, wav: Path, note: str = "") -> None:
    mp3 = wav.with_suffix(".mp3")
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", str(wav), "-af", "loudnorm=I=-15:TP=-1.5",
                    "-b:a", "160k", str(mp3)], check=True)
    with open(mp3, "rb") as f:
        approval._api("sendAudio", data={"chat_id": approval.secret("TELEGRAM_CHAT_ID"), "title": label,
                                          "caption": f"Voice {label}{note}"}, files={"audio": f})


def chatterbox(reference: Path) -> list[tuple[str, Path, str]]:
    import torch
    from chatterbox.tts import ChatterboxTTS

    torch.set_num_threads(4)
    model = ChatterboxTTS.from_pretrained(device="cpu")
    out = []
    for label, ref, exaggeration, cfg in [
        ("6 - Chatterbox, default voice, energetic", None, 0.7, 0.3),
        ("7 - Chatterbox, default voice, extra hype", None, 1.0, 0.3),
        ("8 - Chatterbox with the am_fenrir voice, energetic", reference, 0.75, 0.3),
    ]:
        start = time.time()
        wav = model.generate(TEXT, audio_prompt_path=str(ref) if ref else None,
                             exaggeration=exaggeration, cfg_weight=cfg)
        audio = wav.squeeze(0).numpy()
        path = OUT / f"cb-{label[0]}.wav"
        sf.write(path, audio, model.sr)
        took, secs = time.time() - start, len(audio) / model.sr
        print(f"{label}: {secs:.1f}s of audio in {took:.0f}s")
        out.append((label, path, f"\n(took {took:.0f}s to make {secs:.0f}s of audio)"))
    return out


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--chatterbox", action="store_true")
    args = p.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    approval.notify("🎙 Voice samples coming: the same line in each voice. Reply with the number you like best.")
    for label, voice, speed in KOKORO:
        path = OUT / f"{voice}.wav"
        sf.write(path, np.asarray(tts.speak(TEXT, voice, speed)), tts.SAMPLE_RATE)
        send(label, path)
    if args.chatterbox:
        try:
            for label, path, note in chatterbox(OUT / "am_fenrir.wav"):
                send(label, path, note)
        except Exception as e:
            print(f"Chatterbox failed: {type(e).__name__}: {e}")
            approval.notify(f"Chatterbox samples failed ({type(e).__name__}); the Kokoro ones above still work.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
