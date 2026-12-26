"""Send the same line in several voices to Telegram so you can pick one by ear.

    python scripts/voice_samples.py               # free Kokoro voices
    python scripts/voice_samples.py --voxcpm      # our cast in a small scene, spoken by VoxCPM2
    python scripts/voice_samples.py --qwen        # the same scene, spoken by Qwen3-TTS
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


# A small scene in the voices of our cast: made-up voices, described in words, never a copy of a real person's.
CAST = {"boss": "A gruff man around sixty, deep voice, impatient", "guy": "A dry, tired young man around twenty-five, relaxed American voice",
        "customer": "A loud, high-strung man around forty, fast American voice"}
SCENE = [("customer", "panicking, almost shouting", "I was charged fifteen dollars for a FREE trial!"),
         ("guy", "deadpan, bored", "Sir. Did you cancel it?"),
         ("customer", "offended, voice cracking", "I set a reminder! The reminder app wanted ten dollars!"),
         ("guy", "flat, slowly", "So you paid ten dollars to not pay fifteen."),
         ("boss", "whispering, impressed", "Hire him.")]


def voxcpm() -> list[tuple[str, Path, str]]:
    """VoxCPM2 (Apache-2.0): takes a description of the voice and how to say it. Slow without a graphics card, so we time it."""
    import torch
    from voxcpm import VoxCPM

    torch.set_num_threads(4)
    start = time.time()
    model = VoxCPM.from_pretrained("openbmb/VoxCPM2", load_denoiser=False)
    rate = model.tts_model.sample_rate
    print(f"VoxCPM2 loaded in {time.time() - start:.0f}s", flush=True)
    refs = {}
    for who, voice in CAST.items():
        refs[who] = OUT / f"vox-{who}.wav"
        sf.write(refs[who], model.generate(text=f"({voice})Okay, listen. I'm only going to say this one more time.", cfg_value=2.0, inference_timesteps=10), rate)
        print(f"{who} has a voice after {time.time() - start:.0f}s", flush=True)
    start, scene = time.time(), []
    for who, how, line in SCENE:
        audio = model.generate(text=f"({how}){line}", reference_wav_path=str(refs[who]), cfg_value=2.0, inference_timesteps=10)
        scene += [np.asarray(audio, dtype=np.float32), np.zeros(int(rate * 0.2), dtype=np.float32)]
        print(f"{who}: {len(audio) / rate:.1f}s of speech, {time.time() - start:.0f}s of work so far", flush=True)
    path = OUT / "voxcpm.wav"
    sf.write(path, np.concatenate(scene), rate)
    secs = sum(map(len, scene)) / rate
    return [("9 - VoxCPM2, our cast", path, f" ({secs:.0f}s of speech took {time.time() - start:.0f}s)")]


def qwen() -> list[tuple[str, Path, str]]:
    """Qwen3-TTS (Apache-2.0): voices that are always the same person, and still take a direction for every line."""
    import torch
    from qwen_tts import Qwen3TTSModel

    torch.set_num_threads(4)
    start = time.time()
    model = Qwen3TTSModel.from_pretrained("Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice", device_map="cpu", dtype=torch.float32)
    print(f"Qwen3-TTS loaded in {time.time() - start:.0f}s", flush=True)
    who_is = {"boss": "Uncle_Fu", "guy": "Aiden", "customer": "Ryan"}
    start, scene, rate = time.time(), [], 24000
    for who, how, line in SCENE:
        wavs, rate = model.generate_custom_voice(text=line, language="English", speaker=who_is[who], instruct=how)
        scene += [np.asarray(wavs[0], dtype=np.float32), np.zeros(int(rate * 0.2), dtype=np.float32)]
        print(f"{who}: {len(wavs[0]) / rate:.1f}s of speech, {time.time() - start:.0f}s of work so far", flush=True)
    path = OUT / "qwen.wav"
    sf.write(path, np.concatenate(scene), rate)
    secs = sum(map(len, scene)) / rate
    return [("10 - Qwen3-TTS, our cast", path, f" ({secs:.0f}s of speech took {time.time() - start:.0f}s)")]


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
    p.add_argument("--voxcpm", action="store_true", help="only our cast in a small scene, spoken by VoxCPM2")
    p.add_argument("--qwen", action="store_true", help="the same scene, spoken by Qwen3-TTS")
    args = p.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    if args.voxcpm or args.qwen:
        for label, path, note in qwen() if args.qwen else voxcpm():
            send(label, path, note)
        return 0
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
