"""Chatterbox voice worker. Runs in its own Python environment (it needs different library versions
than the rest of the agent). Reads one JSON request per line on stdin, writes one JSON reply per line.

Request: {"text": "...", "out": "file.wav", "exaggeration": 0.7, "cfg_weight": 0.3, "reference": "ref.wav" or null}
Reply:   {"ok": true, "seconds": 3.2} or {"ok": false, "error": "..."}
"""
import json
import sys

import soundfile as sf
import torch
from chatterbox.tts import ChatterboxTTS

torch.set_num_threads(max(1, torch.get_num_threads()))
model = ChatterboxTTS.from_pretrained(device="cpu")
print(json.dumps({"ready": True, "sr": model.sr}), flush=True)
for line in sys.stdin:
    try:
        r = json.loads(line)
        wav = model.generate(r["text"], audio_prompt_path=r.get("reference"),
                             exaggeration=r.get("exaggeration", 0.5), cfg_weight=r.get("cfg_weight", 0.5))
        audio = wav.squeeze(0).numpy()
        sf.write(r["out"], audio, model.sr)
        print(json.dumps({"ok": True, "seconds": len(audio) / model.sr, "sr": model.sr}), flush=True)
    except Exception as e:  # keep serving; the caller falls back to Kokoro
        print(json.dumps({"ok": False, "error": f"{type(e).__name__}: {e}"}), flush=True)
