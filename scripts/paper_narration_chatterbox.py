# Copyright (c) 2026, Gerardo Flores (RAPTOR Lab, TAMIU).
# SPDX-License-Identifier: BSD-3-Clause

"""Narration for the paper video with Chatterbox (Resemble AI, open source): one 24 kHz WAV per cue.

Runs in its own venv (``~/tts/chatterbox``: chatterbox-tts), not the Isaac Lab one. Default voice is the model's
built-in female reference; ``--voice ref.wav`` clones another (a few seconds of clean speech)::

    ~/tts/chatterbox/bin/python scripts/paper_narration_chatterbox.py --out videos/paper/narration_cb
"""

import argparse
import json
import os

import numpy as np
import soundfile as sf
import torch
from chatterbox.tts import ChatterboxTTS

parser = argparse.ArgumentParser()
parser.add_argument("--script", default=os.path.join(os.path.dirname(__file__), "paper_narration.json"))
parser.add_argument("--out", default="videos/paper/narration_cb")
parser.add_argument("--only", default=None, help="Comma-separated cue keys to regenerate.")
parser.add_argument("--voice", default=None, help="Reference WAV to clone; default: built-in voice.")
parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
parser.add_argument("--exaggeration", type=float, default=0.5, help="Expressiveness (0.5 neutral, higher livelier).")
parser.add_argument("--cfg", type=float, default=0.5, help="Pacing / adherence (lower is slower, calmer).")
parser.add_argument("--seed", type=int, default=7)
args = parser.parse_args()

cfg = json.load(open(args.script))
os.makedirs(args.out, exist_ok=True)
model = ChatterboxTTS.from_pretrained(device=args.device)
dur_file = os.path.join(args.out, "durations.json")
durations = json.load(open(dur_file)) if os.path.exists(dur_file) else {}
keys = args.only.split(",") if args.only else list(cfg["cues"])
for key in keys:
    torch.manual_seed(args.seed)
    wav = model.generate(cfg["cues"][key], audio_prompt_path=args.voice, exaggeration=args.exaggeration,
                         cfg_weight=args.cfg)
    a = wav.squeeze(0).cpu().numpy().astype(np.float32)
    if model.sr != 24000:  # paper_video.py mixes at 24 kHz
        import torchaudio.functional as F

        a = F.resample(torch.from_numpy(a), model.sr, 24000).numpy()
    a = np.concatenate([a, np.zeros(int(0.15 * 24000), np.float32)])
    sf.write(os.path.join(args.out, f"{key}.wav"), a, 24000, subtype="PCM_16")
    durations[key] = len(a) / 24000
    print(f"[TTS] {key}: {durations[key]:.1f} s", flush=True)
    json.dump(durations, open(dur_file, "w"), indent=1)
