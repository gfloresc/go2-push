# Copyright (c) 2026, Gerardo Flores (RAPTOR Lab, TAMIU).
# SPDX-License-Identifier: BSD-3-Clause

"""Narration for the paper video: one WAV per cue of paper_narration.json, with Kokoro-82M (local TTS).

Runs in its own venv (``~/tts/venv``: kokoro, soundfile), not the Isaac Lab one:

.. code-block:: bash

    ~/tts/venv/bin/python scripts/paper_narration.py --out videos/paper/narration
"""

import argparse
import json
import os

import numpy as np
import soundfile as sf
from kokoro import KPipeline

parser = argparse.ArgumentParser()
parser.add_argument("--script", default=os.path.join(os.path.dirname(__file__), "paper_narration.json"))
parser.add_argument("--out", default="videos/paper/narration")
parser.add_argument("--only", default=None, help="Comma-separated cue keys to regenerate.")
args = parser.parse_args()

cfg = json.load(open(args.script))
os.makedirs(args.out, exist_ok=True)
pipe = KPipeline(lang_code="a")  # American English
durations = {}
dur_file = os.path.join(args.out, "durations.json")
if os.path.exists(dur_file):
    durations = json.load(open(dur_file))
keys = args.only.split(",") if args.only else list(cfg["cues"])
for key in keys:
    text = cfg["cues"][key]
    audio = np.concatenate([np.asarray(a) for _, _, a in pipe(text, voice=cfg["voice"], speed=cfg["speed"])])
    sf.write(os.path.join(args.out, f"{key}.wav"), audio, 24000, subtype="PCM_16")
    durations[key] = len(audio) / 24000
    print(f"[TTS] {key}: {durations[key]:.1f} s")
json.dump(durations, open(dur_file, "w"), indent=1)
