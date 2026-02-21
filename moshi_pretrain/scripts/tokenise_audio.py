#!/usr/bin/env python3
"""
Pre-tokenise Audio to Mimi Codes
==================================
Converts a collection of audio files to Mimi RVQ codes stored as .npy arrays.
Running this offline speeds up Stage 2 & 3 training by avoiding on-the-fly
codec inference during the training loop.

Usage:
    python scripts/tokenise_audio.py \
        --manifest /data/speech/train.jsonl \
        --mimi_checkpoint checkpoints/mimi/step_01000000/model.pt \
        --output_dir /data/mimi_codes/ \
        --batch_size 32
"""

import argparse
import json
import logging
import os
import sys
from pathlib import Path

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import numpy as np
import torch
import torchaudio
import torchaudio.functional as TAF

from moshi_pretrain.models.mimi import MimiCodec, MimiConfig

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("tokenise_audio")


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--manifest", required=True, help="JSONL manifest")
    p.add_argument("--mimi_checkpoint", required=True, help="Mimi model.pt")
    p.add_argument("--output_dir", required=True, help="Directory for .npy codes")
    p.add_argument("--n_codebooks", type=int, default=8)
    p.add_argument("--batch_size", type=int, default=8)
    p.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    return p.parse_args()


def load_model(checkpoint_path: str, n_codebooks: int, device: str) -> MimiCodec:
    cfg = MimiConfig(n_codebooks=n_codebooks)
    model = MimiCodec(cfg).to(device).eval()
    state = torch.load(checkpoint_path, map_location=device)
    state_dict = state.get("model", state)
    model.load_state_dict(state_dict, strict=False)
    return model


def main():
    args = parse_args()
    device = torch.device(args.device)

    # Load model
    model = load_model(args.mimi_checkpoint, args.n_codebooks, args.device)
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # Read manifest
    entries = []
    with open(args.manifest) as f:
        for line in f:
            line = line.strip()
            if line:
                obj = json.loads(line)
                audio_path = obj.get("audio_0", obj.get("audio", ""))
                if audio_path:
                    entries.append(audio_path)
                if "audio_1" in obj:
                    entries.append(obj["audio_1"])

    entries = list(set(entries))
    logger.info(f"Processing {len(entries)} audio files...")

    for i, audio_path in enumerate(entries):
        out_path = out_dir / (Path(audio_path).stem + ".npy")
        if out_path.exists():
            continue

        try:
            wav, sr = torchaudio.load(audio_path)
            if sr != 24_000:
                wav = TAF.resample(wav, sr, 24_000)
            if wav.shape[0] > 1:
                wav = wav.mean(0, keepdim=True)

            wav = wav.unsqueeze(0).to(device)   # (1, 1, L)
            with torch.no_grad():
                codes = model.encode(wav, n_quantizers=args.n_codebooks)
            codes = codes.squeeze(0).cpu().numpy()   # (n_q, T)
            np.save(str(out_path), codes)

        except Exception as e:
            logger.warning(f"Failed to process {audio_path}: {e}")
            continue

        if (i + 1) % 100 == 0:
            logger.info(f"  {i + 1}/{len(entries)} files processed")

    logger.info("Done.")


if __name__ == "__main__":
    main()
