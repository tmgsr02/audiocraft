"""
Moshi Pre-training Pipeline
============================
A faithful reimplementation of the Moshi speech-text foundation model
pre-training pipeline, as described in:

    "Moshi: a speech-text foundation model for real-time dialogue"
    Kyutai Labs, 2024 (arXiv:2410.00037)

Architecture Overview
---------------------
Moshi consists of three main components:

1. **Mimi** – A streaming neural audio codec operating at 12.5 Hz on 24 kHz
   audio, producing 8 RVQ codebook tokens per frame. The first codebook is
   trained with a WavLM distillation loss so it captures semantic content,
   while subsequent codebooks refine acoustic details.

2. **Temporal Transformer** – A 7B-parameter causal LM (initialised from the
   Helium text LM) that processes a joint sequence of text inner-monologue
   tokens and multi-stream audio tokens across time.

3. **Depth Transformer** – A small (~87 M param) transformer that, at each
   temporal frame, models the conditional dependencies *across* the 8 RVQ
   codebooks of a single audio stream.

Pre-training Stages
-------------------
* **Stage 1** – Text-only pre-training of the Temporal Transformer on large
  text corpora (Helium).
* **Stage 2** – Joint audio-text pre-training on a single audio stream,
  interleaved with text inner-monologue tokens.
* **Stage 3** – Full dual-stream pre-training with both Moshi's audio stream
  and the user's audio stream, plus the inner-monologue text.
"""

__version__ = "0.1.0"
__author__ = "Kyutai Labs (original), reimplementation reference"
