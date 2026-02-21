# Moshi Pre-training Pipeline

A faithful reimplementation of the **Moshi** speech-text foundation model
pre-training pipeline described in:

> **Moshi: a speech-text foundation model for real-time dialogue**
> Kyutai Labs (Alexandre Défossez, Laurent Mazaré, Manu Orsini, Amélie Royer,
> Patrick Pérez, Hervé Jégou, Edouard Grave, Neil Zeghidour), 2024.
> arXiv: 2410.00037

---

## Architecture Overview

```
Input Audio (24 kHz)
      │
      ▼
┌─────────────┐
│  Mimi Codec │  SEANet encoder + Transformer → 8 RVQ codebooks @ 12.5 Hz
└──────┬──────┘
       │ codes: (B, 8, T)
       ▼
┌─────────────────────────────────────────────────────┐
│              Temporal Transformer (7B)               │
│  Input: text_token[t] + audio_cb0[t] (per stream)   │
│  Output: hidden state h[t]                           │
│  Predicts: text[t+1], audio_cb0[t+1]                 │
└──────────────────────────┬──────────────────────────┘
                           │ hidden h[t]
                           ▼
┌─────────────────────────────────────────────────────┐
│              Depth Transformer (~87M)                │
│  Input: h[t], cb0[t], ..., cb6[t]  (within frame)   │
│  Predicts: cb1[t], ..., cb7[t]                       │
└─────────────────────────────────────────────────────┘
```

### Token streams per 80 ms frame:

| Stream    | Tokens        | Delay     |
|-----------|---------------|-----------|
| Text      | 1             | 0 frames  |
| Stream 0  | 8 (RVQ codes) | 1–8 frames|
| Stream 1  | 8 (RVQ codes) | 1–8 frames|

---

## Three-Stage Pre-training

### Stage 1 – Text LM (Helium)

Trains the Temporal Transformer as a standard autoregressive text LM on large
text corpora (~2T tokens). No audio stream is involved.

```bash
torchrun --nproc_per_node=8 scripts/pretrain_stage1_text.py \
    --data_path /data/tokens/ \
    --checkpoint_dir checkpoints/stage1 \
    --total_steps 2000000 \
    --batch_size 32
```

### Stage 2 – Single-Stream Audio-Text

Initialises from Stage 1 weights, adds Moshi's own audio stream with the
inner-monologue text. Trains both Temporal + Depth Transformers.

```bash
torchrun --nproc_per_node=8 scripts/pretrain_stage2_audio.py \
    --manifest /data/speech/train.jsonl \
    --codes_dir /data/mimi_codes/ \
    --helium_checkpoint checkpoints/stage1/step_02000000/model.pt \
    --checkpoint_dir checkpoints/stage2 \
    --total_steps 500000
```

### Stage 3 – Dual-Stream (Full Moshi)

Adds the user's audio stream. Initialises from Stage 2 weights.

```bash
torchrun --nproc_per_node=8 scripts/pretrain_stage3_dual_stream.py \
    --manifest /data/dialogue/train.jsonl \
    --codes_dir_0 /data/mimi_codes/speaker_a/ \
    --codes_dir_1 /data/mimi_codes/speaker_b/ \
    --stage2_checkpoint checkpoints/stage2/step_00500000/model.pt \
    --checkpoint_dir checkpoints/stage3
```

---

## Mimi Codec Training

Train the Mimi audio codec (must be done before Stage 2 & 3):

```bash
python scripts/train_mimi_codec.py \
    --manifest /data/speech/train.jsonl \
    --checkpoint_dir checkpoints/mimi \
    --total_steps 1000000 \
    --use_wavlm
```

Pre-tokenise audio to Mimi codes for fast training:

```bash
python scripts/tokenise_audio.py \
    --manifest /data/speech/train.jsonl \
    --mimi_checkpoint checkpoints/mimi/step_01000000/model.pt \
    --output_dir /data/mimi_codes/
```

---

## Data Manifests

All datasets use JSONL manifests with one entry per line:

**Audio manifest (Stage 2):**
```json
{"audio": "/data/speech/en_000.wav", "text": "hello world", "duration": 3.2}
{"audio": "/data/speech/en_001.flac", "duration": 8.7}
```

**Dialogue manifest (Stage 3):**
```json
{"audio_0": "/data/conv/spk_a_000.wav", "audio_1": "/data/conv/spk_b_000.wav", "duration": 12.0}
```

**Text manifest (Stage 1, binary shards):**
Pre-tokenise with SentencePiece into `.bin` files containing `uint16` token ids.

---

## Installation

```bash
pip install -e ".[all]"
```

Or for minimal installation:
```bash
pip install -e .
pip install torchaudio  # required for audio I/O
```

For WavLM distillation (Mimi training):
```bash
pip install transformers sentencepiece
```

---

## Package Structure

```
moshi_pretrain/
├── moshi_pretrain/
│   ├── models/
│   │   ├── mimi.py                  # Mimi audio codec (SEANet + RVQ)
│   │   ├── temporal_transformer.py  # 7B LM backbone (Helium-style)
│   │   ├── depth_transformer.py     # ~87M per-frame codebook model
│   │   └── moshi_lm.py              # Combined Moshi LM
│   ├── data/
│   │   ├── audio_dataset.py         # Audio loading + segmentation
│   │   ├── text_dataset.py          # Text shard streaming
│   │   └── interleaved_dataset.py   # Joint audio-text dataset
│   ├── losses/
│   │   ├── codec_loss.py            # Mimi training losses
│   │   └── language_model_loss.py   # LM cross-entropy losses
│   ├── training/
│   │   ├── trainer.py               # Main training loop
│   │   ├── distributed.py           # DDP utilities
│   │   └── checkpointing.py         # Save/load checkpoints
│   └── utils/
│       ├── audio_utils.py
│       └── tokenizers.py
├── scripts/
│   ├── train_mimi_codec.py          # Mimi codec training
│   ├── tokenise_audio.py            # Pre-compute Mimi codes
│   ├── pretrain_stage1_text.py      # Stage 1: text LM
│   ├── pretrain_stage2_audio.py     # Stage 2: single stream
│   └── pretrain_stage3_dual_stream.py # Stage 3: dual stream
├── configs/
│   ├── mimi_codec.yaml
│   ├── pretrain_stage1_text.yaml
│   ├── pretrain_stage2_audio.yaml
│   └── pretrain_stage3_dual_stream.yaml
└── tests/
    └── test_models.py
```

---

## Key Design Decisions

| Aspect | Choice | Paper Reference |
|--------|--------|-----------------|
| Frame rate | 12.5 Hz (80 ms) | §3.1 |
| Codebooks | 8 × 2048 | §3.1 |
| First codebook | WavLM distillation | §3.1 |
| Text vocab | 32k SentencePiece | §3 |
| LM backbone | 7B transformer | §3.2 |
| Depth TF | ~87M, 6 layers | §3.2 |
| Delays | text=0, audio=1+i | §3.2 |
| Positional enc. | RoPE (θ=500k) | §3.2 |
| Activation | SwiGLU | §3.2 |
| Attention | GQA (32Q/8KV) | §3.2 |
| Optimizer | AdamW | §B |
| LR schedule | cosine + warmup | §B |

---

## Citation

```bibtex
@misc{moshi2024,
  title   = {Moshi: a speech-text foundation model for real-time dialogue},
  author  = {Alexandre Défossez and Laurent Mazaré and Manu Orsini and
             Amélie Royer and Patrick Pérez and Hervé Jégou and
             Edouard Grave and Neil Zeghidour},
  year    = {2024},
  eprint  = {2410.00037},
  archivePrefix = {arXiv},
}
```
