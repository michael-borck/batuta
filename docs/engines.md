# The engines

## Bake-off (2026-12-17)

Same lyrics and style (indie pop, two verses and two choruses) through each
engine. YuE2 and HeartMuLa ran on a 16 GB RTX 4060 Ti, ACE-Step on an RTX 3090.
Lyrics were checked by transcribing each song with Whisper large-v3
(`eval/lyric_check.py`).

| | **YuE2 3B** | **HeartMuLa 3B** | **ACE-Step 1.5** |
|---|---|---|---|
| Song | 80 s | 76 s | 90 s (as asked) |
| Time | 107 s | 422 s | 23 s warm |
| Peak VRAM | 8.3 GB | 13.2 GB (lazy load) | about 3.5 GB above resident |
| Host RAM | 9.1 GB | 6.6 GB | (its own container) |
| Lyrics recovered | 100 % | 100 % | 72 % (dropped verse 1) |

YuE2's README asks for 24 GB of VRAM. With a 14 GiB budget it peaked at 8.3 GB.

Through Batuta, one short song (one verse, one chorus, seed 42):

| Engine | Song | Wall time | Notes |
|---|---|---|---|
| acestep | 30.0 s | 118 s | Cold: ACE-Step had just loaded its models. Warm is about 20 s. |
| yue2 | 39.4 s | 74 s (57 s generating) | Loaded in 11 s from a warm page cache. |
| heartmula | 30.1 s | 507 s | First run, including torch.compile building kernels. |
| heartmula | 30.1 s | 290 s (245 s generating) | Weights on NVMe. 355 s with them on a spinning disk. |

Swapping YuE2 out for HeartMuLa took 7 s.

## Instrumental bake-off (2026-12-17)

Four prompts (lo-fi hip hop, epic orchestral, acoustic folk guitar, synthwave),
30 s each, seed 42, no retries. Everything but ACE-Step ran on the RTX 4060 Ti.

| | **Stable Audio 3 Medium** | **Stable Audio 3 Small** | **ACE-Step 1.5** | **MusicGen Large** |
|---|---|---|---|---|
| Parameters | 1.4B | 433M | | 3.3B |
| Time per 30 s | 1.0 s (15 s on the first, warming up) | 0.5 s | 21 s (RTX 3090, through Batuta) | 73 s |
| Peak VRAM | 5.1 GB | 1.7 GB | resident in ACE-Step | 7.6 GB (fp16) |
| Load, warm disk | 137 s | 43 s | | 75 s |
| Longest | 380 s | 120 s | 600 s | 30 s |
| Audio | 44.1 kHz stereo | 44.1 kHz stereo | 48 kHz stereo | 32 kHz mono |
| Weights | Stability AI Community License | same | MIT | CC-BY-NC-4.0 |

All four were judged by ear. Both Stable Audio models were added, Medium as
`stable-audio` and Small as `stable-audio-fast` for drafts. ACE-Step stays the
instrumental engine with no licence conditions. MusicGen was left out: slowest,
mono, 30 s at most, and non-commercial.

## Licences

| | Code | Weights |
|---|---|---|
| ACE-Step 1.5 | MIT | MIT |
| YuE2 | Apache-2.0 | **CC-BY-NC-4.0**: non-commercial; the authors offer commercial licences |
| HeartMuLa | Apache-2.0 | Apache-2.0 |
| Stable Audio 3 | MIT | **Stability AI Community License**, with T5Gemma under the Gemma Terms of Use |

Batuta's image contains the engines' code. Their weights download from Hugging
Face on first use.

The Stability AI Community License, in short (read the whole text on the model
card before you rely on it):

- Free for research, non-commercial use, and commercial use by people and
  organisations under US$1M annual revenue. Above that it ends, and an
  enterprise licence is needed.
- Commercial use, which includes offering it through a hosted service or API,
  needs registration at stability.ai/community-license.
- Whoever makes the model, or a product that uses it, available to others must
  give them a copy of the licence, keep the notice "This Stability AI Model is
  licensed under the Stability AI Community License, Copyright © Stability AI
  Ltd. All Rights Reserved", and display "Powered by Stability AI" prominently.
  Batuta returns that line as `attribution` in `/v1/models`.
- Outputs belong to you, but may not be used to train or improve another
  foundation generative model. Stability's Acceptable Use Policy applies.

The repositories are gated: accept the licence on Hugging Face, then set
`HF_TOKEN` for the first download.

## Pinned versions

Every engine is fetched at a fixed commit (`YUE2_REF`, `HEARTMULA_REF`,
`STABLE_AUDIO_REF` in the Dockerfile) and installed from a lockfile in
`requirements/`: YuE2 and HeartMuLa commit none upstream, and Stable Audio's
own lock pins a torch the other engines do not use.

- `requirements/yue2.txt` was exported from the environment that produced the
  bake-off songs (`uv export --no-dev --extra cuda --no-emit-project --no-hashes`).
- `requirements/heartmula.txt` is resolved from heartlib's `pyproject.toml`:
  `uv pip compile --python-version 3.12 --python-platform x86_64-manylinux_2_28 pyproject.toml`.
  An unlocked install once resolved `datasets 2.14` against `pyarrow 25`, which
  no longer has `PyExtensionType`.
- `requirements/stable-audio.txt` is resolved from stable-audio-3's
  `pyproject.toml`, with torch moved to the version the others use:
  `uv pip compile --no-sources --python-version 3.12 --python-platform x86_64-manylinux_2_28 --override override.txt pyproject.toml`,
  where `override.txt` holds `torch==2.10.0` and `torchaudio==2.10.0`.
- `requirements/gateway.txt`: FastAPI, uvicorn, httpx.

All three engine environments resolve the same torch, and the Dockerfile installs
them with one hardlinked uv cache, so the CUDA libraries are stored once.

## Things learned getting them to run

- **Running as your own uid needs `USER` and `LOGNAME`.** torch's compile cache
  calls `getpass.getuser()`, which fails with no passwd entry. The image sets
  both.
- **HeartMuLa needs a C compiler.** Part of it runs through `torch.compile`, and
  Inductor builds Triton kernels with `cc`. Without it a song fails minutes in.
  The image includes gcc.
- **HeartMuLa's `torchaudio.save`** needs torchcodec on torchaudio 2.10. The
  worker routes that one call to soundfile instead.
- **Both libraries print to stdout.** The worker points fd 1 at stderr before
  loading them and keeps a private copy for the protocol, so a stray `print()`
  cannot corrupt it.
- **Stable Audio 3 pins torch 2.7.1; Batuta runs it on 2.10.0,** the torch the
  other engines use, so the image stores one CUDA stack. The same prompts and
  seeds give matching audio on both (sample correlation 0.97 to 0.999).
- **Stable Audio's repositories are gated, and a gated repo refuses even
  Hugging Face's freshness check without a token.** When the weights are cached
  and no `HF_TOKEN` is set, the worker switches the Hub client offline.
- **Bind-mount directories must exist before the first start.** Otherwise Docker
  creates them as root, and Batuta, running as you, cannot write to them.

## Adding an engine

An engine is two pieces:

1. An `Engine` entry in `app/core.py`: label, licence, peak VRAM, and which of
   ACE-Step's fields it honours. That drives `/v1/models`, the refusals and the
   VRAM wait.
2. A class in `app/worker.py` with `__init__` (load) and `generate(job, report)`,
   which writes a file and returns its path. `report(text, fraction)` feeds
   `progress_text`.

Give it its own venv in the Dockerfile and its interpreter in `PYTHONS` in
`app/server.py`. The worker protocol is described at the top of `app/worker.py`.
