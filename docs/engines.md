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

## Licences

| | Code | Weights |
|---|---|---|
| ACE-Step 1.5 | MIT | MIT |
| YuE2 | Apache-2.0 | **CC-BY-NC-4.0**: non-commercial; the authors offer commercial licences |
| HeartMuLa | Apache-2.0 | Apache-2.0 |

Batuta's image contains the engines' code. Their weights download from Hugging
Face on first use.

## Pinned versions

Both engines are fetched at a fixed commit (`YUE2_REF`, `HEARTMULA_REF` in the
Dockerfile) and installed from lockfiles in `requirements/`, because neither
upstream commits one.

- `requirements/yue2.txt` was exported from the environment that produced the
  bake-off songs (`uv export --no-dev --extra cuda --no-emit-project --no-hashes`).
- `requirements/heartmula.txt` is resolved from heartlib's `pyproject.toml`:
  `uv pip compile --python-version 3.12 --python-platform x86_64-manylinux_2_28 pyproject.toml`.
  An unlocked install once resolved `datasets 2.14` against `pyarrow 25`, which
  no longer has `PyExtensionType`.
- `requirements/gateway.txt`: FastAPI, uvicorn, httpx.

Both engine environments resolve the same torch, and the Dockerfile installs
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
