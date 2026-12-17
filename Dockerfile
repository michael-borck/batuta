# Batuta: one ACE-Step-compatible music API in front of several engines.
#
# Four Python environments in one image, because the local engines pin
# different numpy and transformers versions, and the gateway needs none:
#
#   /opt/yue2/.venv          YuE2, from requirements/yue2.txt
#   /opt/heartmula/.venv     HeartMuLa, from requirements/heartmula.txt
#   /opt/stable-audio/.venv  Stable Audio 3 (Medium and Small), from
#                            requirements/stable-audio.txt
#   /opt/gateway             FastAPI, uvicorn, httpx, from requirements/gateway.txt
#
# No engine commits a lockfile upstream, so all are locked here. See
# docs/engines.md for how to regenerate them.
#
# Every engine venv resolves torch 2.10.0 for cp312 (Stable Audio's 2.7.1 pin
# is overridden; docs/engines.md). They are installed in one RUN with a shared
# uv cache, so uv hardlinks the identical wheels and the multi-gigabyte torch
# and CUDA libraries are stored once.
#
# Weights are not baked in. They download on first use into the /models
# volume, so a rebuild never downloads them again.

FROM python:3.12-slim-bookworm

LABEL org.opencontainers.image.title="Batuta" \
      org.opencontainers.image.description="One ACE-Step-compatible music API, several song and instrumental engines, one shared GPU" \
      org.opencontainers.image.source="https://github.com/michael-borck/batuta" \
      org.opencontainers.image.licenses="MIT"

COPY --from=ghcr.io/astral-sh/uv:0.11.3 /uv /usr/local/bin/uv

RUN apt-get update \
 && apt-get install -y --no-install-recommends git ffmpeg libsndfile1 curl ca-certificates \
 && rm -rf /var/lib/apt/lists/*

# Pinned by commit, so the image is reproducible.
ARG YUE2_REF=1116bea76032bee5668e5f097294d082fa0b84f0
ARG HEARTMULA_REF=4406d1edaddbc0e0adcc94c1206e49c355be6f75
ARG STABLE_AUDIO_REF=4007b6f2987bcb760626c2b4ae3e3541753984e9

ENV UV_CACHE_DIR=/opt/uv-cache \
    UV_LINK_MODE=hardlink \
    UV_PYTHON_DOWNLOADS=never \
    UV_PYTHON=/usr/local/bin/python3.12

COPY requirements/ /opt/requirements/

RUN set -eux; \
    fetch() { mkdir -p "$1"; git -C "$1" init -q; git -C "$1" remote add origin "$2"; \
              git -C "$1" fetch -q --depth 1 origin "$3"; git -C "$1" checkout -q FETCH_HEAD; \
              rm -rf "$1/.git"; }; \
    fetch /opt/yue2 https://github.com/multimodal-art-projection/YuE.git "$YUE2_REF"; \
    fetch /opt/heartmula https://github.com/HeartMuLa/heartlib.git "$HEARTMULA_REF"; \
    fetch /opt/stable-audio https://github.com/Stability-AI/stable-audio-3.git "$STABLE_AUDIO_REF"; \
    uv venv /opt/yue2/.venv; \
    uv pip sync --python /opt/yue2/.venv /opt/requirements/yue2.txt; \
    uv pip install --python /opt/yue2/.venv --no-deps /opt/yue2; \
    uv venv /opt/heartmula/.venv; \
    uv pip sync --python /opt/heartmula/.venv /opt/requirements/heartmula.txt; \
    uv pip install --python /opt/heartmula/.venv --no-deps /opt/heartmula; \
    uv venv /opt/stable-audio/.venv; \
    uv pip sync --python /opt/stable-audio/.venv /opt/requirements/stable-audio.txt; \
    uv pip install --python /opt/stable-audio/.venv --no-deps /opt/stable-audio; \
    uv venv /opt/gateway; \
    uv pip sync --python /opt/gateway /opt/requirements/gateway.txt; \
    rm -rf /opt/uv-cache; \
    /opt/yue2/.venv/bin/python -c "import yue2.pipeline"; \
    /opt/heartmula/.venv/bin/python -c "import heartlib"; \
    /opt/stable-audio/.venv/bin/python -c "import stable_audio_3"

# A C compiler, because HeartMuLa runs part of its pipeline through
# torch.compile, and Inductor builds its Triton kernels with the system cc.
# Without it a song fails minutes in with "Failed to find C compiler".
RUN apt-get update \
 && apt-get install -y --no-install-recommends gcc libc6-dev \
 && rm -rf /var/lib/apt/lists/*

COPY app/ /app/

# nvidia-smi in the container: Batuta reads free VRAM before it loads an
# engine, because other services may share the card.
#
# Run with `--user $(id -u):$(id -g)` so weights and outputs stay yours. That
# uid has no /etc/passwd entry here, and torch's compile cache asks
# getpass.getuser(), which reads USER and LOGNAME before the password database.
ENV NVIDIA_DRIVER_CAPABILITIES=compute,utility \
    USER=batuta \
    LOGNAME=batuta \
    PYTHONUNBUFFERED=1 \
    HOME=/data/home \
    HF_HOME=/models/hf \
    SONG_MODELS_DIR=/models \
    OUTPUT_DIR=/data/outputs

EXPOSE 8003
CMD ["sh", "-c", "mkdir -p \"$HOME\" && exec /opt/gateway/bin/uvicorn server:app --app-dir /app --host 0.0.0.0 --port ${PORT:-8003}"]
