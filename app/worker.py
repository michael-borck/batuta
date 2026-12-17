"""One song engine, loaded once, serving jobs over JSON lines.

Run with the engine's own interpreter, because the engines pin different
numpy and transformers versions and cannot share a venv:

    /opt/yue2/.venv/bin/python worker.py yue2
    /opt/heartmula/.venv/bin/python worker.py heartmula
    /opt/stable-audio/.venv/bin/python worker.py stable-audio
    /opt/stable-audio/.venv/bin/python worker.py stable-audio-fast

Protocol: one JSON object per line. Jobs arrive on stdin. Events leave on the
file descriptor that was stdout at start-up. Before loading anything, fd 1 is
pointed at stderr, because both libraries print progress and diagnostics to
stdout, and a stray print() would otherwise corrupt the protocol stream.

    -> {"id": "...", "style": "...", "lyrics": "...", "duration": 90, "seed": 1, "out": "/x.wav"}
    <- {"event": "ready"}
    <- {"event": "progress", "id": "...", "text": "...", "fraction": 0.4}
    <- {"event": "done", "id": "...", "path": "/x.wav", "seconds": 106.9}
    <- {"event": "error", "id": "...", "error": "..."}

The gateway unloads an engine by ending this process, which is the one way to
be certain every byte of VRAM and pinned host memory comes back.
"""

from __future__ import annotations

import json
import os
import sys
import time
import traceback
from pathlib import Path

# Claim the protocol channel before any library can write to it.
_PROTO = os.fdopen(os.dup(1), "w", buffering=1, encoding="utf-8")
os.dup2(2, 1)
sys.stdout = sys.stderr

MODELS = Path(os.environ.get("SONG_MODELS_DIR", "/models"))


def emit(**event) -> None:
    _PROTO.write(json.dumps(event) + "\n")
    _PROTO.flush()


# ---------------------------------------------------------------------------
# YuE2
# ---------------------------------------------------------------------------


class YuE2:
    def __init__(self) -> None:
        from yue2.pipeline import YuE2Pipeline

        budget = float(os.environ.get("YUE2_BUDGET_GIB", "14"))
        self.pipe = YuE2Pipeline.from_pretrained(
            "m-a-p/YuE2-3B",
            vae="m-a-p/YuE2-Vae",
            device="cuda",
            memory_budget_gib=budget,
            low_vram=os.environ.get("YUE2_LOW_VRAM", "false") == "true",
            # Mirrors the CLI: a smaller decode window under a tight budget.
            vae_core_frames=512 if budget <= 12 else 1024,
            progress=True,
        )

    def generate(self, job: dict, report) -> str:
        kwargs = {"style": job["style"], "lyrics": job["lyrics"], "cot": "full"}
        if job.get("seed") is not None:
            kwargs["seed"] = int(job["seed"])

        def on_progress(stage, done, total):
            if total:
                report(f"{stage} {done}/{total}", done / total)

        result = self.pipe(**kwargs, on_progress=on_progress)
        out = Path(job["out"]).with_suffix(".flac")
        result.save(out)
        return str(out)


# ---------------------------------------------------------------------------
# HeartMuLa
# ---------------------------------------------------------------------------


class HeartMuLa:
    REPOS = {
        ".": "HeartMuLa/HeartMuLaGen",
        "HeartMuLa-oss-3B": "HeartMuLa/HeartMuLa-oss-3B-happy-new-year",
        "HeartCodec-oss": "HeartMuLa/HeartCodec-oss-20260123",
    }

    def __init__(self) -> None:
        import torch
        import torchaudio

        from heartlib import HeartMuLaGenPipeline

        root = MODELS / "heartmula"
        self._ensure_weights(root)

        # torchaudio 2.10's save() needs torchcodec, which needs system ffmpeg
        # libraries at an exact ABI. HeartMuLa only uses it to write the final
        # file, so route that one call to soundfile instead.
        import soundfile as sf

        def _save(path, wav, sample_rate, *args, **kwargs):
            sf.write(str(path), wav.detach().to(torch.float32).cpu().numpy().T, sample_rate)

        torchaudio.save = _save

        self.torch = torch
        self.pipe = HeartMuLaGenPipeline.from_pretrained(
            str(root),
            device={"mula": torch.device("cuda"), "codec": torch.device("cuda")},
            dtype={"mula": torch.bfloat16, "codec": torch.float32},
            version="3B",
            # Loads each module only while it is needed. Measured peak 13.2 GB
            # with this on; without it both stay resident, which a shared 16 GB
            # card cannot afford.
            lazy_load=os.environ.get("HEARTMULA_LAZY_LOAD", "true") == "true",
        )

    @classmethod
    def _ensure_weights(cls, root: Path) -> None:
        if (root / "HeartMuLa-oss-3B").is_dir() and (root / "HeartCodec-oss").is_dir():
            return
        from huggingface_hub import snapshot_download

        for sub, repo in cls.REPOS.items():
            print(f"[heartmula] downloading {repo}", file=sys.stderr)
            snapshot_download(repo, local_dir=str(root / sub))

    def generate(self, job: dict, report) -> str:
        torch = self.torch
        if job.get("seed") is not None:
            torch.manual_seed(int(job["seed"]))
        # Without a duration HeartMuLa's own default (240 s) applies; with one
        # it is a ceiling. The song still ends where the lyrics end.
        max_ms = int(float(job["duration"]) * 1000) if job.get("duration") else 240_000
        out = str(Path(job["out"]).with_suffix(".wav"))
        report("generating", None)
        with torch.no_grad():
            self.pipe(
                {"lyrics": job["lyrics"], "tags": job["style"]},
                max_audio_length_ms=max_ms,
                save_path=out,
            )
        return out


# ---------------------------------------------------------------------------
# Stable Audio 3 (instrumentals)
# ---------------------------------------------------------------------------


class StableAudio:
    """Stable Audio 3 Medium or Small. Instrumental only: the gateway has
    already refused lyrics, so ``job["lyrics"]`` is ignored here."""

    #: Batuta engine name -> (stable_audio_3 model name, Hugging Face repo).
    VARIANTS = {
        "stable-audio": ("medium", "stabilityai/stable-audio-3-medium"),
        "stable-audio-fast": ("small-music", "stabilityai/stable-audio-3-small-music"),
    }

    def __init__(self, engine: str) -> None:
        name, repo = self.VARIANTS[engine]
        # The repos are gated: a first download needs HF_TOKEN from an account
        # that accepted the licence. Once cached, go offline, because a gated
        # repo refuses even the freshness check to a client without a token.
        if self._cached(repo) and not os.environ.get("HF_TOKEN"):
            os.environ["HF_HUB_OFFLINE"] = "1"
        import torch

        from stable_audio_3 import StableAudioModel

        self.torch = torch
        self.model = StableAudioModel.from_pretrained(name)
        self.sample_rate = self.model.model.sample_rate

    @staticmethod
    def _cached(repo: str) -> bool:
        hub = Path(os.environ.get("HF_HOME", Path.home() / ".cache/huggingface")) / "hub"
        snaps = hub / f"models--{repo.replace('/', '--')}" / "snapshots"
        return any(
            (s / "model.safetensors").exists() and (s / "t5gemma-b-b-ul2" / "model.safetensors").exists()
            for s in snaps.glob("*")
        )

    def generate(self, job: dict, report) -> str:
        import soundfile as sf

        torch = self.torch
        report("generating", None)
        seed = int(job["seed"]) if job.get("seed") is not None else -1
        with torch.no_grad():
            audio = self.model.generate(
                prompt=job["style"], duration=float(job.get("duration") or 30), seed=seed
            )
        wav = (audio[0] if audio.dim() == 3 else audio).float().cpu()
        # Peak-normalise to -1 dBFS, as Stability's examples do (to 0 dBFS),
        # leaving headroom for the lossy encode that follows.
        wav = wav / wav.abs().max().clamp(min=1e-6) * 0.891
        out = str(Path(job["out"]).with_suffix(".wav"))
        sf.write(out, wav.T.numpy(), self.sample_rate)
        # Hand the generation's scratch memory back to the card: the weights
        # stay loaded, but other services sharing it get the rest.
        del audio, wav
        torch.cuda.empty_cache()
        return out


ENGINES = {
    "yue2": YuE2,
    "heartmula": HeartMuLa,
    "stable-audio": lambda: StableAudio("stable-audio"),
    "stable-audio-fast": lambda: StableAudio("stable-audio-fast"),
}


def main() -> int:
    name = sys.argv[1]
    started = time.perf_counter()
    try:
        engine = ENGINES[name]()
    except Exception as exc:  # report, then exit: the gateway sees the process end
        traceback.print_exc()
        emit(event="fatal", error=f"{name} failed to load: {exc}")
        return 1
    print(f"[{name}] loaded in {time.perf_counter() - started:.1f}s", file=sys.stderr)
    emit(event="ready")

    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        job = json.loads(line)
        job_id = job.get("id")

        def report(text, fraction=None, _id=job_id):
            emit(event="progress", id=_id, text=text, fraction=fraction)

        t0 = time.perf_counter()
        try:
            Path(job["out"]).parent.mkdir(parents=True, exist_ok=True)
            path = engine.generate(job, report)
            emit(event="done", id=job_id, path=path, seconds=round(time.perf_counter() - t0, 1))
        except Exception as exc:
            traceback.print_exc()
            emit(event="error", id=job_id, error=f"{type(exc).__name__}: {exc}")
            # A CUDA error can leave the context unusable; let the gateway
            # start a fresh process rather than fail every later job.
            if "CUDA" in str(exc) or "cuda" in type(exc).__name__.lower():
                return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
