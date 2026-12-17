"""A stand-in engine that speaks worker.py's protocol, for server tests.

Writes one second of silence per job, so the server's queue, task table,
result shapes and audio serving run for real without a GPU.
"""

import json
import sys
import wave
from pathlib import Path

print(json.dumps({"event": "ready"}), flush=True)
for line in sys.stdin:
    job = json.loads(line)
    if "fail" in job["style"]:
        print(json.dumps({"event": "error", "id": job["id"], "error": "engine said no"}), flush=True)
        continue
    print(json.dumps({"event": "progress", "id": job["id"], "text": "nar 1/2", "fraction": 0.5}), flush=True)
    out = Path(job["out"]).with_suffix(".wav")
    out.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(out), "wb") as w:
        w.setnchannels(1); w.setsampwidth(2); w.setframerate(8000)
        w.writeframes(b"\0\0" * 8000)
    print(json.dumps({"event": "done", "id": job["id"], "path": str(out), "seconds": 0.1}), flush=True)
