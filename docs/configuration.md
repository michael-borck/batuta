# Configuration

Batuta reads everything from the environment when it starts.

## Engines and ACE-Step

| Variable | Default | |
|---|---|---|
| `ACESTEP_URL` | none | An ACE-Step 1.5 API server, such as `http://ace-step:8002`. Requests for `acestep`, and every route Batuta does not implement, go there. Unset: no ACE-Step, and those routes answer 404. |
| `ENGINES` | `acestep,yue2,heartmula,stable-audio,stable-audio-fast` (without `acestep` if `ACESTEP_URL` is unset) | Engines to offer, comma-separated. Batuta refuses to start with `acestep` listed and no `ACESTEP_URL`. |
| `DEFAULT_ENGINE` | `acestep`, or `yue2` without ACE-Step | The engine for requests with no `model`. Must be in `ENGINES`. Keeping `acestep` means existing ACE-Step clients behave exactly as before. |
| `API_KEY` | none | When set, every route except `/health` needs `Authorization: Bearer <key>`, or HTTP Basic with the key as the password (any user name). Batuta's key is not forwarded to ACE-Step. Without `API_KEY`, the client's `Authorization` header is forwarded, so ACE-Step's own token still works. ACE-Step's `ai_token` body field is not checked by Batuta. |
| `PORT` | `8003` | |

## Loading, waiting, unloading

| Variable | Default | |
|---|---|---|
| `IDLE_UNLOAD_SECS` | `300` | Unload the loaded engine after this long with no work. Gives back the VRAM and 6 to 9 GB of host RAM. |
| `VRAM_WAIT_SECS` | `600` | Before loading, wait up to this long for enough free VRAM (checked every 10 s). Then the song fails with a message naming who holds the memory. |
| `LOAD_TIMEOUT_SECS` | `3600` | A load includes the first-use weight download. |
| `JOB_TIMEOUT_SECS` | `3600` | Per song. |
| `RETENTION_HOURS` | `24` | Finished songs are served this long. The task table is in memory, so a restart forgets them sooner. |
| `OUTPUT_DIR` | `/data/outputs` | |
| `SONG_MODELS_DIR` | `/models` | HeartMuLa's checkpoints go in `heartmula/`. YuE2 and Stable Audio use the Hugging Face cache, `HF_HOME=/models/hf`. |
| `HF_TOKEN` | none | A Hugging Face token from an account that accepted Stable Audio 3's licence, for the first download of its gated weights. Once both are cached the worker runs offline and needs no token; with a token set it checks for updates. |

## Engine tuning

| Variable | Default | |
|---|---|---|
| `YUE2_BUDGET_GIB` | `14` | YuE2's memory budget. 14 peaks at about 8.3 GB in practice. At 12 or less it also decodes audio in smaller pieces. |
| `YUE2_LOW_VRAM` | `false` | YuE2's low-VRAM mode: slower, smaller. |
| `STABLE_AUDIO_PYTHON` | `/opt/stable-audio/.venv/bin/python` | The interpreter for both Stable Audio engines (as `YUE2_PYTHON`, `HEARTMULA_PYTHON` for theirs). |
| `HEARTMULA_LAZY_LOAD` | `true` | Load each of HeartMuLa's modules only while needed (peak 13.2 GB). `false` keeps both resident: faster, more VRAM. With `true` the weights are re-read for every song, so keep `/models` on an SSD. |

## Sharing GPUs

Batuta waits for VRAM instead of assuming a card is its own. Local songs run
one at a time and a request for the other engine unloads the current one first,
so Batuta never waits on itself: the wait is only ever for other services.

### Naming who holds the VRAM

`nvidia-smi` inside a container reports host process IDs, which the container
cannot see. Mount the host's `/proc` read-only and Batuta reads those processes'
command lines and names them:

```
-v /proc:/host/proc:ro
```

```
waiting for 9 GB free VRAM on the RTX 4060 Ti (3.3 GB free; held by Voicebox 5.6 GB, Docling 1.2 GB)
```

The trade-off: the container can read every host process's command line
(not its environment). Without the mount, holders show as `process 12345`.

Common services are recognised out of the box: ComfyUI, ACE-Step, Ollama,
llama.cpp, LocalAI, Speaches, Voicebox, Docling. Others show their executable
name. Add your own, matched before the built-in list:

| Variable | Default | |
|---|---|---|
| `GPU_OWNERS` | none | `pattern=Name` pairs separated by `;`, matched case-insensitively against command lines. Example: `my_tts.py=Piper;train.py=Training run` |
| `HOST_PROC` | `/host/proc` | Where the host's `/proc` is mounted. |

### Borrowing a second card

Give the container two cards and tell Batuta which is which, by UUID
(`nvidia-smi -L`). Indexes will not do, because the container numbers its cards
from 0 whichever they are.

| Variable | Default | |
|---|---|---|
| `PRIMARY_GPU` | the first card | Where engines load whenever they fit. |
| `FALLBACK_GPU` | none | A card that may be borrowed. |
| `FALLBACK_ENGINES` | `yue2` | Engines allowed to borrow it. |
| `FALLBACK_AFTER_SECS` | `60` | How long to wait for the primary first. |
| `FALLBACK_MARGIN_GB` | `4` | Free memory to leave on the fallback for its owner. |

The decision, every 10 s while waiting:

1. If the engine fits on the primary, load it there.
2. Otherwise, if the engine is in `FALLBACK_ENGINES`, Batuta has waited
   `FALLBACK_AFTER_SECS`, and the fallback has the engine's need plus
   `FALLBACK_MARGIN_GB` free, load it there.
3. Otherwise keep waiting, until `VRAM_WAIT_SECS`.

The margin matters when the fallback belongs to an image server such as ComfyUI,
which sizes its work by what is free when its next job starts. HeartMuLa is not
allowed to borrow by default: at 14 GB it would leave little for anyone else.
An engine on the fallback stays there until it idles out or the other engine is
requested.

With Docker, reserve both cards:

```
docker run --gpus '"device=GPU-aaaa…,GPU-bbbb…"' \
  -e PRIMARY_GPU=GPU-aaaa… -e FALLBACK_GPU=GPU-bbbb… …
```
