# Batuta

**One music API, several song and instrumental engines, one shared GPU.**

Batuta is a small server that speaks [ACE-Step 1.5](https://github.com/ace-step/ACE-Step-1.5)'s
REST API and puts more than one music model behind it. A client written for
ACE-Step points at Batuta and keeps working unchanged. Adding `"model": "yue2"`
or `"model": "stable-audio"` to a request is all it takes to use the others.

```
your app ──(ACE-Step API, model: "yue2")──► Batuta :8003
                                              ├─ acestep            → your ACE-Step server, proxied
                                              ├─ yue2               → worker ┐
                                              ├─ heartmula          → worker │ one GPU, one at a time:
                                              ├─ stable-audio       → worker │ swap on request,
                                              └─ stable-audio-fast  → worker ┘ unload when idle
```

Landing page: [batuta.borck.dev](https://batuta.borck.dev)

## Why

Open song models are getting good, quickly, and none of them agree on an API.
Most ship a Python script, not a server. Their dependencies clash (YuE2 and
HeartMuLa pin different numpy and transformers), and each wants most of a
consumer GPU that is usually doing something else as well.

Batuta handles that part:

- **ACE-Step's API, unchanged.** `/release_task`, `/query_result`, `/v1/audio`,
  the same envelope and result shapes. Anything Batuta does not handle itself is
  forwarded to ACE-Step.
- **Each engine in its own environment.** A worker process per engine, in its
  own venv, talking JSON lines. Ending the process is how an engine unloads, so
  every byte of VRAM comes back.
- **Built for a shared card.** One engine loaded at a time, swapped on request,
  unloaded when idle. Before loading it waits for enough free VRAM, and it tells
  the client who is holding it: `waiting for 9 GB free VRAM on the RTX 4060 Ti
  (3.3 GB free; held by Voicebox 5.6 GB, Docling 1.2 GB)`.
- **Can borrow a second card,** for the engines you allow, after a wait you set,
  leaving a margin for whoever owns it.
- **Honest about what each engine can do.** `GET /v1/models` lists each engine's
  capabilities so a UI can grey out what an engine would ignore, and a request
  an engine cannot honour gets a 400 with the reason, not a different song.

## The engines

Songs (with lyrics) and instrumentals are both just a `model`:

| `model` | Makes | Speed on a 4060 Ti | Licence |
|---|---|---|---|
| `acestep` | songs and instrumentals | fastest songs | MIT |
| `yue2` | songs | about real time | weights CC-BY-NC-4.0 |
| `heartmula` | songs | slow and careful | Apache-2.0 |
| `stable-audio` | instrumentals, up to 380 s | about 1 s per 30 s | Stability AI Community License |
| `stable-audio-fast` | instrumentals, up to 120 s | about 0.5 s per 30 s | Stability AI Community License |

### Songs

Same lyrics and style through each engine on a 16 GB RTX 4060 Ti (ACE-Step on
an RTX 3090), with the lyrics checked by Whisper large-v3:

| | **YuE2 3B** | **HeartMuLa 3B** | **ACE-Step 1.5** |
|---|---|---|---|
| Song length | 80 s | 76 s | 90 s (as asked) |
| Time to generate | 107 s | 422 s | 23 s warm |
| Peak VRAM | 8.3 GB | 13.2 GB | about 3.5 GB above resident |
| Lyrics recovered | 100 % | 100 % | 72 % (dropped a verse) |
| Song length control | follows the lyrics | a maximum | exact |
| Licence | code Apache-2.0, **weights CC-BY-NC-4.0** | Apache-2.0 | MIT |

ACE-Step is the fast one with the most controls. YuE2 is the middle road: under
9 GB, close to real time, every lyric sung. HeartMuLa is slow and careful.
Hear all three songs at [batuta.borck.dev](https://batuta.borck.dev/#engines).
More in [docs/engines.md](docs/engines.md).

**YuE2's weights are licensed for non-commercial use only.** Batuta downloads
them from Hugging Face on first use; it does not redistribute them. If that
licence does not suit you, leave `yue2` out of `ENGINES`.

### Instrumentals

The same four instrumental prompts (lo-fi, orchestral, acoustic folk,
synthwave), 30 s each, seed 42:

| | **Stable Audio 3 Medium** | **Stable Audio 3 Small** | **ACE-Step 1.5** |
|---|---|---|---|
| Time per 30 s | 1.0 s | 0.5 s | 21 s (RTX 3090) |
| Peak VRAM | 5.1 GB | 1.7 GB | resident in ACE-Step |
| Longest | 380 s | 120 s | 600 s |
| Audio | 44.1 kHz stereo | 44.1 kHz stereo | 48 kHz stereo |

MusicGen Large was in the bake-off too and was left out: 73 s per 30 s, 7.6 GB,
mono, and non-commercial weights.

**Stable Audio 3 is gated and has conditions.** Accept the licence on
[stable-audio-3-medium](https://huggingface.co/stabilityai/stable-audio-3-medium)
and [stable-audio-3-small-music](https://huggingface.co/stabilityai/stable-audio-3-small-music)
and give Batuta an `HF_TOKEN` for the first download; once the weights are in
`/models` it runs without one. The Stability AI Community License is free under
US$1M annual revenue, needs registration with Stability for commercial use, and
asks anyone who offers the model to others to show "Powered by Stability AI".
`GET /v1/models` returns that line as each engine's `attribution`, so a client
can display it. Leave both out of `ENGINES` if the licence does not suit you.

## Run it

You need Docker with the NVIDIA Container Toolkit, a GPU with 9 GB free for
YuE2, 14 GB for HeartMuLa or 3 to 7 GB for Stable Audio, and about 42 GB of
disk for all the weights.

```bash
git clone https://github.com/michael-borck/batuta && cd batuta
docker build -t batuta .        # about 10 GB: three engine venvs, one CUDA torch stack

docker run -d --name batuta --gpus '"device=0"' -p 8003:8003 \
  --user "$(id -u):$(id -g)" \
  -v "$PWD/models:/models" -v "$PWD/data:/data" \
  -v /proc:/host/proc:ro \
  -e ACESTEP_URL=http://my-acestep:8002 \
  -e HF_TOKEN \
  batuta
```

Create `models/` and `data/` before the first run, so they belong to you. Leave
out `ACESTEP_URL` to run only the local engines. The `/proc` mount is optional:
it lets Batuta name the processes holding VRAM (see
[docs/configuration.md](docs/configuration.md#naming-who-holds-the-vram)).
A compose example is in [deploy/docker-compose.yml](deploy/docker-compose.yml).

Weights download on first use of each engine (YuE2 about 7 GB, HeartMuLa about
21 GB, Stable Audio 10 GB and 3.5 GB), so the first request takes a while. Keep `/models` on an SSD: HeartMuLa
re-reads its weights for every song.

## Use it

The same three calls as ACE-Step:

```bash
B=http://localhost:8003

# 1. Submit. Leave out "model" for the default engine.
curl -s -X POST $B/release_task -H 'Content-Type: application/json' -d '{
  "model": "yue2",
  "prompt": "upbeat indie pop, warm female vocal, jangly guitar",
  "lyrics": "[Verse]\nCoffee cups and open books\n\n[Chorus]\nWe are learning how to fly",
  "vocal_language": "en",
  "audio_format": "mp3"
}'
# {"data": {"task_id": "gw-…", "status": "queued"}, "code": 200, …}

# 2. Poll. status 0 = queued or running, 1 = done, 2 = failed.
#    progress_text says what is happening: "loading YuE2 3B", "nar 20/32", …
curl -s -X POST $B/query_result -H 'Content-Type: application/json' \
  -d '{"task_id_list": ["gw-…"]}'

# 3. Download the "file" URL from data[0].result, a JSON string as in ACE-Step.
curl -s "$B/v1/audio?path=…" -o song.mp3
```

An instrumental is the same call with `"lyrics": "[Instrumental]"` (or no
lyrics) and an instrumental engine:

```bash
curl -s -X POST $B/release_task -H 'Content-Type: application/json' -d '{
  "model": "stable-audio", "prompt": "lo-fi hip hop, mellow Rhodes piano, 80 bpm",
  "lyrics": "[Instrumental]", "audio_duration": 60
}'
```

`GET /v1/models` lists the engines and what each honours:

```json
{"id": "yue2", "label": "YuE2 3B", "licence": "CC-BY-NC-4.0 (weights)", "loaded": false,
 "capabilities": {"duration": false, "seed": true, "sample_query": false,
                  "instrumental": false, "lyrics": true, "thinking": false},
 "max_duration": 600, "attribution": "",
 "vram_gb": 9.0, "notes": "Plans a score, then sings it. Length follows the lyrics."}
```

Entries without `capabilities` are ACE-Step's own models, passed through.
`GET /health` reports the loaded engine and card, the queue, and ACE-Step's
health. The full contract, field by field: [docs/api.md](docs/api.md).

### Writing a client

If your app already talks to ACE-Step, the changes are:

1. Send `model` on `/release_task`.
2. Fill an engine picker from `GET /v1/models` (entries with `capabilities`), and
   hide it when there are none, so the app still works against plain ACE-Step.
3. Grey out controls the chosen engine does not honour (lyrics for an
   instrumental engine, instrumental for a song engine), show the `error` of a
   400 as it is, and show an engine's `attribution` when it has one.
4. Allow for slow songs: a cold engine takes a minute to load, and HeartMuLa
   can take several minutes per song. Show `progress_text` while polling.

[Canturia](https://github.com/michael-borck/canturia) is a client built this way.

## Configuration

Everything is an environment variable. The common ones:

| Variable | Default | |
|---|---|---|
| `ACESTEP_URL` | none | Your ACE-Step 1.5 API server. Unset: local engines only. |
| `ENGINES` | all five | Which engines to offer (`acestep` only with `ACESTEP_URL`). |
| `HF_TOKEN` | none | For the first download of Stable Audio's gated weights. |
| `DEFAULT_ENGINE` | `acestep`, else `yue2` | Used when a request has no `model`. |
| `API_KEY` | none | Require `Authorization: Bearer <key>` (or Basic with the key as password). |
| `IDLE_UNLOAD_SECS` | `300` | Unload an engine after this long idle. |
| `VRAM_WAIT_SECS` | `600` | How long to wait for free VRAM before failing a song. |
| `PRIMARY_GPU`, `FALLBACK_GPU` | none | Card UUIDs, to let engines borrow a second card. |

The rest, and how the second-card fallback decides: [docs/configuration.md](docs/configuration.md).

## Development

```bash
uv run --group dev pytest
```

The tests need no GPU: a fake engine speaks the worker protocol, and a mock
stands in for ACE-Step. `eval/smoke.sh` sends one short song per engine to a
running server; `eval/lyric_check.py` scores how many lyrics a song really sings.

Layout: `app/core.py` holds the contract and the GPU decisions (stdlib only),
`app/server.py` the HTTP routes and the engine manager, `app/worker.py` the
engines themselves.

## Licence

Code MIT, docs and artwork CC BY 4.0 ([LICENSING.md](LICENSING.md)). The engines
keep their own licences: ACE-Step MIT, HeartMuLa Apache-2.0, YuE2's code
Apache-2.0 and its weights CC-BY-NC-4.0, Stable Audio 3's code MIT and its
weights the Stability AI Community License (with T5Gemma under the Gemma Terms
of Use). Batuta downloads weights at run time and redistributes none.

*Batuta* is Spanish for a conductor's baton: it decides who plays next.
