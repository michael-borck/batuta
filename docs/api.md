# The API

Batuta implements ACE-Step 1.5's REST API: the same routes, the same envelope
and the same result shapes, because ACE-Step clients parse them exactly. One
field is added, `model` on `/release_task`.

Every response is ACE-Step's envelope:

```json
{"data": …, "code": 200, "error": null, "timestamp": 1765900000000, "extra": null}
```

## Routes

| Route | What Batuta does |
|---|---|
| `POST /release_task` | Picks the engine from `model`. `acestep`, a missing `model` with `acestep` as the default, or any name that is not a local engine (ACE-Step's own `acestep-v15-turbo` and so on) is forwarded to ACE-Step. `yue2`, `heartmula`, `stable-audio` and `stable-audio-fast` are queued here and get a task id starting `gw-`. |
| `POST /query_result` | `task_id_list` may mix `gw-` ids and ACE-Step ids. Answers come back in the order asked. An unknown `gw-` id is a failed task (status 2), as in ACE-Step, not an HTTP error. |
| `GET /v1/audio?path=…` | Serves Batuta's own songs, otherwise forwarded. |
| `GET /v1/models` | Local engines with capabilities, plus ACE-Step's listing. |
| `GET /health` | No API key needed. |
| anything else | Forwarded to ACE-Step unchanged (`/v1/init`, `/format_input`, `/v1/create_sample`, LoRA routes, …). 404 when there is no ACE-Step. |

## Task status

`data[i].status`: 0 queued or running, 1 done, 2 failed. `progress_text` says
what is happening, in plain words a UI can show as they are:

- `queued (1 ahead)`
- `waiting for 9 GB free VRAM on the RTX 4060 Ti (3.3 GB free; held by Voicebox 5.6 GB)`
- `unloading heartmula`
- `loading YuE2 3B on the RTX 4060 Ti (about a minute; longer on first use)`
- `nar 20/32`, `vae 1/1` (the engine's own stages)

`data[i].result` is a **JSON string** holding a list, one entry per song:

```json
[{"file": "/v1/audio?path=%2Fdata%2Foutputs%2Fgw-…%2Fsong-0.mp3", "status": 1,
  "metas": {"engine": "yue2", "seed": 42, "duration": 39.4, "generation_seconds": 57.1}, …}]
```

A failed task carries its reason in `result[0].error`.

## What each engine does with ACE-Step's fields

| Field | acestep | yue2 | heartmula | stable-audio, stable-audio-fast |
|---|---|---|---|---|
| `prompt` | caption | style text, with the language from `vocal_language` put first | tags | the text prompt |
| `lyrics` | yes | required | required | refused, 400, unless `[Instrumental]` or empty |
| `audio_duration` | exact | ignored: the length follows the lyrics | a maximum, not a target | exact; default 30; at most 380 (`stable-audio`) or 120 (`stable-audio-fast`) |
| `seed`, `use_random_seed` | yes | yes | yes | yes |
| `sample_query` (describe mode) | yes | refused, 400 | refused, 400 | refused, 400 |
| `[Instrumental]`, `instrumental: true` | yes | refused, 400 | refused, 400 | yes, and only this |
| `task_type` other than `text2music` | yes | refused, 400 | refused, 400 | refused, 400 |
| `thinking`, `bpm`, `key_scale`, `vocal_language` | yes | ignored (`vocal_language` used as above) | ignored | ignored: put tempo and key in the prompt |
| `batch_size` | yes (default 2) | at most 2, run in turn | at most 2, run in turn | at most 2, run in turn |
| `audio_format` | yes | mp3, wav, wav32, flac, opus, aac | same | same |

Refusing is deliberate. A client that asked for "surprise me" and silently got
something else cannot tell its request was misread. A refusal is HTTP 400 with
the reason in the envelope's `error`.

`GET /v1/models` reports the same thing per engine, under `capabilities`:
`duration`, `seed`, `sample_query`, `instrumental`, `lyrics`, `thinking`.
Beside them, `max_duration` is the longest `audio_duration` the engine accepts,
and `attribution` is text the engine's licence requires a service to display
("Powered by Stability AI" for both Stable Audio engines; empty otherwise).
A UI that offers a Stable Audio engine to other people should show it.
