"""Tests for Batuta's ACE-Step contract and its GPU logic (core.py).

The contract matters more than the plumbing. Canturia and any other ACE-Step
client parse these responses as ACE-Step's, so an answer in a slightly
different shape breaks them in ways that look like a hung generation (a status
that never reaches 1, a result that never decodes).
"""

from __future__ import annotations

import json

import pytest

import core

# --------------------------------------------------------------------------
# engine resolution
# --------------------------------------------------------------------------

ALL = {"acestep", "yue2", "heartmula"}


def test_no_model_means_the_default_engine():
    assert core.resolve_engine({}, "acestep", ALL) == "acestep"
    assert core.resolve_engine({}, "yue2", ALL) == "yue2"


def test_local_engines_by_name_case_insensitive():
    assert core.resolve_engine({"model": "YuE2"}, "acestep", ALL) == "yue2"
    assert core.resolve_engine({"model": "heartmula"}, "acestep", ALL) == "heartmula"


def test_ace_step_dit_names_still_go_to_ace_step():
    """ACE-Step uses `model` to pick its own DiT. A gateway that treated an
    unknown name as an error would break every client that sets it."""
    assert core.resolve_engine({"model": "acestep-v15-xl-turbo"}, "yue2", ALL) == "acestep"


def test_disabled_engine_is_refused_not_rerouted():
    with pytest.raises(core.RequestError, match="not enabled"):
        core.resolve_engine({"model": "heartmula"}, "acestep", {"acestep", "yue2"})


def test_acestep_alias_is_stripped_before_forwarding():
    assert "model" not in core.acestep_body({"model": "acestep", "prompt": "x"})
    assert core.acestep_body({"model": "acestep-v15-turbo"})["model"] == "acestep-v15-turbo"


# --------------------------------------------------------------------------
# translation: refuse what an engine cannot do
# --------------------------------------------------------------------------

BODY = {"prompt": "indie pop, female vocal", "lyrics": "[Verse]\nla la", "audio_duration": 60}


def test_describe_mode_is_refused_for_local_engines():
    with pytest.raises(core.RequestError, match="sample_query"):
        core.translate({**BODY, "sample_mode": True, "sample_query": "a song"}, "yue2")


def test_instrumental_is_refused_for_local_engines():
    with pytest.raises(core.RequestError, match="lyrics"):
        core.translate({**BODY, "lyrics": "[Instrumental]"}, "heartmula")


INSTRUMENTAL = {"prompt": "lo-fi beat, Rhodes piano", "lyrics": "[Instrumental]"}


@pytest.mark.parametrize("engine", ["stable-audio", "stable-audio-fast"])
def test_stable_audio_makes_instrumentals(engine):
    job = core.translate({**INSTRUMENTAL, "audio_duration": 45}, engine)
    assert job.lyrics == "" and job.duration == 45 and job.style == INSTRUMENTAL["prompt"]


@pytest.mark.parametrize("engine", ["stable-audio", "stable-audio-fast"])
def test_stable_audio_refuses_lyrics(engine):
    with pytest.raises(core.RequestError, match="instrumentals only"):
        core.translate({**BODY}, engine)


def test_instrumental_flag_counts_as_instrumental():
    job = core.translate({"prompt": "ambient", "lyrics": "", "instrumental": True}, "stable-audio")
    assert job.lyrics == ""
    with pytest.raises(core.RequestError, match="'stable-audio'"):
        core.translate({**BODY, "instrumental": True}, "yue2")


def test_stable_audio_duration_has_a_default_and_a_ceiling():
    assert core.translate(INSTRUMENTAL, "stable-audio").duration == 30
    assert core.translate({**INSTRUMENTAL, "audio_duration": 380}, "stable-audio").duration == 380
    with pytest.raises(core.RequestError, match="120 seconds"):
        core.translate({**INSTRUMENTAL, "audio_duration": 121}, "stable-audio-fast")
    # Engines without a default still leave the length to the model.
    no_length = {k: v for k, v in BODY.items() if k != "audio_duration"}
    assert core.translate(no_length, "heartmula").duration is None


def test_refusal_names_every_instrumental_engine():
    with pytest.raises(core.RequestError) as err:
        core.translate({**BODY, "lyrics": "[Instrumental]"}, "heartmula")
    for name in ("acestep", "stable-audio", "stable-audio-fast"):
        assert f"'{name}'" in str(err.value)


def test_stable_audio_workers_are_named_apart():
    core_owner = core.owner_name
    assert core_owner("/opt/stable-audio/.venv/bin/python /app/worker.py stable-audio-fast") == \
        "Batuta (Stable Audio 3 Small)"
    assert core_owner("/opt/stable-audio/.venv/bin/python /app/worker.py stable-audio") == \
        "Batuta (Stable Audio 3 Medium)"


def test_listing_says_which_engines_take_lyrics():
    listing = {m["id"]: m for m in core.engine_listing(set(core.ENGINES), None)}
    assert listing["stable-audio"]["capabilities"]["lyrics"] is False
    assert listing["stable-audio"]["capabilities"]["instrumental"] is True
    assert listing["stable-audio-fast"]["max_duration"] == 120
    assert listing["yue2"]["capabilities"]["lyrics"] is True
    assert core.ACESTEP_LISTING["capabilities"]["lyrics"] is True


def test_stable_audio_carries_its_required_attribution():
    listing = {m["id"]: m for m in core.engine_listing(set(core.ENGINES), None)}
    assert listing["stable-audio"]["attribution"] == "Powered by Stability AI"
    assert listing["stable-audio-fast"]["attribution"] == "Powered by Stability AI"
    assert listing["heartmula"]["attribution"] == ""


def test_non_text2music_tasks_are_refused():
    with pytest.raises(core.RequestError, match="text2music"):
        core.translate({**BODY, "task_type": "cover"}, "yue2")


def test_yue2_style_leads_with_the_vocal_language():
    job = core.translate({**BODY, "vocal_language": "en"}, "yue2")
    assert job.style == "English, indie pop, female vocal"
    already = core.translate({**BODY, "prompt": "English, pop", "vocal_language": "en"}, "yue2")
    assert already.style == "English, pop"


def test_heartmula_style_is_left_alone():
    assert core.translate({**BODY, "vocal_language": "en"}, "heartmula").style == BODY["prompt"]


def test_seed_follows_ace_steps_rules():
    """Canturia sends use_random_seed=false with a seed, or true without one."""
    assert core.translate({**BODY, "use_random_seed": False, "seed": 7}, "yue2").seed == 7
    assert core.translate({**BODY, "use_random_seed": True, "seed": 7}, "yue2").seed is None
    assert core.translate({**BODY, "use_random_seed": True}, "yue2").seed is None


def test_batch_is_capped():
    """ACE-Step defaults batch_size to 2 and each local song costs minutes."""
    assert core.translate({**BODY, "batch_size": 8}, "yue2").batch_size == 2
    assert core.translate(BODY, "yue2").batch_size == 1


def test_duration_bounds_match_ace_step():
    with pytest.raises(core.RequestError):
        core.translate({**BODY, "audio_duration": 5}, "heartmula")


def test_unknown_audio_format_is_refused():
    with pytest.raises(core.RequestError, match="audio_format"):
        core.translate({**BODY, "audio_format": "midi"}, "yue2")


# --------------------------------------------------------------------------
# ACE-Step's response shapes
# --------------------------------------------------------------------------


def test_envelope_shape():
    env = core.envelope({"task_id": "x"})
    assert set(env) == {"data", "code", "error", "timestamp", "extra"}
    assert env["code"] == 200


def test_result_is_a_json_string_holding_a_list():
    """ACE-Step clients (Canturia's _decode_result, for one) json.loads data[0].result. A dict here, or a
    list not wrapped in a string, decodes to nothing and the song is lost."""
    job = core.translate(BODY, "yue2")
    task = core.Task(task_id="gw-1", job=job, status=1, stage="succeeded",
                     files=["/data/outputs/gw-1/song-0.mp3"], metas=[{"engine": "yue2"}])
    item = core.task_item(task)
    assert item["status"] == 1
    decoded = json.loads(item["result"])
    assert isinstance(decoded, list) and decoded[0]["file"].startswith("/v1/audio?path=")
    assert "%2Fdata%2Foutputs%2Fgw-1" in decoded[0]["file"]


def test_failed_task_carries_its_error_in_the_result():
    """Canturia reads the reason from the decoded result, not progress_text."""
    task = core.Task(task_id="gw-2", job=core.translate(BODY, "yue2"), status=2,
                     stage="failed", error="needs 9 GB of free VRAM")
    decoded = json.loads(core.task_item(task)["result"])
    assert decoded[0]["error"] == "needs 9 GB of free VRAM"


def test_unknown_task_is_a_failed_task_not_an_http_error():
    assert core.unknown_task_item("gw-gone")["status"] == 2


def test_engine_listing_reports_what_each_engine_ignores():
    listing = {m["id"]: m for m in core.engine_listing(ALL, loaded="yue2")}
    assert listing["yue2"]["loaded"] is True
    assert listing["yue2"]["capabilities"]["duration"] is False
    assert listing["heartmula"]["capabilities"]["sample_query"] is False


# --------------------------------------------------------------------------
# GPUs: naming holders, choosing a card
# --------------------------------------------------------------------------

G4060 = "GPU-aaaa1111-0000-4000-8000-000000000001"
G3090 = "GPU-bbbb2222-0000-4000-8000-000000000002"


def test_holders_are_named_from_real_command_lines():
    """Command lines from a real mixed host (2026-12-17)."""
    seen = {
        "python3 ./main.py --listen 0.0.0.0 --port 8188 --disable-auto-launch": "ComfyUI",
        "/app/.venv/bin/python -m acestep.api_server --host 0.0.0.0 --port 8002": "ACE-Step",
        "/usr/local/bin/python3.11 /usr/local/bin/uvicorn backend.main:app --port 17493": "Voicebox",
        "/opt/app-root/bin/python /opt/app-root/bin/docling-serve run": "Docling",
        "/home/ubuntu/speaches/.venv/bin/uvicorn --factory speaches.main:create_app": "Speaches",
        "/usr/local/bin/ollama runner --model /root/.ollama/models/blobs/sha": "Ollama",
        "/opt/yue2/.venv/bin/python /app/worker.py yue2": "Batuta (YuE2)",
    }
    for cmdline, name in seen.items():
        assert core.owner_name(cmdline) == name, cmdline


def test_unknown_holder_falls_back_to_executable_then_pid():
    assert core.owner_name("/usr/bin/blender -b scene.blend") == "blender"
    assert core.owner_name("", 4242) == "process 4242"


def test_holders_are_summed_per_service_largest_first():
    text = core.describe_holders([("Docling", 1.2), ("Voicebox", 5.0), ("Voicebox", 0.6)])
    assert text == "Voicebox 5.6 GB, Docling 1.2 GB"


def _card(uuid, free, *holders, name="card"):
    return core.GpuState(uuid=uuid, name=name, free_gb=free, holders=list(holders))


def _choose(engine, primary, fallback, waited=0.0, **kw):
    opts = dict(fallback_engines={"yue2"}, margin_gb=4.0, fallback_after=60.0)
    opts.update(kw)
    return core.choose_gpu(engine, primary, fallback, waited=waited, **opts)


def test_primary_used_whenever_the_engine_fits():
    assert _choose("yue2", _card(G4060, 15.0), _card(G3090, 20.0)) == "primary"


def test_unreadable_driver_means_primary_not_a_hang():
    assert _choose("yue2", None, None) == "primary"


def test_fallback_only_after_waiting():
    full, roomy = _card(G4060, 3.0), _card(G3090, 20.0)
    assert _choose("yue2", full, roomy, waited=10) is None
    assert _choose("yue2", full, roomy, waited=61) == "fallback"


def test_fallback_needs_the_margin_left_for_its_owner():
    """9 GB engine + 4 GB margin: 12 GB free on the 3090 is not enough."""
    full = _card(G4060, 3.0)
    assert _choose("yue2", full, _card(G3090, 12.0), waited=120) is None
    assert _choose("yue2", full, _card(G3090, 13.0), waited=120) == "fallback"


def test_heartmula_never_borrows_the_fallback_by_default():
    assert _choose("heartmula", _card(G4060, 3.0), _card(G3090, 23.0), waited=600) is None


def test_no_fallback_configured_means_wait():
    assert _choose("yue2", _card(G4060, 3.0), None, waited=600) is None


def test_shortfall_message_names_holders_on_both_cards():
    msg = core.vram_shortfall_message(
        "yue2",
        _card(G4060, 3.1, ("Voicebox", 5.6), ("Docling", 1.2), name="RTX 4060 Ti"),
        _card(G3090, 8.0, ("ComfyUI", 12.0), name="RTX 3090"),
        fallback_engines={"yue2"}, margin_gb=4.0, waited=600,
    )
    assert "RTX 4060 Ti has had only 3.1 GB free" in msg
    assert "Voicebox 5.6 GB, Docling 1.2 GB" in msg
    assert "RTX 3090 fallback had 8.0 GB free and needs 13 GB" in msg
    assert "ComfyUI 12.0 GB" in msg


def test_shortfall_message_says_when_an_engine_may_not_borrow():
    msg = core.vram_shortfall_message(
        "heartmula", _card(G4060, 3.0, name="RTX 4060 Ti"), _card(G3090, 20.0, name="RTX 3090"),
        fallback_engines={"yue2"}, margin_gb=4.0, waited=600,
    )
    assert "not allowed on the RTX 3090 fallback" in msg


def test_owner_patterns_from_the_environment():
    assert core.parse_owner_patterns("my-tts=Piper; train.py = Training ;junk;=x;y=") == [
        ("my-tts", "Piper"), ("train.py", "Training")]
