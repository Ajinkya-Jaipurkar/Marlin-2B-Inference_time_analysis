import pytest

from mdvc.method.loops import LoopSettings, detect_and_truncate
from mdvc.method.merge import MergeSettings, merge_events
from mdvc.method.pipeline import apply_stages, parse_stages, settings_from_cfg
from mdvc.method.verify import Grounder, VerifySettings, verify_events, window_for
from mdvc.types import Event, FindOutput, Profile

from .conftest import make_video, needs_ffmpeg

E = Event


# ------------------------------------------------------------------ loops
def test_restart_truncates_tail():
    ev = [E(0, 5, "crack eggs"), E(5, 10, "whisk eggs"), E(10, 15, "pour into pan"),
          E(2, 6, "crack eggs into bowl"), E(6, 11, "whisk")]
    out, log = detect_and_truncate(ev, LoopSettings())
    assert [e.text for e in out] == ["crack eggs", "whisk eggs", "pour into pan"]
    assert log["fired"][0]["rule"] == "restart" and log["cut_index"] == 3


def test_recurrence_and_drop_mode():
    ev = [E(0, 5, "add the flour"), E(5, 10, "mix dough"), E(5.2, 10, "mix the dough"),
          E(10, 15, "bake")]
    out, log = detect_and_truncate(ev, LoopSettings())
    assert len(out) == 2 and log["fired"][0]["rule"] == "recurrence"
    out, log = detect_and_truncate(ev, LoopSettings(mode="drop"))
    assert [e.text for e in out] == ["add the flour", "mix dough", "bake"]


def test_stall_walks_one_caption_along_timeline():
    ev = [E(0, 4, "intro")] + [E(4 + 2 * k, 6 + 2 * k, "stir the sauce") for k in range(5)]
    out, log = detect_and_truncate(ev, LoopSettings())
    assert log["fired"] and log["fired"][0]["rule"] == "stall"
    assert len(out) == 3  # intro + first two stir events


def test_clamp_and_clean_input_untouched():
    ev = [E(0, 5, "a b"), E(5, 12, "c d"), E(12, 20, "e f")]
    out, log = detect_and_truncate(ev, LoopSettings(), duration=10)
    assert out[-1].end == 10 and log["clamped"] == 1 and log["dropped_out_of_range"] == 1
    out, log = detect_and_truncate(ev, LoopSettings())
    assert out == ev and not log["fired"]


def test_text_repeat_ignores_timestamps():
    # forward-moving timestamps, same caption over and over (the -goI2-eJO1w pattern)
    ev = [E(0, 5, "slice the onion"), E(5, 10, "add oil")] + \
         [E(10 + 20 * k, 15 + 20 * k, "add the chopped garlic") for k in range(4)]
    st = LoopSettings(stall_min_run=99, text_max_repeats=2, block_len=2)  # isolate from stall
    out, log = detect_and_truncate(ev, st)
    assert log["fired"][0]["rule"] == "text_repeat" and log["cut_index"] == 4
    assert [e.text for e in out][-2:] == ["add the chopped garlic"] * 2
    # content rules are off by default
    out, log = detect_and_truncate(ev, LoopSettings(stall_min_run=99))
    assert out == ev and not log["fired"]


def test_block_repeat_cuts_whole_cycle_and_spares_single_repeats():
    cyc = ["add oil to pan", "add onions", "stir the onions"]
    ev = [E(10 * k, 10 * k + 5, cyc[k % 3]) for k in range(12)]
    on = dict(text_max_repeats=2, block_len=2)
    out, log = detect_and_truncate(ev, LoopSettings(**on))
    assert [e.text for e in out] == cyc
    assert log["fired"][0]["rule"] == "block_repeat" and log["cut_index"] == 3
    out, log = detect_and_truncate(ev, LoopSettings(mode="drop", **on))  # approximate: drops per event
    assert [e.text for e in out][:3] == cyc and len(out) <= 4
    # a genuinely repeated single action is not a loop
    ev = [E(0, 5, "stir"), E(5, 10, "add salt"), E(10, 15, "stir"), E(15, 20, "serve")]
    out, log = detect_and_truncate(ev, LoopSettings(**on))
    assert out == ev and not log["fired"]


# ------------------------------------------------------------------ merge
def test_merge_duplicates_but_not_repeated_actions():
    ev = [E(0, 10, "stir the soup"), E(1, 10, "stirring the soup slowly"),
          E(30, 40, "stir the soup")]           # same action, much later: keep
    out, log = merge_events(ev, MergeSettings(sigma=0.3))
    assert len(out) == 2 and (out[0].start, out[0].end) == (0, 10)
    assert out[0].text == "stirring the soup slowly"  # caption: longer
    assert len(log["merges"]) == 1


def test_merge_span_rules_and_adjacent():
    a, b = E(0, 10, "chop onions"), E(2, 12, "chop the onions")
    out, _ = merge_events([a, b], MergeSettings(span="mean", caption="first"))
    assert (out[0].start, out[0].end, out[0].text) == (1, 11, "chop onions")
    c, d = E(0, 5, "knead dough"), E(5.5, 9, "knead dough")
    assert len(merge_events([c, d], MergeSettings())[0]) == 2          # adjacent off
    assert len(merge_events([c, d], MergeSettings(max_gap=1.0))[0]) == 1


# ------------------------------------------------------------------ verify
class StubFind:
    """find() answering with a fixed clip-relative span (or None)."""

    def __init__(self, span):
        self.span, self.calls = span, 0

    def find(self, path, text):
        self.calls += 1
        sp = self.span(text) if callable(self.span) else self.span
        return FindOutput(raw=f"From {sp} " if sp else "no", span=sp, format_ok=sp is not None,
                          profile=Profile(wall_s=0.01))


def test_window_for():
    assert window_for(20, 30, 100, 5, 0.5, 8) == (15, 35)
    assert window_for(1, 2, 100, 1, 0.1, 8) == (0.0, 8.0)


@needs_ffmpeg
def test_verify_rules(tmp_path):
    vid = make_video(tmp_path / "v.mp4", seconds=40)
    ev = [E(10, 20, "pour"), E(25, 30, "serve")]
    # window for (10,20) is [5,25]; clip span (6,14) -> global (11,19)
    # "serve" window is [20,35]; answer (0.5,2) -> (20.5,22), disjoint from (25,30)
    stub = StubFind(lambda t: (6.0, 14.0) if t == "pour" else (0.5, 2.0))
    g = Grounder(stub, VerifySettings(rule="agreement"), tmp_path / "clips")
    out, log = verify_events(ev, video_id="v", video_path=str(vid), duration=40, grounder=g)
    assert (out[0].start, out[0].end) == (11, 19)
    assert [d["decision"] for d in log["decisions"]] == ["refined", "kept_coarse"]  # 2nd disagrees
    # unparsed answers: keep coarse, or drop with drop_ungrounded
    g = Grounder(StubFind(None), VerifySettings(drop_ungrounded=True), tmp_path / "c2")
    out, log = verify_events(ev, video_id="v", video_path=str(vid), duration=40, grounder=g)
    assert out == [] and log["decisions"][0]["reason"] == "unparsed"


@needs_ffmpeg
def test_verify_cache_and_consistency(tmp_path):
    vid = make_video(tmp_path / "v.mp4", seconds=40)
    stub = StubFind((6.0, 14.0))
    g = Grounder(stub, VerifySettings(rule="consistency", min_consistency=0.9), tmp_path / "c")
    ev = [E(10, 20, "pour")]
    out, log = verify_events(ev, video_id="v", video_path=str(vid), duration=40, grounder=g)
    # wide window [0,30] answers the same clip-relative span -> different global span -> rejected
    assert log["decisions"][0]["reason"] == "inconsistent" and stub.calls == 2
    verify_events(ev, video_id="v", video_path=str(vid), duration=40, grounder=g)
    assert stub.calls == 2  # cached


# ------------------------------------------------------------------ pipeline
def test_parse_stages_and_settings():
    from mdvc.config import REPO_ROOT, load_config

    assert parse_stages("raw") == [] and parse_stages("loops+merge") == ["loops", "merge"]
    with pytest.raises(ValueError):
        parse_stages("loops+magic")
    st = settings_from_cfg(load_config(REPO_ROOT / "configs/base.yaml", ["method.merge.tau=0.3"]))
    assert st["merge"].tau == 0.3 and st["verify"].rule == "agreement"
    with pytest.raises(ValueError):
        settings_from_cfg({"method": {"merge": {"tua": 1}}})
    ev = [E(0, 5, "x y"), E(0.2, 5, "x y z"), E(1, 3, "x y")]
    out, logs = apply_stages(ev, ["loops", "merge"], st)
    assert [lg["stage"] for lg in logs] == ["loops", "merge"]
