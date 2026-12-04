"""End-to-end wiring with a stub model (no GPU, no weights): run -> predictions
-> metrics -> failures, and the pilot's window cutting + summary."""
import json
import sys

import pytest

from mdvc.types import CaptionOutput, Event, FindOutput, Profile

from .conftest import make_video, needs_ffmpeg, needs_java


class StubModel:
    def __init__(self, cfg):
        self.cfg = cfg

    def caption(self, path):
        ev = [Event(0.0, 5.0, "a test pattern appears"), Event(5.0, 11.0, "the pattern keeps moving")]
        return CaptionOutput(raw="Scene: x\n<0 - 5> ...", scene="x", events=ev, n_lines=3, n_dropped=0,
                             dropped_lines=[], hit_token_limit=False, n_output_tokens=20, profile=Profile(wall_s=0.1))

    def find(self, path, event):
        return FindOutput(raw="From 1.0 to 4.0.", span=(1.0, 4.0), format_ok=True, profile=Profile(wall_s=0.05))


@pytest.fixture
def dataset(tmp_path):
    vids = tmp_path / "videos"
    vids.mkdir()
    db = {}
    for i in range(2):
        make_video(vids / f"v{i}.mp4", seconds=12)
        db[f"v{i}"] = {"duration": 12.0, "subset": "validation", "annotations": [
            {"segment": [0, 6], "id": 0, "sentence": "a test pattern appears"},
            {"segment": [6, 12], "id": 1, "sentence": "the pattern keeps moving"}]}
    ann = tmp_path / "yc.json"
    ann.write_text(json.dumps({"database": db}))
    return ann, vids, tmp_path


@needs_ffmpeg
@needs_java
def test_run_and_eval(dataset, monkeypatch):
    ann, vids, tmp = dataset
    import mdvc.models

    monkeypatch.setattr(mdvc.models, "load_model", lambda cfg: StubModel(cfg))
    from mdvc.cli import run_main

    run_dir = run_main(["--config", "configs/base.yaml", "--set", f"data.annotations={ann}",
                        "--set", f"data.video_dir={vids}", "--set", f"run.output_root={tmp / 'runs'}",
                        "--set", "eval.bootstrap=20"])
    m = json.loads((run_dir / "metrics.json").read_text())
    o = m["systems"]["marlin"]["overall"]
    assert m["n_videos"] == 2 and o["Recall@0.5"]["mean"] == 1.0
    assert (run_dir / "failures.jsonl").exists() and (run_dir / "manifest.json").exists()


@needs_ffmpeg
@needs_java
def test_pilot(dataset, monkeypatch):
    ann, vids, tmp = dataset
    sys.path.insert(0, "scripts")
    import mdvc.models
    import pilot_boundary

    monkeypatch.setattr(mdvc.models, "load_model", lambda cfg: StubModel(cfg))
    pilot_boundary.main(["--config", "configs/pilot.yaml", "--set", f"data.annotations={ann}",
                         "--set", f"data.video_dir={vids}", "--set", f"run.output_root={tmp / 'runs'}",
                         "--set", "eval.bootstrap=20", "--run-dir", str(tmp / "pilot")])
    rows = [json.loads(x) for x in (tmp / "pilot/pilot_events.jsonl").read_text().splitlines()]
    assert len(rows) == 4
    # first event: caption (0,5), window [0,10] (pad 5) -> local span 1..4 absolute
    r0 = [r for r in rows if r["event_idx"] == 0][0]
    assert r0["window"] == [0.0, 10.0] and r0["local_span"] == [1.0, 4.0]
    # second event: caption (5,11) -> window [0,12]; local = 0+1 .. 0+4
    r1 = [r for r in rows if r["event_idx"] == 1][0]
    assert r1["window"] == [0.0, 12.0]
    assert r0["input_full"]["frames"] == 24 and r0["input_window"]["frames"] == 20
    summary = json.loads((tmp / "pilot/pilot_summary.json").read_text())
    assert summary["all"]["find_local_vs_caption"]["n_events"] == 4


@needs_ffmpeg
def test_cut_window_is_frame_accurate(tmp_path):
    from mdvc.video import cut_window, probe

    src = make_video(tmp_path / "src.mp4", seconds=20)
    out = cut_window(src, tmp_path / "w.mp4", 3.3, 9.7)
    assert abs(probe(out)["duration"] - 6.4) < 0.15


def test_java_preflight_fails_before_model_load(monkeypatch):
    import mdvc.cli
    import mdvc.models

    monkeypatch.setattr(mdvc.cli, "java_available", lambda: False)
    monkeypatch.setattr(mdvc.models, "load_model", lambda cfg: pytest.fail("model loaded without Java"))
    with pytest.raises(SystemExit, match="Java was not found"):
        mdvc.cli.run_main(["--config", "configs/base.yaml"])
    with pytest.raises(SystemExit, match="Java was not found"):
        mdvc.cli.eval_main(["--run-dir", "does-not-matter"])
