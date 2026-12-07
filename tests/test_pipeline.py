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


def test_shards_are_disjoint_and_cover():
    from mdvc.cli import parse_shard, shard_samples

    xs = list(range(11))
    parts = [shard_samples(xs, parse_shard(f"{i}/3")) for i in range(3)]
    assert sorted(sum(parts, [])) == xs and all(len(p) >= 3 for p in parts)
    with pytest.raises(ValueError):
        parse_shard("3/3")


def test_read_predictions_merges_shards_and_keeps_successes(tmp_path):
    from mdvc.cli import read_predictions

    (tmp_path / "predictions.shard0of2.jsonl").write_text(
        json.dumps({"video_id": "a", "error": None, "systems": {"m": []}}) + "\n")
    (tmp_path / "predictions.shard1of2.jsonl").write_text(
        json.dumps({"video_id": "b", "error": None}) + "\n" + json.dumps({"video_id": "a", "error": "OOM"}) + "\n")
    recs = read_predictions(tmp_path)
    assert set(recs) == {"a", "b"} and recs["a"]["error"] is None


def test_nan_guard_raises():
    torch = pytest.importorskip("torch")
    from mdvc.models.hf_video_lm import NaNDetected, attn_candidates, install_nan_guard

    head = torch.nn.Linear(4, 6)
    install_nan_guard(head)
    head(torch.ones(1, 3, 4))  # finite: fine
    with torch.no_grad():
        head.weight[0, 0] = float("nan")
    with pytest.raises(NaNDetected):
        head(torch.ones(1, 3, 4))
    assert attn_candidates("flash_attention_2") == ["flash_attention_2", "sdpa", "eager"]
    assert attn_candidates("sdpa") == ["sdpa", "eager"]


@needs_ffmpeg
@needs_java
def test_run_method_end_to_end(dataset, monkeypatch):
    """Baseline with a looping caption -> method ablations -> scored side by side."""
    ann, vids, tmp = dataset
    import mdvc.models

    class LoopyModel(StubModel):
        def caption(self, path):
            out = super().caption(path)
            out.events = out.events + [Event(1.0, 5.0, "a test pattern appears")]  # restart + recurrence
            return out

    monkeypatch.setattr(mdvc.models, "load_model", lambda cfg: LoopyModel(cfg))
    from mdvc.cli import run_main

    common = ["--set", f"data.annotations={ann}", "--set", f"data.video_dir={vids}",
              "--set", f"run.output_root={tmp / 'runs'}", "--set", "eval.bootstrap=20"]
    base = run_main(["--config", "configs/base.yaml", *common, "--run-dir", str(tmp / "base")])
    sys.path.insert(0, "scripts")
    import run_method

    out = run_method.main(["--config", "configs/base.yaml", *common, "--baseline", str(base),
                           "--ablate", "loops,loops+merge,loops+verify", "--run-dir", str(tmp / "m")])
    recs = [json.loads(x) for x in (out / "predictions.jsonl").read_text().splitlines()]
    r = recs[0]
    assert len(r["systems"]["raw"]) == 3 and len(r["systems"]["loops"]) == 2
    assert r["method_log"]["loops"][0]["fired"][0]["rule"] == "restart"
    # stub find answers (1, 4) in clip time; event (0,5) window [0,10] -> (1,4)
    assert r["systems"]["loops+verify"][0][:2] == [1.0, 4.0]
    assert r["cost_s"]["loops+verify"]["standalone"] > 0
    m = json.loads((out / "metrics.json").read_text())
    assert {"raw", "loops", "loops+merge", "loops+verify"} <= set(m["systems"])

    # offline analysis scripts on the same runs (CPU + Java only)
    import compare_runs
    import diagnose_verify
    import sweep_posthoc

    monkeypatch.setattr(sweep_posthoc, "GRIDS", {  # small grids keep the Java scorer calls few
        "loops": {"text_max_repeats": [0, 2], "block_len": [0], "text_sim": [0.9]},
        "merge": {"tau": [0.1, 0.5], "sigma": [0.3], "similarity": ["jaccard"]}})
    rep = sweep_posthoc.main(["--stage", "loops", "--config", "configs/base.yaml", *common,
                              "--baseline", str(base)])
    assert rep["n_videos"] >= 1 and rep["best"]["SODA_c"] >= 0 and (base / "sweep_loops.json").exists()
    rep = sweep_posthoc.main(["--stage", "merge", "--config", "configs/base.yaml", *common,
                              "--baseline", str(base)])
    assert len(rep["all"]) == 2 and "tiou>=0.1" in rep["candidate_pairs"]
    rep = compare_runs.main(["--sys", f"greedy={base}", "--sys", f"posthoc={out}:loops",
                             "--bootstrap", "50"])
    assert [r["label"] for r in rep["table"]] == ["greedy", "posthoc"]
    assert "SODA_c" in rep["table"][1]["delta_vs_ref"] and rep["table"][1]["events"] == 2
    rep = diagnose_verify.main(["--run-dir", str(out)])
    v = rep["combos"]["loops+verify"]
    assert v["overall"]["reasons"] and set(v["replay"]) == {"0.0", "0.1", "0.3", "0.5", "1.01"}
    assert v["overall"]["shrink"]["n"] >= 1
    n = len(v["replay"]) and sum(v["input_recovery"].values())
    assert v["input_recovery"] == {"replayed": n} and v["replay_reproduces_logged"] == f"{n}/{n}"
    # an older run: settings that predate the content rules, and loop settings that
    # no longer re-create verify's input -> recovered from the logs, still reproduces
    for mp in out.glob("manifest*.json"):
        man = json.loads(mp.read_text())
        loops = man["method_settings"]["loops"]
        loops.pop("text_max_repeats"), loops.pop("block_len")
        loops.update(restart_delta=1e9, recur_tiou=2.0, recur_sim=2.0)  # nothing fires now
        mp.write_text(json.dumps(man))
    v = diagnose_verify.main(["--run-dir", str(out)])["combos"]["loops+verify"]
    assert v["input_recovery"] == {"from_log": n} and v["replay_reproduces_logged"] == f"{n}/{n}"
    assert set(v["replay"]) == {"0.0", "0.1", "0.3", "0.5", "1.01"}


def test_gqa_sdpa_policy_and_patch():
    import transformers.integrations.sdpa_attention as sa

    from mdvc.models.hf_video_lm import apply_gqa_sdpa_policy, gqa_sdpa_policy

    assert gqa_sdpa_policy("auto", (7, 5)) is False      # T4: avoid the math-kernel fallback
    assert gqa_sdpa_policy("auto", (12, 0)) is None      # Blackwell laptop: transformers' default
    assert gqa_sdpa_policy("auto", None) is None
    assert gqa_sdpa_policy("on", (7, 5)) is True and gqa_sdpa_policy(False, (12, 0)) is False
    orig = sa.use_gqa_in_sdpa
    try:
        note = apply_gqa_sdpa_policy("off")
        assert note["policy"] == "off" and sa.use_gqa_in_sdpa(None, None, None) is False
    finally:
        sa.use_gqa_in_sdpa = orig


def test_wemm_video_item_and_prepare():
    """WeMM takes video sampling per message; None settings fall back to the checkpoint."""
    from mdvc.models.wemm import WeMMVideoLM, video_item

    v = {"fps": 2.0, "min_frames": 4, "max_frames": 768, "total_pixels": 25165824, "min_pixels": None}
    item = video_item("/x.mp4", v)
    assert item == {"type": "video", "video": "/x.mp4", "fps": 2.0, "min_frames": 4,
                    "max_frames": 768, "total_pixels": 25165824}

    seen = {}

    class Inputs(dict):
        def to(self, **kw):
            seen["to"] = kw
            return self

    class Proc:
        wemm_defaults = {"fps": 2.0, "max_frames": 128}

        def apply_chat_template(self, messages, **kw):
            seen["messages"], seen["kw"] = messages, kw
            return Inputs()

    class Model:
        device, dtype = "cpu", "bf16"

    m = WeMMVideoLM.__new__(WeMMVideoLM)
    m.cfg = {"video": {"fps": 2.0, "min_frames": 4, "max_frames": 768, "total_pixels": 25165824},
             "model": {"chat_template_kwargs": {"enable_thinking": False}}}
    m.processor, m.model = Proc(), Model()
    d = m.configure_video_processor()
    assert d["processor_defaults"]["wemm_defaults"]["max_frames"] == 128
    m._prepare("/x.mp4", "Describe.")
    content = seen["messages"][0]["content"]
    assert content[0]["type"] == "video" and content[0]["max_frames"] == 768
    assert content[1] == {"type": "text", "text": "Describe."}
    assert seen["kw"]["enable_thinking"] is False and seen["to"] == {"device": "cpu", "dtype": "bf16"}
    with m.video_override(total_pixels=1000):
        assert m.video["total_pixels"] == 1000
    assert m.video["total_pixels"] == 25165824


def test_wemm_drop_audio_modules():
    import torch.nn as nn

    from mdvc.models.wemm import drop_audio_modules

    class WhisperEncoder(nn.Module):
        def __init__(self):
            super().__init__()
            self.layers = nn.ModuleList([nn.Linear(4, 4) for _ in range(2)])

    class Model(nn.Module):
        def __init__(self):
            super().__init__()
            self.visual = nn.Linear(4, 4)
            self.language_model = nn.Linear(4, 4)
            self.audio_tower = WhisperEncoder()
            self.audio_qformer = nn.Linear(4, 2)

    m = Model()
    note = drop_audio_modules(m)
    assert note["dropped"] == ["audio_tower", "audio_qformer"]
    assert note["dropped_params"] == 2 * (16 + 4) + (8 + 2)
    assert isinstance(m.audio_tower, nn.Identity) and isinstance(m.visual, nn.Linear)


def test_sample_annotation_roundtrip(tmp_path):
    import csv
    import json
    import subprocess
    from pathlib import Path
    import sys

    rows = []
    for v in ("vidA", "vidB"):
        for i in range(30):
            rows.append({"category": "unmatched_pred", "needs_human": True, "system": "marlin", "ref_set": 1,
                         "video_id": v, "pred_idx": [i], "pred_span": [[i * 2.0, i * 2.0 + 1]],
                         "pred_text": ["stir the pot" if i % 5 == 0 else f"step {i}"]})
        for j in range(5):
            rows.append({"category": "missed", "needs_human": True, "system": "marlin", "ref_set": 1,
                         "video_id": v, "ref_idx": [j], "ref_span": [[j * 10.0, j * 10.0 + 5]],
                         "ref_text": [f"ref {j}"]})
    rows.append({"category": "missed", "needs_human": True, "system": "marlin", "ref_set": 2,
                 "video_id": "vidA", "ref_idx": [0], "ref_span": [[0, 1]], "ref_text": ["x"]})
    (tmp_path / "failures.jsonl").write_text("\n".join(json.dumps(r) for r in rows) + "\n")
    script = str(Path(__file__).resolve().parents[1] / "scripts" / "sample_annotation.py")
    r = subprocess.run([sys.executable, script, "--run-dir", str(tmp_path), "--n-pred", "20",
                        "--n-missed", "6"], capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    out = tmp_path / "annotate_sample.csv"
    got = list(csv.DictReader(open(out)))
    assert len(got) == 26 and sum(x["category"] == "missed" for x in got) == 6
    assert all(x["youtube"].startswith("https://youtu.be/vid") for x in got)
    for x in got:
        x["human_label"] = "hallucinated" if x["category"] == "unmatched_pred" else "truly_missed"
    with open(out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(got[0]))
        w.writeheader()
        w.writerows(got)
    r = subprocess.run([sys.executable, script, "--run-dir", str(tmp_path), "--summarize"],
                       capture_output=True, text=True)
    assert r.returncode == 0, r.stdout + r.stderr
    assert "hallucinated" in r.stdout and "20/20 labelled" in r.stdout
