import json

from mdvc.config import REPO_ROOT, load_config
from mdvc.data import load_samples
from mdvc.data.vitt import tags_to_events


def test_vitt_tags_to_segments():
    ev = tags_to_events([{"timestamp": 16000, "tag": "Displaying"}, {"timestamp": 260, "tag": "Opening"},
                         {"timestamp": 114100, "tag": "Closing"}], duration=120.0)
    assert [(e.start, e.end, e.text) for e in ev] == [
        (0.26, 16.0, "opening"), (16.0, 114.1, "displaying"), (114.1, 120.0, "closing")]


def test_youcook2_and_vitt_loaders(tmp_path):
    yc = {"database": {
        "b": {"duration": 100.0, "subset": "validation", "recipe_type": "1", "video_url": "u",
              "annotations": [{"segment": [50, 60], "id": 1, "sentence": "fry"},
                              {"segment": [10, 20], "id": 0, "sentence": "cut"}]},
        "a": {"duration": 30.0, "subset": "training", "annotations": []}}}
    p = tmp_path / "yc.json"
    p.write_text(json.dumps(yc))
    cfg = load_config(REPO_ROOT / "configs/base.yaml", [f"data.annotations={p}"])
    s = load_samples(cfg, require_video=False)
    assert [x.video_id for x in s] == ["b"]
    assert [e.text for e in s[0].references[0]] == ["cut", "fry"]

    v = tmp_path / "vitt.json"
    v.write_text("\n".join(json.dumps(r) for r in [
        {"id": "AbCd", "annotations": [{"timestamp": 0, "tag": "Intro"}, {"timestamp": 5000, "tag": "Step"}]},
        {"id": "AbCd", "annotations": [{"timestamp": 0, "tag": "Start"}]},
        {"id": "ZzZz", "annotations": []}]))
    durs = tmp_path / "d.json"
    durs.write_text(json.dumps({"AbCd": 20.0}))
    cfg = load_config(REPO_ROOT / "configs/base.yaml",
                      ["data.dataset=vitt", f"data.annotations={v}", f"data.durations_file={durs}"])
    s = load_samples(cfg, require_video=False)
    assert len(s) == 1 and len(s[0].references) == 2
    assert s[0].references[0][-1].end == 20.0
