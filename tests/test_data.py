import json

from mdvc.config import REPO_ROOT, load_config
from mdvc.data import load_samples
from mdvc.data.vitt import tags_to_events

from .conftest import make_video, needs_ffmpeg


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
                      ["data.dataset=vitt", "data.split=multi", f"data.annotations={v}",
                       f"data.durations_file={durs}"])
    s = load_samples(cfg, require_video=False)
    assert len(s) == 1 and len(s[0].references) == 2
    assert s[0].references[0][-1].end == 20.0


def test_vitt_split_rule_and_tag_standardization(tmp_path):
    from mdvc.data.vitt import group_sets, normalize_tag, split_ids

    recs = [{"id": "one", "annotations": [{"timestamp": 0, "tag": "a"}]},
            {"id": "two", "annotations": [{"timestamp": 0, "tag": "a"}]},
            {"id": "two", "annotations": [{"timestamp": 0, "tag": "b"}]},
            {"id": "two", "annotations": []},                       # empty set does not count
            {"id": "four", "annotations": [{"timestamp": 0, "tag": "a"}]},
            ] + [{"id": "four", "annotations": [{"timestamp": 0, "tag": "x"}]}] * 3
    g = group_sets(recs)
    assert split_ids(g, "train") == ["one"]
    assert split_ids(g, "multi") == ["two"]
    assert split_ids(g, "inter_annotator") == ["four"]
    assert split_ids(g, "all") == ["four", "one", "two"]
    try:
        split_ids(g, "test")
        raise AssertionError("expected ValueError without ids_file")
    except ValueError:
        pass
    assert normalize_tag("  Final   Result ") == "final result"
    assert normalize_tag("  Final   Result ", standardize=True) == "result"
    assert normalize_tag("Opening", standardize=True) == "intro"
    assert normalize_tag("Mixing flour", standardize=True) == "mixing flour"


def test_vitt_ids_file_overrides_split(tmp_path):
    v = tmp_path / "vitt.json"
    v.write_text(json.dumps([
        {"id": "solo", "annotations": [{"timestamp": 0, "tag": "Closing"}]},
        {"id": "pair", "annotations": [{"timestamp": 0, "tag": "x"}]},
        {"id": "pair", "annotations": [{"timestamp": 0, "tag": "y"}]}]))
    ids = tmp_path / "ids.txt"
    ids.write_text("solo\n")
    durs = tmp_path / "d.json"
    durs.write_text(json.dumps({"solo": 10.0, "pair": 10.0}))
    cfg = load_config(REPO_ROOT / "configs/base.yaml",
                      ["data.dataset=vitt", "data.split=test", f"data.ids_file={ids}",
                       f"data.annotations={v}", f"data.durations_file={durs}", "data.standardize_tags=true"])
    s = load_samples(cfg, require_video=False)
    assert [x.video_id for x in s] == ["solo"]
    assert s[0].references[0][0].text == "outro"


def test_vidchapters_loader(tmp_path):
    from mdvc.data.vidchapters import chapter_time, chapters_to_events

    assert chapter_time("137") == 137.0 and chapter_time("01:02:03") == 3723.0
    ev = chapters_to_events({"137": "Day  78", "0": "Day 77", "400": ""}, duration=437.6)
    assert [(e.start, e.end, e.text) for e in ev] == [(0.0, 137.0, "Day 77"), (137.0, 400.0, "Day 78")]

    db = {"vidA": {"duration": 300, "title": "t", "chapters": {"0": "Intro", "120": "Main"}},
          "vidB": {"duration": 50, "title": "t"},                       # no chapters -> dropped
          "vidC": {"duration": 90, "chapters": {"0": "Only"}}}
    p = tmp_path / "chapters_test.json"
    p.write_text(json.dumps(db))
    durs = tmp_path / "d.json"
    durs.write_text(json.dumps({"vidA": 299.5}))                       # measured file wins
    cfg = load_config(REPO_ROOT / "configs/base.yaml",
                      ["data.dataset=vidchapters", f"data.annotations={p}", f"data.durations_file={durs}"])
    s = load_samples(cfg, require_video=False)
    assert [x.video_id for x in s] == ["vidA", "vidC"]
    assert s[0].duration == 299.5 and s[0].references[0][-1].end == 299.5
    assert s[1].references == [[s[1].references[0][0]]] and s[1].references[0][0].end == 90.0


def test_vidchapters_configs_load():
    for name in ("vidchapters.yaml", "kaggle_vidchapters.yaml", "vitt.yaml"):
        cfg = load_config(REPO_ROOT / "configs" / name)
        assert cfg["data"]["dataset"] in ("vidchapters", "vitt")


@needs_ffmpeg
def test_downscale_keeps_orientation(tmp_path):
    from mdvc.video import downscale, probe

    for size, want in (("640x480", (480, 360)), ("480x854", (360, 640))):
        src = make_video(tmp_path / f"{size}.mp4", seconds=3, size=size, fps=10)
        dst = tmp_path / f"{size}_small.mp4"
        downscale(src, dst, short_side=360, fps=4)
        info = probe(dst)
        assert (info["width"], info["height"]) == want
        assert abs(info["fps"] - 4) < 0.5


def test_htstep_loader(tmp_path):
    import json

    from mdvc.data.htstep import load_htstep

    (tmp_path / "tax.csv").write_text(
        "global_step_index,activity,step_index,variation,variation_index,headline,paragraph\n"
        "0,Make X,0,none,1,Boil the  water.,p\n1,Make X,1,none,2,Add pasta.,\n")
    db = {"v1": {"subset": "val_seen", "duration": 100.0, "annotations": [
              {"segment": [50, 60], "partial": "Partial Match", "id": 1},
              {"segment": [10, 20], "partial": "Full Match", "id": 0},
              {"segment": [30, 30], "partial": "Full Match", "id": 0}]},
          "v2": {"subset": "train", "duration": 50.0, "annotations": [{"segment": [1, 2], "id": 0}]}}
    (tmp_path / "a.json").write_text(json.dumps(db))
    d = {"annotations": str(tmp_path / "a.json"), "taxonomy": str(tmp_path / "tax.csv"), "split": "val_seen"}
    s = load_htstep(d, {"v1": "/x/v1.mp4"}, {"v1": 99.5})
    assert [x.video_id for x in s] == ["v1"] and s[0].duration == 99.5
    assert [(e.start, e.end, e.text) for e in s[0].references[0]] == [(10.0, 20.0, "Boil the water."),
                                                                     (50.0, 60.0, "Add pasta.")]
    s = load_htstep({**d, "match": "full"}, {}, {})
    assert [e.text for e in s[0].references[0]] == ["Boil the water."] and s[0].video_path is None
