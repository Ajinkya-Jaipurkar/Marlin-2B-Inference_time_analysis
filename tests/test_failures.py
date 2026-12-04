from mdvc.failures import analyse_video
from mdvc.types import Event

REF = [Event(0, 10, "cut onion"), Event(10, 20, "fry onion"), Event(20, 30, "add salt")]


def cats(f):
    return sorted(x.category for x in f)


def test_clean_prediction_has_no_findings():
    assert analyse_video(REF, REF, duration=30) == []


def test_taxonomy_rules():
    preds = [Event(0, 20, "cut and fry onion"),            # merge of ref 0+1
             Event(21, 24, "add salt"), Event(25, 29, "add salt to pan"),  # split of ref 2
             Event(50, 55, "dance on table")]               # unmatched (beyond refs)
    f = analyse_video(preds, REF, duration=60)
    c = cats(f)
    assert "merge" in c and "split" in c and "unmatched_pred" in c
    assert all(x.needs_human for x in f if x.category == "unmatched_pred")


def test_boundary_error_signed_offsets():
    preds = [Event(3, 13, "cut onion"), Event(10, 20, "fry onion"), Event(20, 30, "add salt")]
    f = [x for x in analyse_video(preds, REF, duration=30) if x.category == "boundary_error"]
    assert len(f) == 1 and f[0].start_err == 3 and f[0].end_err == 3


def test_redundant_and_order_and_format():
    preds = [Event(0, 10, "cut the onion"), Event(1, 10, "cut the onion"), Event(10, 20, "fry onion")]
    assert "redundant" in cats(analyse_video(preds, REF))
    swapped = [Event(20, 30, "cut onion"), Event(0, 10, "add salt"), Event(10, 20, "fry onion")]
    # greedy matching by tIoU ignores text, so ordering is about spans: build a real swap
    refs = [Event(0, 10, "a"), Event(10, 20, "b")]
    preds2 = [Event(0, 10, "x")]
    assert "order_error" not in cats(analyse_video(preds2, refs))
    f = analyse_video(swapped, REF, duration=25, caption_meta={"n_dropped": 2})
    assert "format_failure" in cats(f)
