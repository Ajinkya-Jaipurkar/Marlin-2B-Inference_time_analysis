import pytest

from mdvc.metrics.api import aggregate, evaluate_videos, tiou
from mdvc.metrics.dvc_eval import chased_dp_assignment
from mdvc.types import Event, Sample

from .conftest import needs_java

REF = [Event(0, 10, "a man cuts the onion into small pieces"),
       Event(10, 25, "he puts the onion in a hot pan with oil"),
       Event(25, 40, "he adds salt and stirs the mixture")]


def test_tiou():
    assert tiou((0, 10), (0, 10)) == pytest.approx(1.0)
    assert tiou((0, 10), (5, 15)) == pytest.approx(5 / 15)
    assert tiou((0, 1), (2, 3)) == 0.0


def test_dp_is_order_preserving():
    import numpy as np

    # Crossing assignment would score 2.0; order-preserving can take only one.
    s = np.array([[0.0, 1.0], [1.0, 0.0]])
    score, pairs = chased_dp_assignment(s)
    assert score == pytest.approx(1.0) and len(pairs) == 1


@needs_java
def test_perfect_redundant_empty_multiref():
    samples = [Sample("perfect", None, 40.0, [REF]),
               Sample("redundant", None, 40.0, [REF]),
               Sample("empty", None, 40.0, [REF]),
               Sample("multiref", None, 40.0, [REF, REF[:2]])]
    preds = {"perfect": REF, "redundant": REF + REF, "multiref": REF}
    rows = {r["key"]: r for r in evaluate_videos(preds, samples)}
    p = rows["perfect"]
    assert p["SODA_c"] == pytest.approx(1.0, abs=1e-3)
    assert p["METEOR"] == pytest.approx(1.0, abs=1e-3)
    assert p["Precision_Mean"] == p["Recall_Mean"] == 1.0
    # Duplicating every event halves precision and SODA's 1/|P| term.
    r = rows["redundant"]
    assert r["Recall_Mean"] == 1.0
    assert r["SODA_c"] == pytest.approx(2 * 0.5 * 1 / 1.5, abs=1e-3)
    assert rows["empty"]["SODA_c"] == 0.0 and rows["empty"]["n_preds"] == 0
    m = rows["multiref"]
    assert m["SODA_c_1"] == pytest.approx(1.0, abs=1e-3)
    assert m["SODA_c_2"] == pytest.approx(0.8, abs=1e-3)  # P=2/3, R=1
    agg = aggregate(list(rows.values()), bootstrap=50)
    assert agg["n_videos"] == 4
    assert 0 < agg["SODA_c"]["mean"] < 1


@needs_java
def test_shifted_boundaries_hurt_high_tiou_only():
    shifted = [Event(e.start + 2, e.end + 2, e.text) for e in REF]
    row = evaluate_videos({"v": shifted}, [Sample("v", None, 42.0, [REF])])[0]
    assert row["Recall@0.3"] == 1.0 and row["Recall@0.9"] == 0.0
