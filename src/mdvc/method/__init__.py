"""Training-free post-processing of small-VLM dense captions, as separable stages.

  loops   (loops.py)   cut generation loops: non-monotonic restarts, recurring events
  merge   (merge.py)   temporal NMS + caption-similarity merging of duplicates
  verify  (verify.py)  self-verification: re-ground each event with find() on a
                       local window, accept the refined span only under a rule

Stages are pure functions of (events, settings) except `verify`, which makes a
bounded number of model calls. `pipeline.apply_stages` runs any ordered subset,
so ablations reuse one cached baseline run (scripts/run_method.py).
"""

from .pipeline import STAGES, apply_stages  # noqa: F401
