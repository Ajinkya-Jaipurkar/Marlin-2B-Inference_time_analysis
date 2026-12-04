"""Caption similarity used by the loop detector and the merger.

Token Jaccard over lower-cased, lightly stemmed content words. Deliberately simple and
dependency-free; a sentence-embedding variant is an ablation hook
(`similarity: embedding`), not a default.
"""

from __future__ import annotations

import re
from functools import lru_cache

STOP = frozenset("""a an the and or but of to in on at by for with from into onto over under
up down out off then than this that these those it its is are was were be been being
he she they them his her their we you i our your some any each another other more
while as so very just again also there here""".split())


def stem(t: str) -> str:
    """Tiny suffix stripper so 'stirring'/'stirs'/'stirred' match 'stir'."""
    for suf in ("ing", "ed", "es", "s"):
        if len(t) > len(suf) + 2 and t.endswith(suf) and not t.endswith("ss"):
            t = t[: -len(suf)]
            if len(t) > 3 and t[-1] == t[-2] and t[-1] not in "aeiouls":
                t = t[:-1]  # stirr -> stir, chopp -> chop
            break
    return t


def content_tokens(text: str) -> frozenset[str]:
    return frozenset(stem(t) for t in re.findall(r"[a-z0-9]+", text.lower()) if t not in STOP)


def jaccard(a: str, b: str) -> float:
    ta, tb = content_tokens(a), content_tokens(b)
    if not ta and not tb:
        return 1.0 if a.strip().lower() == b.strip().lower() else 0.0
    return len(ta & tb) / len(ta | tb)


@lru_cache(maxsize=1)
def _embedder(name: str):  # pragma: no cover - optional dependency
    from sentence_transformers import SentenceTransformer

    return SentenceTransformer(name)


def similarity(a: str, b: str, kind: str = "jaccard", model: str = "all-MiniLM-L6-v2") -> float:
    if kind == "jaccard":
        return jaccard(a, b)
    if kind == "embedding":  # pragma: no cover - optional dependency
        emb = _embedder(model).encode([a, b], normalize_embeddings=True)
        return float(emb[0] @ emb[1])
    raise ValueError(f"unknown similarity {kind!r}")
