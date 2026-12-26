"""Cheap, transparent repetition diagnostics for generated environments.

R-Zero uses a BLEU-based cluster penalty.  For our mixed Python/XML outputs,
token-set similarity is less brittle than BLEU and avoids adding a training
dependency.  It is only a batch-level anti-collapse signal; it is not a
semantic quality judge.
"""

from __future__ import annotations

import re
from typing import Iterable


TOKEN = re.compile(r"[A-Za-z_][A-Za-z_0-9]*|[0-9]+|[^\sA-Za-z_0-9]")


def token_set(text: str) -> set[str]:
    return set(TOKEN.findall(text.lower()))


def jaccard(left: set[str], right: set[str]) -> float:
    union = left | right
    return len(left & right) / len(union) if union else 1.0


def repetition_penalties(texts: Iterable[str], threshold: float = 0.55) -> list[float]:
    """Return cluster-size / batch-size penalties for one generation batch."""
    values = list(texts)
    sets = [token_set(value) for value in values]
    n = len(values)
    if not n:
        return []
    clusters = [1] * n
    for i in range(n):
        for j in range(i):
            if jaccard(sets[i], sets[j]) >= threshold:
                clusters[i] += 1
                clusters[j] += 1
    return [cluster / n for cluster in clusters]
