"""Audit every member of a finite source set against a multiview score gate."""

from dataclasses import dataclass
from math import isfinite


@dataclass(frozen=True)
class GateAudit:
    best_index: int
    best_score: float
    hits: tuple[int, ...]
    measured_views: int
    completed_candidates: int


def audit_gate(first_view, remaining_views, threshold):
    """Return exact gate membership and the minimum of the worst-view scores.

    ``first_view`` contains one measured view for each candidate. The callback
    yields the remaining exact scores for that candidate. Each measured score
    is a lower bound on its final maximum, so further rendering can stop once
    the candidate can neither pass the gate nor improve the current minimum.
    """
    first = tuple(float(value) for value in first_view)
    if not first or not isfinite(threshold) or threshold < 0:
        raise ValueError("Expected candidates and a finite nonnegative gate")
    if any(not isfinite(score) or score < 0 for score in first):
        raise ValueError("Appearance scores must be finite and nonnegative")
    best_score = float("inf")
    best_index = -1
    hits = []
    measured, completed = len(first), 0
    for index in sorted(range(len(first)), key=first.__getitem__):
        cutoff = max(threshold, best_score)
        score = first[index]
        if score > cutoff:
            break
        for value in remaining_views(index):
            value = float(value)
            if not isfinite(value) or value < 0:
                raise ValueError("Appearance scores must be finite and nonnegative")
            measured += 1
            score = max(score, value)
            if score > cutoff:
                break
        else:
            completed += 1
            if score < best_score or (score == best_score and index < best_index):
                best_index, best_score = index, score
            if score <= threshold:
                hits.append(index)
    return GateAudit(best_index, best_score, tuple(sorted(hits)), measured, completed)
