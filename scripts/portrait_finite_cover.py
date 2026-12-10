"""Cover a finite source set through direct, directed appearance comparisons."""

from dataclasses import dataclass
from math import isfinite


@dataclass(frozen=True)
class FiniteCover:
    representatives: tuple[int, ...]
    assignment: tuple[int, ...]
    scores: tuple[float, ...]


def cover(size, initial, scores, threshold):
    """Assign each source to a representative whose measured error passes.

    The callback accepts a representative and the tuple of still-uncovered
    source indices. It returns one directed distance per source. A failed
    comparison with a representative cannot be rescued by an indirect match
    through another source, since appearance distance need not be transitive.
    """
    if not 0 <= initial < size or not isfinite(threshold) or threshold < 0:
        raise ValueError("Expected a finite source set, valid seed, and nonnegative threshold")
    pending = tuple(range(size))
    representatives = []
    assigned = [-1] * size
    distances = [float("inf")] * size
    representative = initial
    while pending:
        measured = tuple(float(x) for x in scores(representative, pending))
        if len(measured) != len(pending) or any(not isfinite(x) or x < 0 for x in measured):
            raise ValueError("Expected a finite nonnegative directed score for every pending source")
        following = []
        for source, distance in zip(pending, measured, strict=True):
            if distance <= threshold:
                assigned[source], distances[source] = representative, distance
            else:
                following.append(source)
        if assigned[representative] != representative:
            raise ValueError("A representative must cover its own source")
        representatives.append(representative)
        pending = tuple(following)
        if pending:
            representative = pending[0]
    return FiniteCover(tuple(representatives), tuple(assigned), tuple(distances))
