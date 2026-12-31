"""Measure coverage of simultaneously plausible appearances, without reusing a look.

For evaluation only. No reference image is available to prediction or selection.
"""
from itertools import combinations, product
import math

import portrait_shared_appearance as shared
from portrait_shutter_detail import different


def assign(eligible, distances, ref_pairs, candidate_pairs, *, one_to_one=False, max_candidates=8):
    """Find a single largest consistent assignment across up to four observations.

    The default eight-image limit is for selected outputs. Audit callers
    may explicitly allow up to twelve raw proposals before filtering.
    By default similar references may share a candidate. In one-to-one mode
    every selected output must be distinct from all others. Re-optimize the
    whole assignment rather than removing reused labels after the fact.
    For each visibly different pair,
    insist on distinct outputs and that each output prefers its assigned reference.
    """
    if not 1 <= max_candidates <= 12 or len(eligible) > 4 or len(distances) > max_candidates:
        raise ValueError("Invalid bank size or more than four references")
    refs = sorted(eligible)
    if any(set(row) != set(refs) or not all(math.isfinite(d) and d >= 0 for d in row.values())
           for row in distances.values()):
        raise ValueError("Incomplete or invalid distance matrix")
    if any(not set(ids).issubset(distances) for ids in eligible.values()):
        raise ValueError("Unknown candidate")
    if any(len(p) != 2 or not set(p).issubset(refs) or p[0] == p[1] for p in ref_pairs):
        raise ValueError("Unknown or repeated reference")
    if any(len(p) != 2 or not set(p).issubset(distances) or p[0] == p[1] for p in candidate_pairs):
        raise ValueError("Unknown or repeated candidate")
    ref_pairs = {tuple(sorted(p)) for p in ref_pairs}
    allowed = {tuple(sorted(p)) for p in candidate_pairs}

    def compatible(a, b, x, y):
        return (tuple(sorted((x, y))) in allowed and
                distances[x][a] < distances[x][b] and distances[y][b] < distances[y][a])

    pairs = {}
    for a, b in sorted(ref_pairs):
        pairs[a, b] = {(x, y) for x, y in product(eligible[a], eligible[b]) if compatible(a, b, x, y)}
    best, key = {}, (0, 0, 0.)
    for picks in product(*[(*sorted(eligible[a]), None) for a in refs]):
        selected = {a: x for a, x in zip(refs, picks) if x is not None}
        if len(selected) < len(best):
            continue
        if one_to_one and any(tuple(sorted(pair)) not in allowed
                              for pair in combinations(selected.values(), 2)):
            continue
        tested = [(a, b) for a, b in pairs if a in selected and b in selected]
        if all((selected[a], selected[b]) in pairs[a, b] for a, b in tested):
            rank = len(selected), len(tested), -sum(distances[x][a] for a, x in selected.items())
            if rank > key:
                best, key = selected, rank
    return dict(assignment=best, independent=[a for a in refs if eligible[a]],
                pair_count=len(pairs), possible=sum(bool(v) for v in pairs.values()),
                consistent=key[1], complete=bool(refs) and len(best) == len(refs))


def evaluate(refs, pics, eligible, *, one_to_one=False, max_candidates=8):
    """Evaluate only supplied full-face outputs. Never splice evidence across faces."""
    if set(refs) != set(eligible) or not 1 <= len(refs) <= 4 or not 1 <= max_candidates <= 12 or len(pics) > max_candidates:
        raise ValueError("Invalid reference or candidate set")

    def pairs(images):
        return [(a, b) for a, b in combinations(sorted(images), 2)
                if different(images[a], images[b]) and different(images[b], images[a])]

    def features(p):
        return [shared.band(p, scales) for scales in ((.8, 4.), (1.6, 7.))]

    def distance(left, right):
        return sum(sum(shared.distance(a, b).values()) for a, b in zip(left, right))/8.

    fields = {i: features(p) for i, p in refs.items()}
    matrix = {}
    for j, pic in pics.items():
        target = features(pic)
        matrix[j] = {i: distance(target, field) for i, field in fields.items()}
    a, b = pairs(refs), pairs(pics)
    return dict(assign(eligible, matrix, a, b, one_to_one=one_to_one, max_candidates=max_candidates), distances=matrix, ref_pairs=a, candidate_pairs=b)


def selection_bound(hits, evaluation, eligible, allowed_pairs, *, limit=8):
    """Retrospective ceiling subject to a selector's actual output constraints.

    References enter only after inference. Compare all compatible subsets with
    the largest ones, since a strong individual prediction may conflict with
    every large subset. Neither result is a deployable selection policy.
    """
    distances = evaluation['distances']
    ids = sorted(eligible)
    if not 1 <= limit <= 8 or len(distances) > 8 or len(hits) > 4:
        raise ValueError("Invalid selection budget or bank size")
    if len(set(ids)) != len(ids) or not set(ids).issubset(distances):
        raise ValueError("Invalid eligible candidates")
    if any(not set(v).issubset(distances) for v in hits.values()):
        raise ValueError("Unknown match")
    edges = set()
    for a, b in allowed_pairs:
        if a == b or a not in ids or b not in ids:
            raise ValueError("Invalid selection edge")
        edges.add(tuple(sorted((a, b))))

    def score(group):
        subset = {j: [i for i in group if i in matches] for j, matches in hits.items()}
        result = assign(subset, distances, evaluation['ref_pairs'], evaluation['candidate_pairs'],
                        one_to_one=True)
        return dict(result, outputs=list(group))

    def quality(row):
        return len(row['assignment']), row['consistent'], len(row['independent'])

    largest = best = None
    count = 0
    for n in range(min(limit, len(ids)), -1, -1):
        for group in combinations(ids, n):
            if any(pair not in edges for pair in combinations(group, 2)):
                continue
            row = score(group)
            count += 1
            if largest is None or (n == len(largest['outputs']) and quality(row) > quality(largest)):
                largest = row
            if best is None or quality(row) > quality(best):
                best = row
    return dict(largest=largest, best=best, subsets=count)


def pair_losses(hits, evaluation, eligible, allowed_pairs, selected):
    """Audit real reference pairs after inference, without crediting reused looks.

    Each witness is ordered like its references. Even retained witnesses
    may conflict across pairs, so also compute a single joint assignment.
    """
    d = evaluation['distances']
    refs = evaluation['ref_pairs']
    distinct = evaluation['candidate_pairs']
    assign(hits, d, refs, distinct, max_candidates=12)
    pool, shown = set(eligible), set(selected)
    if (len(pool) != len(eligible) or len(shown) != len(selected)
            or not shown <= pool <= set(d)):
        raise ValueError("Invalid candidate pool or selection")
    edges = {tuple(sorted(pair)) for pair in allowed_pairs}
    if any(len(edge) != 2 or edge[0] == edge[1] or not set(edge) <= pool for edge in edges):
        raise ValueError("Invalid selector edge")
    if any(edge not in edges for edge in combinations(sorted(shown), 2)):
        raise ValueError("Incompatible selected outputs")
    visible = {tuple(sorted(pair)) for pair in distinct}
    rows = []
    for a, b in sorted({tuple(sorted(pair)) for pair in refs}):
        pairs = sorted(product(set(hits[a]), set(hits[b])))
        for reason, keep in (
            ('missing', lambda x, y: True),
            ('shared', lambda x, y: x != y),
            ('preference', lambda x, y: d[x][a] < d[x][b] and d[y][b] < d[y][a]),
            ('duplicate', lambda x, y: tuple(sorted((x, y))) in visible),
            ('quality', lambda x, y: x in pool and y in pool),
            ('incompatible', lambda x, y: tuple(sorted((x, y))) in edges),
            ('selection', lambda x, y: x in shown and y in shown),
        ):
            remaining = [(x, y) for x, y in pairs if keep(x, y)]
            if not remaining:
                break
            pairs = remaining
        else:
            reason = 'retained'
        rows.append(dict(refs=[a, b], stage=reason, last_pairs=pairs))
    return rows
