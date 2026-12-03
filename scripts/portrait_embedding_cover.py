"""Select representatives of a finite portrait bank in Euclidean embedding space."""

from itertools import combinations, product
from numbers import Integral

import numpy as np


_FACIAL_REGIONS = ((60, 68), (68, 76), (51, 60), (76, 96), (0, 33))


def _portrait_arrays(landmarks, embeddings):
    marks = np.asarray(landmarks, dtype=np.float64)
    vectors = np.asarray(embeddings, dtype=np.float64)
    if (marks.ndim != 3 or marks.shape[1:] != (98, 2) or not len(marks)
            or not np.isfinite(marks).all() or vectors.ndim != 2 or not vectors.shape[1]
            or len(vectors) != len(marks) or not np.isfinite(vectors).all()
            or not np.allclose(np.linalg.norm(vectors, axis=1), 1., rtol=0., atol=1.e-5)):
        raise ValueError("Expected 98 registered landmarks and one unit appearance vector per portrait")
    return marks, vectors


def portrait_appearance_distances(landmarks, embeddings):
    """Combine appearance cosine distance and registered facial landmark displacement."""
    marks, vectors = _portrait_arrays(landmarks, embeddings)
    cosine = np.clip(vectors @ vectors.T, -1., 1.)
    movement = np.linalg.norm(marks[:, None] - marks[None, :], axis=-1)
    geometry = np.maximum.reduce([movement[:, :, start:end].mean(axis=-1) for start, end in _FACIAL_REGIONS])
    distances = np.maximum((1. - cosine) / .08, geometry / 2.)
    np.fill_diagonal(distances, 0.)
    return distances


def portrait_representative_graph(landmarks, embeddings, *, minimum_cosine=.92, max_landmark_motion=2.):
    """Find pairs within the appearance threshold and every facial region's mean motion limit.

    Supply one motion limit or one each for the left eye, right eye, nose, mouth, and jaw.
    """
    marks, vectors = _portrait_arrays(landmarks, embeddings)
    limits = np.asarray(max_landmark_motion, dtype=np.float64)
    if (not np.isfinite(minimum_cosine) or not -1. <= minimum_cosine <= 1.
            or limits.shape not in ((), (len(_FACIAL_REGIONS),))
            or not np.isfinite(limits).all() or np.any(limits < 0.)):
        raise ValueError("Expected a cosine in [-1, 1] and a finite nonnegative motion limit")
    limits = np.broadcast_to(limits, (len(_FACIAL_REGIONS),))

    size = len(marks)
    neighbours = np.eye(size, dtype=bool)
    for start in range(0, size, 16):
        cosine = np.clip(vectors[start:start + 16] @ vectors[start:].T, -1., 1.)
        left, right = np.nonzero(np.triu(cosine >= minimum_cosine, k=1))
        left += start
        right += start
        for (first, last), limit in zip(_FACIAL_REGIONS, limits, strict=True):
            movement = marks[left, first:last] - marks[right, first:last]
            within = np.linalg.norm(movement, axis=-1).mean(axis=1) <= limit
            left, right = left[within], right[within]
        neighbours[left, right] = True
        neighbours[right, left] = True
    return neighbours


def portrait_match_preserving_graph(landmarks, embeddings, *, match_cosine, source_cosine,
                                    match_motion, source_motion):
    """Certify pairwise replacement for a joint cosine and landmark gate.

    A reference that meets the stronger source gate for a bank member will
    meet the match gate for every representative connected to that member.
    Motion values are scalar or in left eye, right eye, nose, mouth, jaw order.
    This certificate concerns the supplied measurements.
    """
    marks, vectors = _portrait_arrays(landmarks, embeddings)
    match = np.asarray(match_motion, dtype=np.float64)
    source = np.asarray(source_motion, dtype=np.float64)
    shapes = ((), (len(_FACIAL_REGIONS),))
    if (not -1. <= match_cosine <= source_cosine <= 1.
            or match.shape not in shapes or source.shape not in shapes
            or not np.isfinite(match).all() or not np.isfinite(source).all()
            or np.any(source < 0.) or np.any(source > match)):
        raise ValueError("Expected finite cosine and motion limits with a stronger source gate")
    slack = np.broadcast_to(match - source, (len(_FACIAL_REGIONS),))
    vectors = vectors / np.linalg.norm(vectors, axis=1, keepdims=True)
    # An angular margin gives a chord bound. Measuring the chord directly
    # keeps very close but unequal vectors distinguishable even at zero slack.
    angle = np.arccos(match_cosine) - np.arccos(source_cosine)
    chord = np.nextafter(2. * np.sin(.5 * angle), 0.)
    neighbours = np.eye(len(marks), dtype=bool)
    for i in range(len(marks) - 1):
        differences = vectors[i + 1:] - vectors[i]
        inside = (np.linalg.norm(differences, axis=1) <= chord if chord
                  else np.all(differences == 0., axis=1))
        eligible = np.flatnonzero(inside) + i + 1
        for (first, last), limit in zip(_FACIAL_REGIONS, slack, strict=True):
            motion = marks[eligible, first:last] - marks[i, first:last]
            within = (np.linalg.norm(motion, axis=-1).mean(axis=1) <= limit if limit
                      else np.all(motion == 0., axis=(1, 2)))
            eligible = eligible[within]
        neighbours[i, eligible] = True
        neighbours[eligible, i] = True
    return neighbours


def embedding_cover(embeddings, budget, start=0, radius=0.0, *, retained=None):
    """Return farthest-first indices and worst bank distance after each addition.

    The radius is measured over this bank. Seed from start, or extend a set of
    retained unit vectors that do not consume budget. Only new indices are
    returned. If another centre is required, the new centres plus the farthest
    member give a packing witness. Half that radius lower-bounds the optimal
    radius with the same number of additions and the same retained centres.
    """
    points = np.asarray(embeddings, dtype=np.float64)
    if (points.ndim != 2 or not all(points.shape) or not np.isfinite(points).all()
            or not np.allclose(np.linalg.norm(points, axis=1), 1., atol=1e-5, rtol=0.)):
        raise ValueError("Expected a nonempty matrix of unit-length portrait embeddings")
    if (isinstance(budget, bool) or not isinstance(budget, Integral) or budget < 1
            or isinstance(start, bool) or not isinstance(start, Integral) or not 0 <= start < len(points)):
        raise ValueError("Expected a positive budget and a valid starting index")
    if not np.isfinite(radius) or radius < 0:
        raise ValueError("Expected a finite nonnegative radius")

    nearest = np.full(len(points), np.inf)

    def measure(vector):
        delta = points - vector
        squared = np.einsum("ij,ij->i", delta, delta)
        np.minimum(nearest, squared, out=nearest)

    selected, radii = [], []
    center = int(start)
    if retained is not None:
        previous = np.asarray(retained, dtype=np.float64)
        if (previous.ndim != 2 or not len(previous) or previous.shape[1] != points.shape[1]
                or not np.isfinite(previous).all()
                or not np.allclose(np.linalg.norm(previous, axis=1), 1., atol=1e-5, rtol=0.)):
            raise ValueError("Expected retained unit-length vectors in the same embedding space")
        for vector in previous:
            measure(vector)
        center = int(np.argmax(nearest))
        if np.sqrt(nearest[center]) <= radius:
            return selected, radii

    for _ in range(min(budget, len(points))):
        measure(points[center])
        selected.append(center)
        center = int(np.argmax(nearest))
        measured = float(np.sqrt(nearest[center]))
        radii.append(measured)
        if measured <= radius:
            break
    return selected, radii


def stratified_minimax_cover(distances, strata, budget, *, minimum_per_stratum=1):
    """Find the smallest worst distance to a representative in the same stratum.

    Rows are selectable representatives and columns are members to cover.
    This exact search is for small banks. Among equal radii it minimizes the
    mean distance, then breaks ties by bank order.
    """
    values = np.asarray(distances, dtype=np.float64)
    labels = np.asarray(strata)
    if (values.ndim != 2 or not len(values) or values.shape[0] != values.shape[1]
            or not np.isfinite(values).all() or np.any(values < 0)
            or np.any(np.diag(values) != 0)):
        raise ValueError("Expected a square nonnegative distance matrix with a zero diagonal")
    size = len(values)
    if labels.shape != (size,) or labels.dtype.kind not in "iuUS":
        raise ValueError("Expected one integer or string stratum per bank member")
    unique, membership = np.unique(labels, return_inverse=True)
    groups = [np.flatnonzero(membership == i) for i in range(len(unique))]
    if (isinstance(budget, bool) or not isinstance(budget, Integral)
            or isinstance(minimum_per_stratum, bool) or not isinstance(minimum_per_stratum, Integral)
            or minimum_per_stratum < 1 or budget > size or budget < minimum_per_stratum * len(groups)
            or any(len(members) < minimum_per_stratum for members in groups)):
        raise ValueError("The budget must allow the requested number of representatives in every stratum")

    local = []
    maximum = budget - minimum_per_stratum * (len(groups) - 1)
    for members in groups:
        block = values[np.ix_(members, members)]
        by_count = {}
        for count in range(minimum_per_stratum, min(len(members), maximum) + 1):
            options = []
            for centers in combinations(range(len(members)), count):
                nearest = block[list(centers)].min(axis=0)
                options.append((float(nearest.max()), float(nearest.sum()),
                                tuple(int(members[i]) for i in centers)))
            by_count[count] = options
        local.append(by_count)

    minima = [{count: min(option[0] for option in options) for count, options in group.items()}
              for group in local]
    allocations = [(max(group[count] for group, count in zip(minima, counts, strict=True)), counts)
                   for counts in product(*minima) if sum(counts) == budget]
    radius = min(value for value, _ in allocations)
    best = []
    for counts in (counts for bound, counts in allocations if bound == radius):
        pieces = [min((amount, indices) for distance, amount, indices in group[count]
                      if distance <= radius)
                  for group, count in zip(local, counts, strict=True)]
        best.append((sum(amount for amount, _ in pieces),
                     tuple(sorted(index for _, indices in pieces for index in indices))))
    total, chosen = min(best)
    return chosen, radius, total / size


def _facility_inputs(affinities, weights):
    values = np.asarray(affinities, dtype=np.float64)
    mass = np.asarray(weights, dtype=np.float64)
    if (values.ndim != 2 or not all(values.shape) or not np.isfinite(values).all()
            or values.min() < 0 or values.max() > 1):
        raise ValueError("Expected a nonempty matrix of finite affinities in [0, 1]")
    if (mass.shape != (values.shape[1],) or not np.isfinite(mass).all()
            or mass.min() < 0 or not np.isfinite(mass.sum()) or mass.sum() <= 0):
        raise ValueError("Expected one nonnegative weight per member and positive finite total mass")
    return values, mass / mass.sum()


def weighted_facility_cover(affinities, weights, budget, *, initial=(), groups=None):
    """Greedily cover a finite weighted bank by maximum per-member affinity.

    Rows are selectable representatives and columns are members to cover.
    Affinities can include a quality factor for each representative. Initial
    indices form an optional prefix, and neither index nor utility is repeated.
    With groups, at most one row for each group is selected.
    The reported objective measures this bank in the supplied affinity only.
    """
    values, mass = _facility_inputs(affinities, weights)
    fixed = tuple(initial)
    if isinstance(budget, bool) or not isinstance(budget, Integral) or budget < 1:
        raise ValueError("Expected a positive integer budget")
    if (len(fixed) > budget or any(isinstance(i, bool) or not isinstance(i, Integral)
                                   or not 0 <= i < values.shape[0] for i in fixed)
            or len(set(fixed)) != len(fixed)):
        raise ValueError("Initial indices must be distinct and within the candidate bank and budget")
    group_count = values.shape[0]
    if groups is not None:
        labels = np.asarray(groups)
        if labels.shape != (values.shape[0],) or labels.dtype.kind not in 'iuUS':
            raise ValueError("Expected one integer or string group identifier per row")
        unique, membership = np.unique(labels, return_inverse=True)
        group_count = len(unique)
        if len(set(membership[list(fixed)])) != len(fixed):
            raise ValueError("Initial representatives must belong to distinct groups")

    selected, objectives = [], []
    covered = np.zeros_like(mass)
    available = np.ones(values.shape[0], dtype=bool)
    for step in range(min(budget, group_count)):
        if step < len(fixed):
            index = int(fixed[step])
        else:
            gains = np.maximum(values - covered, 0.) @ mass
            gains[~available] = -np.inf
            index = int(np.argmax(gains))
        selected.append(index)
        if groups is None:
            available[index] = False
        else:
            available[membership == membership[index]] = False
        np.maximum(covered, values[index], out=covered)
        objectives.append(float(covered @ mass))
    return selected, objectives


def weighted_threshold_cover(distances, weights, budget, *, radius, conflicts, start=0):
    """Greedily cover weighted members within a fixed joint distance.

    Each row represents a selectable candidate and each column a member of
    the bank. The symmetric conflict matrix excludes near-duplicate choices.
    Ties in newly covered mass prefer reduced mean distance, then row order.
    """
    costs = np.asarray(distances, dtype=np.float64)
    mass = np.asarray(weights, dtype=np.float64)
    blocked = np.asarray(conflicts)
    if (costs.ndim != 2 or not all(costs.shape) or not np.isfinite(costs).all()
            or np.any(costs < 0) or mass.shape != (costs.shape[1],) or not np.isfinite(mass).all()
            or np.any(mass < 0) or not np.isfinite(mass.sum()) or mass.sum() <= 0):
        raise ValueError("Expected nonnegative distances and finite weights with positive total mass")
    if (blocked.shape != (len(costs), len(costs)) or blocked.dtype != np.bool_
            or not np.array_equal(blocked, blocked.T)):
        raise ValueError("Expected a symmetric boolean conflict matrix for the candidates")
    if (isinstance(budget, bool) or not isinstance(budget, Integral) or budget < 1
            or isinstance(start, bool) or not isinstance(start, Integral) or not 0 <= start < len(costs)
            or not np.isfinite(radius) or radius < 0):
        raise ValueError("Expected a positive budget, an in-range start and a nonnegative radius")

    mass = mass / mass.sum()
    within = costs <= radius
    available = np.ones(len(costs), dtype=bool)
    nearest = np.full(costs.shape[1], np.inf)
    covered = np.zeros(costs.shape[1], dtype=bool)
    selected, objectives = [], []
    index = int(start)
    for _ in range(min(budget, len(costs))):
        selected.append(index)
        available[index] = False
        available &= ~blocked[index]
        np.minimum(nearest, costs[index], out=nearest)
        covered |= within[index]
        objectives.append(float(covered @ mass))
        eligible = np.flatnonzero(available)
        if not len(eligible) or len(selected) == budget:
            break
        new_mass = within[:, ~covered] @ mass[~covered]
        distance_gain = np.maximum(nearest - costs, 0.) @ mass
        order = np.lexsort((eligible, -distance_gain[eligible], -new_mass[eligible]))
        index = int(eligible[order[0]])
    return selected, objectives


def weighted_embedding_cover(embeddings, weights, budget, *, radius, start=0):
    """Select cosine-separated representatives without a square float matrix.

    At the radius boundary, a candidate can represent another member and can
    still be chosen separately. Ties favor distance reduction and bank order.
    """
    points = np.asarray(embeddings, dtype=np.float64)
    mass = np.asarray(weights, dtype=np.float64)
    if (points.ndim != 2 or not all(points.shape) or not np.isfinite(points).all()
            or not np.allclose(np.linalg.norm(points, axis=1), 1., atol=1.e-5, rtol=0.)):
        raise ValueError("Expected a nonempty matrix of unit-length portrait embeddings")
    total = mass.sum()
    if (mass.shape != (len(points),) or np.any(mass < 0) or not np.isfinite(mass).all()
            or not np.isfinite(total) or total <= 0):
        raise ValueError("Expected nonnegative member weights with a positive finite sum")
    if (isinstance(budget, bool) or not isinstance(budget, Integral) or budget < 1
            or isinstance(start, bool) or not isinstance(start, Integral) or not 0 <= start < len(points)
            or not np.isfinite(radius) or radius < 0):
        raise ValueError("Expected a positive budget, a valid starting index, and a nonnegative radius")

    mass = mass / total
    nearest = np.full(len(points), np.inf)
    available = np.ones(len(points), dtype=bool)
    covered = np.zeros(len(points), dtype=bool)
    selected, objectives = [], []
    index = int(start)
    for _ in range(min(budget, len(points))):
        distance = np.clip(1. - (points[index:index + 1] @ points.T)[0], 0., 2.)
        distance[index] = 0.
        selected.append(index)
        available &= distance >= radius
        available[index] = False
        np.minimum(nearest, distance, out=nearest)
        covered |= distance <= radius
        objectives.append(float(covered @ mass))
        eligible = np.flatnonzero(available)
        if not len(eligible) or len(selected) == budget:
            break

        uncovered_mass = mass[~covered]
        best = (-np.inf, -np.inf, -len(points))
        for offset in range(0, len(eligible), 128):
            rows = eligible[offset:offset + 128]
            costs = np.clip(1. - points[rows] @ points.T, 0., 2.)
            costs[np.arange(len(rows)), rows] = 0.
            gain = (costs[:, ~covered] <= radius) @ uncovered_mass
            contenders = np.flatnonzero(gain == gain.max())
            reduction = np.maximum(nearest - costs[contenders], 0.) @ mass
            winner = int(np.argmax(reduction))
            row = int(contenders[winner])
            best = max(best, (gain[row], reduction[winner], -int(rows[row])))
        index = -best[2]
    return selected, objectives


def expand_representative_order(representatives, membership, *, preference=None):
    """Return every candidate, starting with representatives in their given order.

    Membership stores one position in representatives for each candidate.
    After the representatives, visit each group once per round. Within a
    group, lower preference comes first, with candidate index breaking ties.
    """
    centers = np.asarray(representatives)
    groups = np.asarray(membership)
    if (centers.ndim != 1 or not len(centers) or centers.dtype.kind not in "iu"
            or groups.ndim != 1 or groups.dtype.kind not in "iu" or not len(groups)
            or np.any(centers < 0) or np.any(centers >= len(groups))
            or len(np.unique(centers)) != len(centers)
            or np.any(groups < 0) or np.any(groups >= len(centers))):
        raise ValueError("Expected unique representatives and one valid group per candidate")
    centers = centers.astype(np.intp, copy=False)
    groups = groups.astype(np.intp, copy=False)
    if preference is None:
        priority = np.zeros(len(groups), dtype=np.float64)
    else:
        priority = np.asarray(preference, dtype=np.float64)
        if priority.shape != groups.shape or not np.isfinite(priority).all():
            raise ValueError("Expected one finite preference per candidate")

    pending = np.ones(len(groups), dtype=bool)
    pending[centers] = False
    candidates = np.flatnonzero(pending)
    grouped = candidates[np.lexsort((candidates, priority[candidates], groups[candidates]))]
    sizes = np.bincount(groups[grouped], minlength=len(centers))
    offsets = np.repeat(np.cumsum(sizes) - sizes, sizes)
    rounds = np.arange(len(grouped)) - offsets
    interleaved = grouped[np.lexsort((groups[grouped], rounds))]
    return np.concatenate((centers, interleaved))


def certified_threshold_cover(neighbours, *, initial=()):
    """Return a full finite cover and witnesses requiring separate representatives.

    Rows are possible representatives and columns are bank members. Witnesses
    lie outside the initial cover and have pairwise disjoint representative
    sets. The initial prefix plus the witnesses lower-bound the budget; the
    returned full cover supplies an upper bound.
    """
    cover = np.asarray(neighbours)
    if (cover.ndim != 2 or not len(cover) or cover.shape[0] != cover.shape[1]
            or cover.dtype != np.bool_ or not np.diag(cover).all()):
        raise ValueError('Expected a square boolean cover with self-coverage')
    count = len(cover)
    fixed = tuple(initial)
    if (any(isinstance(i, bool) or not isinstance(i, Integral) or not 0 <= i < count for i in fixed)
            or len(set(fixed)) != len(fixed)):
        raise ValueError('Expected distinct initial representatives from the same bank')

    covered = cover[list(fixed)].any(axis=0)
    uncovered = np.flatnonzero(~covered)
    remaining = cover[:, uncovered]
    # The scarcest members are likely to require distinct representatives.
    choices = remaining.sum(axis=0)
    gains = remaining.sum(axis=1)
    del remaining
    ordered = uncovered[np.argsort(choices, kind='stable')]
    witness = []
    used = np.zeros(count, dtype=bool)
    for member in ordered:
        support = cover[:, member]
        if not np.any(used & support):
            witness.append(int(member))
            used |= support

    selected = list(fixed)
    while not covered.all():
        candidate = int(np.argmax(gains))
        selected.append(candidate)
        gained = cover[candidate] & ~covered
        covered |= gained
        gains -= cover[:, gained].sum(axis=1)
    return selected, witness


def best_facility_pair(affinities, weights):
    """Return a pair that maximizes weighted maximum affinity over this bank."""
    values, mass = _facility_inputs(affinities, weights)
    if len(values) == 1:
        return [0], float(values[0] @ mass)
    best, pair = -np.inf, []
    for i, row in enumerate(values[:-1]):
        candidates = np.maximum(row, values[i+1:]) @ mass
        j = int(np.argmax(candidates))
        if candidates[j] > best:
            best, pair = float(candidates[j]), [i, i+1+j]
    return pair, best
