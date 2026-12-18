"""Exchange complete image hypotheses, with a bound for unseen references.

For a whole-face score E=max(geometry, aligned texture) the returned B ensures
min_selected E² <= 2 min_eligible E² + B². This bounds *selection loss* only.
A bad generator can meet it without generating a single match.
"""
import numpy as np

from portrait_appearance_radius import TOLERANCES
from portrait_path_cover import geometry, mask
from portrait_texture_alignment import descriptors


def features(pictures, points):
    """Geometry in tolerance units and squared texture displacement bounds."""
    g = geometry(np.float32(points))/(TOLERANCES[1]*np.sqrt(6.))
    t = np.stack([descriptors(p) for p in pictures]).astype(np.float64)
    if len(t) != len(g):
        raise ValueError("Missing candidates")
    # Mean squared band difference for every one-pixel translation. Use the
    # same translation that is optimal for the omitted candidate, in both
    # directions. Twice its squared displacement bounds the texture penalty.
    gram = t.transpose(1, 0, 2)
    gram = (gram @ gram.transpose(0, 2, 1))/(t.shape[2]*TOLERANCES[0]**2)
    diag = np.diagonal(gram, axis1=1, axis2=2)
    dist = np.maximum(0., diag[:, :, None]+diag[:, None, :]-2*gram)
    t = dist.max(0)+dist[4]
    np.fill_diagonal(t, 0.)
    return g, np.maximum(t, t.T)


def envelope(delta, threshold=None):
    """Bracket sup_z min_j (||z-d_j||²-2||z||²), for arbitrary reference z.

    For any distribution w over representatives, replacing min by its
    weighted average and maximizing over z gives the certified upper
    bound sum(w_j ||d_j||²) + ||sum(w_j d_j)||². The maximizing z gives
    a lower bound. An unfinished convex solve must never imply infeasibility.
    """
    x = np.asarray(delta, float)
    if x.ndim != 2 or not len(x) or not x.shape[1] or not np.isfinite(x).all():
        raise ValueError("Expected finite representative offsets")
    norm = np.einsum('ij,ij->i', x, x)
    w = np.zeros(len(x))
    w[norm.argmin()] = 1.
    for step in range(256):
        center = w@x
        slope = norm+2*(x@center)
        j = int(slope.argmin())
        sq = center@center
        lower, upper = slope[j]-sq, w@norm+sq
        if (upper-lower <= 1.e-10*(1.+upper) or step == 255 or
                (threshold is not None and (lower > threshold or upper <= threshold))):
            break
        i = np.where(w > 0., slope, -np.inf).argmax()
        diff = x[i]-x[j]
        amount = min(w[i], (slope[i]-slope[j])/max(2*(diff@diff), 1.e-30))
        w[i] -= amount
        w[j] += amount
    return float(lower), float(upper), -center, w


def _bits(m):
    while m:
        bit = m & -m
        yield bit.bit_length()-1
        m ^= bit


class _Limit(Exception):
    pass


def _cover(costs, cutoff, allowed, edges, budget, prefer, work, exact=True):
    """Exact finite-witness decision. Branch on the most constrained row."""
    needs = {mask(row) & allowed for row in costs <= cutoff}
    if 0 in needs:
        return None
    rows = []
    for a in sorted(needs, key=lambda s: (s.bit_count(), s)):
        if not any(a & b == b for b in rows):
            rows.append(a)
    hits = [sum(1 << i for i, a in enumerate(rows) if a >> j & 1)
            for j in range(len(edges))]

    def visit(open_rows, pool, remaining):
        work[0] -= 1
        if work[0] < 0:
            raise _Limit
        if not open_rows and not exact:
            return ()
        if not remaining:
            return None if open_rows else ()
        if exact and pool.bit_count() < remaining:
            return None
        # Also find a clique completion when every coverage row is met.
        pick = pool
        disjoint = used = 0
        for i in _bits(open_rows):
            v = rows[i] & pool
            if not v:
                return None
            if not v & used:
                used |= v
                disjoint += 1
                if disjoint > remaining:
                    return None
            if v.bit_count() < pick.bit_count():
                pick = v
        def priority(j):
            return (-(hits[j] & open_rows).bit_count(), j not in prefer,
                    -(edges[j] & pool).bit_count(), j)
        for j in sorted(_bits(pick), key=priority):
            pool ^= 1 << j
            rest = visit(open_rows & ~hits[j], pool & edges[j], remaining-1)
            if rest is not None:
                return (j,)+rest
        return None

    return visit((1 << len(rows))-1, allowed, budget)


def certify(x, texture, allowed, ids, bound):
    """Return a checkable convex certificate or strict separating queries."""
    cert, cuts = [], []
    for i in _bits(allowed):
        usable = [j for j in ids if texture[i, j] <= bound]
        d = x-x[i]
        sq = np.einsum('ij,ij->i', d, d)
        if not usable:
            cuts.append(np.maximum(texture[i], sq))
            continue
        low, high, z, w = envelope(d[usable], bound)
        if high <= bound:
            support = np.flatnonzero(w)
            cert.append(dict(target=i, ids=[usable[j] for j in support],
                             weights=w[support].tolist(), geometry=high))
        elif low > bound:
            cuts.append(np.maximum(texture[i], sq-2*(d@z)-z@z))
        else:
            # Only an actual lower witness can exclude a set.
            return None, []
    return (None, cuts) if cuts else (cert, [])


def solve(geometry6, texture, graph, previous, *, nodes=50000, rounds=72, exact=True):
    """Minimize a uniform bound at the original display count or below it."""
    x = np.asarray(geometry6, float)
    t = np.asarray(texture, float)
    e = np.asarray(graph['edges'])
    keep = np.array([r['eligible'] for r in graph['diagnostics']])
    old = list(previous)
    if (x.ndim != 2 or x.shape[1] != 6 or not 1 <= len(x) <= 160
            or not np.isfinite(x).all() or np.abs(x).max() > 1.e6
            or t.shape != (len(x), len(x)) or not np.isfinite(t).all()
            or not np.allclose(t, t.T, rtol=0, atol=1.e-9) or t.min() < 0.
            or t.diagonal().any() or e.shape != t.shape or e.dtype != bool
            or not np.array_equal(e, e.T) or e.diagonal().any()
            or keep.shape != (len(x),) or keep.dtype != bool or not old
            or any(type(i) is not int or not 0 <= i < len(x) or not keep[i] for i in old)
            or len(set(old)) != len(old) or any(not e[i,j] for i in old for j in old if i != j)
            or type(nodes) is not int or nodes < 1 or type(rounds) is not int or rounds < 1
            or type(exact) is not bool):
        raise ValueError("Invalid gallery, quality flags or display graph")
    t = np.maximum(t, t.T)
    allowed = mask(keep)
    edges = [mask(row) for row in e]
    d = np.sum((x[:, None]-x)**2, axis=2)
    costs = np.maximum(d, t)[keep]
    # Each nearest neighbor alone provides a conservative initial certificate.
    initial = np.maximum(2*d, t)[keep][:, old].min(1).max()
    upper = float(initial*(1.+1.e-10)+1.e-10)
    proof, _ = certify(x, t, allowed, old, upper)
    if proof is None:
        raise ArithmeticError("Initial certificate failed")
    # Tighten the incumbent using exactly the same criterion as a new gallery.
    floor = 0.
    for _ in range(16):
        trial = (floor+upper)*.5
        cert, cuts = certify(x, t, allowed, old, trial)
        if cert is not None:
            upper, proof = trial, cert
        elif cuts:
            floor = trial
            costs = np.vstack((costs, cuts))
        else:
            break
    incumbent = upper
    best, lower, work = old, 0., [nodes]
    state = 'rounds'
    for _ in range(rounds):
        if upper-lower <= max(.00001, upper*.001):
            state = 'converged'
            break
        trial = (lower+upper)*.5
        try:
            choice = _cover(costs, trial, allowed, edges, len(old), set(old), work, exact)
        except _Limit:
            state = 'nodes'
            break
        if choice is None:
            lower = trial
            continue
        if not exact:
            # Any compatible addition preserves the proof. Prefer the largest
            # aggregate improvement over the eligible pool, not over the cuts.
            pool = allowed
            for j in choice:
                pool &= edges[j]
            direct = costs[:allowed.bit_count()]
            gap = direct[:, choice].min(1)
            while pool and len(choice) < len(old):
                def gain(j):
                    return (np.maximum(0., gap-direct[:, j]).sum(), j in old, -j)
                k = max(_bits(pool), key=gain)
                if gain(k)[0] <= 1.e-12:
                    break
                choice += (k,)
                pool &= edges[k]
                gap = np.minimum(gap, direct[:, k])
        cert, cuts = certify(x, t, allowed, choice, trial)
        if cert is not None:
            best = [i for i in old if i in choice]+[i for i in choice if i not in old]
            upper, proof = trial, cert
        elif cuts:
            costs = np.vstack((costs, cuts))
        else:
            state = 'precision'
            break
    return dict(ids=best, prior=old, bound=np.sqrt(upper), lower=np.sqrt(lower),
                initial=np.sqrt(incumbent), prior_lower=np.sqrt(floor), witnesses=len(costs), status=state,
                nodes=nodes-work[0], certificate=proof)


def exchange(pictures, points, graph, *, exact=True):
    edges = np.array(graph['edges'])
    # Alternative repairs of the same decode are mutually exclusive even
    # when they pass the ordinary pairwise distinctness test.
    sources = {}
    for k, step in enumerate(graph.get('steps', ()), graph.get('start', 0)):
        if 'decoded' in step and 'direct' in step and step.get('kind') in ('lips', 'contour'):
            for i in sources.setdefault(step['direct'], []):
                edges[i, k] = edges[k, i] = False
            sources[step['direct']].append(k)
    return solve(*features(pictures, points), dict(graph, edges=edges), graph['ids'], exact=exact)
