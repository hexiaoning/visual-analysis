"""Learn marginal reference coverage across portrait restoration families."""
import numpy as np

# Keep original pixels out of the candidate set.
SLOTS = ((955, 1), (955, 2), (955, 3), (955, 4),
         (956, 2), (956, 4), (957, 2), (957, 4),
         (959, 2), (959, 3), (959, 4), (959, 5),
         (960, 2), (960, 3), (960, 4), (960, 5))


def features(records):
    """Use only measurements computable before opening any references."""
    root = records[955]
    e = np.maximum(.001, root['edge'][:2])
    motion = np.asarray(root['motion'])
    context = np.array([np.log(e[0]), np.log(e[1]/e[0]), root['fit'][1],
                        np.log1p(root['rms']), np.linalg.norm(motion[:2]),
                        np.linalg.norm(motion[2:])])
    rows = []
    for index, (family, j) in enumerate(SLOTS):
        r = records[family]
        fit = float(r['fit'][j])
        energy = r['edge'][j]/e[0]
        z = np.array([fit, (1.-fit)**.5 if fit < 1 else 0., np.log(max(.01, energy)),
                      abs(np.log(max(.01, energy)/1.2))])
        slot = np.eye(len(SLOTS))[index]
        rows.append(np.r_[slot, z, np.outer(z, context).ravel(), np.outer(slot, context).ravel()])
    return np.stack(rows)


def train(data, hits):
    """Fit relative scores and incremental utility beyond the strongest fixed gain."""
    if (data.ndim != 3 or len(data) == 0 or data.shape[1] != len(SLOTS)
            or hits.shape != (*data.shape[:2], 4) or hits.dtype != bool
            or not np.isfinite(data).all()):
        raise ValueError("Expected grouped features and four binary outcomes per candidate")
    y = np.stack([hits.mean(-1), (hits & ~hits[:, 3:4]).mean(-1)], -1)
    x = data-data.mean(1, keepdims=True)
    scale = np.maximum(.05, x.std((0, 1)))
    a = (x/scale).reshape(-1, x.shape[-1])
    b = (y-y.mean(1, keepdims=True)).reshape(-1, 2)
    beta = np.linalg.solve(a.T@a+len(a)*.4*np.eye(a.shape[1]), a.T@b)
    return beta/scale[:, None]


def order(records, weights):
    """Keep the fixed anchor first, then balance coverage and absolute utility."""
    scores = features(records)@weights
    if scores.shape != (len(SLOTS), 2) or not np.isfinite(scores).all():
        raise ValueError("Invalid ranking model")
    usable = []
    for i, (family, j) in enumerate(SLOTS):
        r = records[family]
        if (r['fit'][j] >= .55 and r['edge'][j] >= .90*r['edge'][0]
                and not (family == 959 and r['peaks'][0][2] < .10)):
            usable.append(i)
    ranking = sorted(usable, key=lambda i: -scores[i, 0])
    extras = sorted((i for i in usable if i != 3),
                    key=lambda i: -scores[i, 1]-.08*scores[i, 0])
    return ranking, [3]+extras


def choose(ranking, distinct, limit=3):
    if not 1 <= limit <= len(SLOTS):
        raise ValueError("Invalid candidate count")
    kept = []
    for j in ranking:
        if j not in kept and all(distinct(j, i) for i in kept):
            kept.append(j)
            if len(kept) == limit:
                break
    return kept


def render(source, model, records, slots):
    """Rebuild a shortlist using only the observation and input-side parameters."""
    from portrait_motion_filter_955 import restore
    from portrait_flow_956 import descriptor, mode, warp
    from portrait_motion_basis_957 import field
    from portrait_ghost_958 import displacement, split
    from portrait_kernel_960 import inverse

    images, motion, _ = restore(source, model)
    outputs = list(images[1:])
    for family in (956, 957):
        if any(SLOTS[i][0] == family for i in slots):
            if family == 956:
                delta = mode(descriptor(source), model['descriptors'], model['trajectories'])
            else:
                delta = field(source, motion, model['modes'])
            outputs.extend([warp(images[3], -delta), warp(images[3], delta)])
        else:
            outputs.extend([None, None])
    if any(SLOTS[i][0] == 959 for i in slots):
        dx, dy, strength = records[959]['peaks'][0]
        if strength >= .10:
            flow = displacement(source, dx, dy)
            outputs.extend(split(source, flow))
            outputs.extend(split(images[1], flow))
        else:
            outputs.extend([source, source, images[1], images[1]])
    else:
        outputs.extend([None]*4)
    for i, spec in enumerate(records[960]['specs'], 12):
        outputs.append(inverse(source, spec)[0] if i in slots else None)
    return np.stack([outputs[j] for j in slots])


def shortlist(source, model, records, ranking):
    from portrait_retain_anchor import distinct_views
    ids = ranking[:6]
    pics = render(source, model, records, ids)
    keep = choose(range(len(ids)), distinct_views(pics, source))
    return pics, keep


def predict(source, model, weights):
    """Uncached single-frame path; only fixed parameters accompany the input."""
    from portrait_branches import measured_features
    from portrait_guided_phase import edge_strength
    from portrait_motion_filter_955 import restore
    from portrait_flow_956 import candidates as flow
    from portrait_motion_basis_957 import candidates as basis
    from portrait_long_959 import candidates as exposure
    from portrait_kernel_960 import candidates as kernel

    records, images = {}, {}
    for index, generator in ((955, restore), (956, flow), (957, basis)):
        pics, motion, rms = generator(source, model)
        f = measured_features(pics, np.ones((512, 512), 'f'))
        records[index] = dict(motion=motion, rms=rms, fit=f@f[0],
                              edge=[edge_strength(q) for q in pics])
        images[index] = pics
    images[959], records[959] = exposure(source)
    images[960], records[960] = kernel(source)
    _, ranking = order(records, weights)
    slots = ranking[:6]
    pics = np.stack([images[SLOTS[j][0]][SLOTS[j][1]] for j in slots])
    from portrait_retain_anchor import distinct_views
    keep = choose(range(len(slots)), distinct_views(pics, source))
    return pics, keep, slots