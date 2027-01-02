"""Combine independently rendered hypotheses without a 16-image selection limit."""
from math import fsum, isfinite
from portrait_complement_1117 import evidence


def portfolio(values, links, budget=100000):
    """Maximize cardinality then evidence. Missing edges do not imply equivalence."""
    if not values or budget < 1 or any(v is not None and not isfinite(v) for v in values):
        raise ValueError('invalid evidence or search budget')
    adj = [set() for _ in values]
    for i, j in links:
        if not 0 <= i < j < len(adj):
            raise ValueError('expected ordered indices')
        adj[i].add(j)
        adj[j].add(i)
    eligible = {i for i, v in enumerate(values) if v is not None}
    order = sorted(eligible, key=lambda i: (-values[i], i))

    def extend(chosen):
        group = list(chosen)
        for i in order:
            if all(j in adj[i] for j in group):
                group.append(i)
        return sorted(group)

    def key(group):
        return len(group), fsum(values[i] for i in group)

    best = extend([])
    stack = [([], eligible)]
    visited = 0
    while stack and visited < budget:
        chosen, pool = stack.pop()
        visited += 1
        if not pool:
            if key(chosen) > key(best):
                best = sorted(chosen)
            continue
        # Independent color classes bound the number of mutually distinct additions.
        classes = []
        for i in order:
            if i not in pool:
                continue
            for color in classes:
                if adj[i].isdisjoint(color):
                    color.add(i)
                    break
            else:
                classes.append({i})
        if len(chosen) + len(classes) < len(best):
            continue
        if len(chosen) + len(classes) == len(best):
            upper = fsum([values[j] for j in chosen] +
                         [max(values[j] for j in color) for color in classes])
            if upper <= key(best)[1]:
                continue
        i = min(pool, key=lambda j: (-len(adj[j] & pool), -values[j], j))
        stack.append((chosen, pool - {i}))
        stack.append((chosen + [i], pool & adj[i]))
    best = extend(best)
    blockers = {i: [j for j in best if j not in adj[i]] for i in eligible.difference(best)}
    return dict(ids=best, blockers=blockers, exact=not stack, visited=visited)


def combine(raw, clean, bank, cal, detect, vectors):
    """Score each render once, then check every eligible cross-batch pair."""
    from portrait_display_probes_1115 import assess, byte
    from portrait_shape_veto_1043 import distance, layout
    from portrait_aligned_novelty_1020 import distinct
    from portrait_retain_anchor import distinct_views

    rows, links = [], []
    for start in range(0, len(bank), 16):
        part = assess(raw, clean, bank[start:start+16], cal, detect, vectors)
        rows.extend(part['rows'])
        links.extend((i+start, j+start) for i, j in part['links'])
    initial = evidence(rows)
    values = guard(raw, bank, rows, initial)
    different = distinct_views(bank, byte(clean))
    maps = {j: layout(bank[j]) for j, v in enumerate(initial) if v is not None}
    for i in maps:
        for j in maps:
            if (i//16 < j//16 and distance(maps[i], maps[j]) > .20
                    and different(i, j) and distinct(bank[i], bank[j])):
                links.append((i, j))
    return dict(rows=rows, values=values, links=links, **rank(rows, values, links))


def rank(rows, values, links):
    """Keep lower-quality but distinct proposals available for separate review."""
    result = portfolio(values, links)
    edges = set(map(tuple, links))
    reserve = [v if values[i] is None and all((min(i, j), max(i, j)) in edges
                                              for j in result['ids']) else None
               for i, v in enumerate(evidence(rows))]
    result['review'] = portfolio(reserve, links)
    return result


def render_bank(raw, generate):
    """Separate mirroring from contrast compensation for each exposure."""
    import numpy as np
    from portrait_edge_support_1134 import chromatic_views, moderated, exposure_pairs
    from portrait_screen_carriers_1131 import display, remove_lines

    bank = []
    for src, alt in exposure_pairs(raw):
        for q, flip in ((src, False), (alt, True), (src, True), (alt, False)):
            result = generate(q[:, ::-1].copy() if flip else q)
            if flip:
                result = result[:, ::-1].copy()
            bank.append(remove_lines(display(result)))
    for q in moderated(raw) + chromatic_views(raw):
        bank.append(remove_lines(display(generate(q))))
    return np.stack(bank)


def infer(raw, generators, cal, detect, vectors):
    import numpy as np
    from portrait_screen_carriers_1131 import condition
    bank = np.concatenate([render_bank(raw, generate) for generate in generators])
    report = combine(raw, condition(raw)[0], bank, cal, detect, vectors)
    return [bank[i] for i in report['ids']], report


def structure(pic):
    """Measure coherent fine contours at facial landmarks against cheek clutter."""
    import cv2
    import numpy as np
    from portrait_display_probes_1115 import gray, smooth
    y = smooth(gray(pic), 1.)
    dx = cv2.Sobel(y, cv2.CV_32F, 1, 0)
    dy = cv2.Sobel(y, cv2.CV_32F, 0, 1)
    trace = smooth(dx*dx + dy*dy, 4.)
    strength = np.hypot(smooth(dx*dx - dy*dy, 4.), smooth(2*dx*dy, 4.))
    focus = np.sqrt(strength) * strength / (trace + 1.)
    parts = [focus[v-21:v+21, u-34:u+34] for u, v in ((193,238),(319,238),(256,373))]
    cheeks = np.stack([focus[278:343,143:208], focus[278:343,304:369]])
    detail = gray(pic) - y
    noise = np.stack([detail[278:343,143:208], detail[278:343,304:369]])
    return float(np.median([np.percentile(x, 90) for x in parts]) /
                 (np.percentile(cheeks, 90) + 4. + 16.*np.median(np.abs(noise))))


def guard(raw, bank, rows, values):
    """Suppress clutter and lost chroma before counting distinct appearances."""
    import numpy as np

    def color(x):
        roi = x[190:390, 145:367].astype('f')
        return np.median(roi - roi.mean(axis=2, keepdims=True), axis=(0, 1))

    source = color(raw)
    power = float(source @ source)
    scores = []
    for row, v, x in zip(rows, values, bank, strict=True):
        row['structure'] = structure(x)
        row['color_support'] = float(color(x) @ source / max(1., power))
        if v is None or (power > 400 and row['color_support'] < .5):
            scores.append(None)
        else:
            scores.append(v + .5*row['detector'])
    peak = max((r['structure'] for r, s in zip(rows, scores) if s is not None), default=0.)
    return [s if r['structure'] >= peak*2/3 else None for r, s in zip(rows, scores)]