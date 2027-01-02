"""Arbitrate two single-exposure proposal banks without consulting target frames."""
from portrait_dense_supervision_1192 import select_visible, visible_regions


def choose(path, filters, support):
    """Indices 0..11 are temporal, 12..25 directional, 26 is the observed crop.

    Keep a coherent motion pair together. If motion is ambiguous, prefer
    the replay-ranked filter bank. Never mix untested cross-bank pairs.
    """
    ids = sorted(path["ids"])
    if (len(filters["rows"]) != 14 or len(set(ids)) != len(ids)
            or any(j < 0 or j >= 12 for j in ids) or (path["source"] and ids)):
        raise ValueError("Inconsistent proposal banks")
    if min(visible_regions(support)) < .5:
        return []
    if path["source"]:
        return [26]
    if len(ids) == 2 and ids[0] % 2 == 0 and ids[1] == ids[0]+1:
        return ids
    selected = select_visible(filters, support)
    return [12+j for j in selected] or ids


def extend(raw, pool, picks, extra):
    """Only add alternatives that pass all three novelty tests against every survivor."""
    import numpy as np
    from portrait_retain_anchor import distinct_views
    from portrait_aligned_novelty_1020 import distinct
    from portrait_shape_veto_1043 import filter_links

    if pool.shape != (26, 512, 512, 3) or pool.dtype != np.uint8:
        raise ValueError("Expected 26 aligned proposals")
    if raw.shape != pool.shape[1:] or raw.dtype != np.uint8:
        raise ValueError("Expected aligned input")
    if not picks or picks == [26]:
        return list(picks)
    if any(not 0 <= j < 26 for j in [*picks, *extra]):
        raise ValueError("Invalid proposal index")
    keep = list(picks)
    for j in extra:
        if j in keep:
            continue
        batch = pool[keep+[j]]
        different = distinct_views(batch, raw)
        edges = [(k, len(keep)) for k in range(len(keep))]
        if (all(different(a, b) and distinct(batch[a], batch[b]) for a, b in edges)
                and len(filter_links(batch, edges, .20)) == len(edges)):
            keep.append(j)
    return keep