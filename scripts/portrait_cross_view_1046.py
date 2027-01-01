"""Cross-check direct and color-normalized single-image proposals."""
import numpy as np

from portrait_coherent_edge_1044 import neutral_candidates, relight
from portrait_exposure_replay_1038 import screen


def expand(raw, bank, ids, decode, calibration, detect):
    """A prior result can gain extra views only when each is pairwise distinct."""
    if not all(type(i) is int and 0 <= i < len(bank) for i in ids) or len(set(ids)) != len(ids):
        raise ValueError("invalid existing selection")
    extra = relight(raw, neutral_candidates(raw, decode))
    pics = np.concatenate([bank[ids], extra])
    rec = screen(raw, pics, calibration, detect, shape_cutoff=.16)
    # Preserve the established views, including their order.
    keep = list(range(len(ids)))
    edges = {tuple(pair) for pair in rec['links']}
    for i in keep:
        if not eligible(rec['rows'][i]) or any((j, i) not in edges for j in keep if j < i):
            raise ValueError("inconsistent original screen")
    for j in sorted(range(len(ids), len(pics)),
                    key=lambda j: -rec['rows'][j]['eye']-rec['rows'][j]['train']):
        if eligible(rec['rows'][j]) and all(tuple(sorted((k,j))) in edges for k in keep):
            keep.append(j)
    rec['ids'] = keep
    return pics, rec


def eligible(row):
    return (row['clear'] and row['detector'] >= .32
            and min(row['eye'], row['train']) >= .55)