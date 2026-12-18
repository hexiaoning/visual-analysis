"""Fixed and expandable appearance coverage from one aligned observation."""
import portrait_aperture_regression as aperture
import portrait_appearance_separation as selection
import portrait_spatial_code_fidelity as codebook
from portrait_preserve_candidates import expand

LABELS = aperture.LABELS+codebook.LABELS


def select(pics, infer):
    if len(pics) != len(LABELS):
        raise ValueError('Expected five GFPGAN and five CodeFormer candidates')
    graph = selection.choose(pics, infer)
    old = graph['core']
    good = [r['eligible'] for r in graph['diagnostics']]
    same = selection.representatives(good, graph['distances'], graph['edges'], len(old), exact=True)
    graph.update(old=old, equal=same, flexible=graph['ids'])
    graph['ids'] = expand(graph, original_count=len(aperture.LABELS))
    return graph


def predict(raw, bank, upsample, gfpgan, embeddings, encode, decode, infer):
    """Per-portrait input is the 32px observation. Models and banks are fixed."""
    parents = list(aperture.predict(raw, bank, upsample, gfpgan))
    other = codebook.predict(raw, parents[0], upsample, embeddings, encode, decode)
    pictures = parents+[p for p, _ in other]
    ids = select(pictures, infer)['ids']
    return [(LABELS[i], pictures[i]) for i in ids]
