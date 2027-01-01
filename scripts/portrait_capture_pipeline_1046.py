"""Complete single-crop research path from supplied local models to selected pixels."""
from portrait_covering_1046 import covering, preserve
from portrait_cross_view_1046 import expand
from portrait_exposure_replay_1038 import screen
from portrait_live_fusion_1046 import infer


def protect_selected(raw, pics, record, calibration, detect):
    chosen = pics[record['ids']]
    if not len(chosen) or not covering(raw).any():
        return chosen.copy(), None
    protected = preserve(raw, chosen)
    checked = screen(raw, protected, calibration, detect, shape_cutoff=.16)
    return protected[checked['ids']], checked


def restore(raw, decode, calibration, detect):
    bank, initial = infer(raw, decode, calibration, detect)
    pics, expanded = expand(raw, bank, initial['ids'], decode, calibration, detect)
    selected, checked = protect_selected(raw, pics, expanded, calibration, detect)
    final = expanded if checked is None else checked
    scores = [final['rows'][i] for i in final['ids']]
    return selected, dict(scores=scores, covering=checked is not None,
                          initial=initial, expanded=expanded, checked=checked)