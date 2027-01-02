"""Single-observation motion pipeline with independent baseline and endpoint rankings."""
import cv2
import numpy as np
from portrait_motion_phase_1176 import bank,guided,rank
from portrait_motion_path_1178 import predict,emphasize,use_endpoints
from portrait_camera_979 import condition
from portrait_display_probes_1115 import assess


def baseline(raw,support,decode):
    physical,_ = bank(raw,support)
    views = []
    for j in (4,5):
        src = condition(physical[j],False)
        if j==4:
            views.append(decode(src))
        else:
            views.append(cv2.flip(decode(cv2.flip(src,1)),1))
    return guided(physical,np.stack(views))


def endpoints(raw,support,paths):
    return emphasize(predict(raw,support,paths)[0])


def select(raw,base,extra,calibration,detect,vectors):
    """Preserve within-branch gates. Never concatenate alternatives across paths."""
    if (raw.shape!=(512,512,3) or base.shape!=(12,*raw.shape) or extra.shape!=(4,*raw.shape)
            or any(x.dtype!=np.uint8 for x in (raw,base,extra))):
        raise ValueError('invalid face or branch dimensions')
    reports = []
    for pool in (base,extra):
        result = assess(raw,raw,pool,calibration,detect,vectors)
        result['ids'] = rank(pool,result)
        reports.append(result)
    route = int(use_endpoints(reports[1]['ids']))
    return dict(branches=reports,route=route,ids=reports[route]['ids'])


def infer(raw,support,paths,decode,calibration,detect,vectors):
    base = baseline(raw,support,decode)
    extra = endpoints(raw,support,paths)
    report = select(raw,base,extra,calibration,detect,vectors)
    return (base,extra)[report['route']][report['ids']],report