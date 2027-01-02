"""Single-image evidence-guided detail with independent local motion hypotheses."""
import cv2
import numpy as np

from portrait_display_probes_1115 import byte, gray, smooth
from portrait_complement_1117 import harmonize, matched, select


def sensor_bands(raw, experts):
    """Separate stable sensor-space corrections from scale-dependent texture."""
    if (raw.shape != (512,512,3) or experts.shape != (12,*raw.shape)
            or raw.dtype != np.uint8 or experts.dtype != np.uint8):
        raise ValueError('expected aligned BGR8 frames from six reflected runs')
    y = gray(raw)
    residual = np.stack([gray(q)-y for q in experts]).reshape(3,2,2,512,512)
    # Mirror pairs are mapped back into original coordinates before fusion.
    branches = []
    for k in range(2):
        mid = residual[:,:,k].mean(axis=1)
        spread = (residual[:,0,k]-residual[:,1,k])**2
        confidence = np.stack([1./(2.+cv2.blur(q, (17,17))) for q in spread])
        center = (confidence*mid).sum(0)/confidence.sum(0)
        branches.append(y+np.clip(center,-32.,32.))
    return np.stack(branches)


def flow(source, target):
    """Align broad transitions without copying the donor's global illumination."""
    def prep(y):
        return byte(128.+2.*(smooth(y,1.6)-smooth(y,10.)))
    dis = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
    field = smooth(dis.calc(prep(source),prep(target),None),4.)
    return field*np.minimum(1.,8./np.maximum(np.linalg.norm(field,axis=2),.01))[...,None]


def detail(y, anchor, donor, transfer):
    """Apply bounded transport, retaining source phase where the experts agree."""
    v,u = np.indices(y.shape,dtype='f')
    q = cv2.remap(donor, u+transfer[...,0],v+transfer[...,1],cv2.INTER_CUBIC,
                  borderMode=cv2.BORDER_REFLECT101)
    def band(x):
        a = smooth(x,1.)
        b = smooth(x,2.5)
        return x-a,a-b,b-smooth(x,6.)
    result = smooth(y,6.)
    for i,(s,a,b) in enumerate(zip(band(y),band(anchor),band(q))):
        def avg(t):
            return cv2.blur(t,(21,21))
        source = avg(s*s)
        expert = avg(a*a)
        generated = avg(b*b)
        support = (avg(2*s*a)/(source+expert+.05)).clip(0.,1.)
        # Donor amplitude is an uncertain prior; it cannot set unlimited gain.
        gain = np.sqrt((generated+.09)/(expert+.09)).clip(.85, (3.2,2.2,1.45)[i])
        strength = (.35+.5*support)*np.minimum(1.,expert/(generated*.09+.05))
        result = result + strength*a*gain+(1.-strength)*b
    return result


def generate(raw, support, experts, donors):
    if (support.shape != (512,512) or not np.isfinite(support).all()
            or donors.shape != (2,512,512,3) or donors.dtype != np.uint8):
        raise ValueError('expected two priors and a support map')
    anchors = sensor_bands(raw,experts)
    y = gray(raw)
    weight = smooth((support>=.999).astype('f'),4.)
    def encode(q):
        return byte(raw.astype('f')+((q-y)*weight)[...,None])
    candidates = [*donors,*(encode(q) for q in anchors)]
    for j,pic in enumerate(donors):
        d = matched(raw,pic)
        a = anchors[j]
        delta = flow(a,d)
        # Positive and negative adjustments test uncertainty about local motion.
        for factor in (1.,0.,-.55):
            t = detail(y,a,d,factor*delta)
            candidates.append(encode(t))
        high = d-smooth(d,1.4)
        candidates.append(encode(a+.58*high))
    return harmonize(raw,np.stack(candidates))


def predict(raw,support,experts,donors,cal,detect,vectors):
    from portrait_display_probes_1115 import assess
    z = generate(raw,support,experts,donors)
    result = assess(raw,raw,z,cal,detect,vectors)
    result['ids'] = select(result)
    return z,result