"""Complementary exposure hypotheses from one measured photograph."""
import cv2
import numpy as np
from portrait_display_probes_1115 import gray,smooth,byte


def matched(raw,pic):
    y,z = gray(raw),gray(pic)
    a,b = smooth(y,16.),smooth(z,16.)
    ratio = np.sqrt((smooth((y-a)**2,12.)+16.)/(smooth((z-b)**2,12.)+16.))
    return a+(z-b)*np.clip(ratio,.52,1.35)


def candidates(raw,valid,experts,donors):
    if (raw.shape!=(512,512,3) or valid.shape!=raw.shape[:2] or
            experts.shape!=(12,*raw.shape) or donors.shape!=(5,*raw.shape)
            or not np.isfinite(valid).all() or
            any(x.dtype!=np.uint8 for x in (raw,experts,donors))):
        raise ValueError('expected sensor observations and five aligned proposals')
    y = gray(raw)
    support = cv2.erode((valid>=.999).astype('f'),np.ones((9,9),'uint8'))
    def encode(q):
        return byte(raw.astype('f')+((q-y)*support)[...,None])
    e = .5*(gray(experts[0])+gray(experts[2]))-y
    detail = e-.6*smooth(e,2.5)
    aligned = [matched(raw,q) for q in donors]
    center = y+.7*detail
    views = list(donors)
    # A local offset inferred from the donor may belong to either end of
    # the exposure. Test a reflected offset without reversing fine texture.
    for q in aligned:
        mid = smooth(q-y,1.2)-smooth(q-y,7.)
        high = q-smooth(q,1.2)
        views.append(encode(center+.75*high-.65*mid))
    for q in aligned:
        views.append(encode(center+.7*(q-smooth(q,1.6))+.27*(smooth(q,1.6)-smooth(y,1.6))))
    typical = np.median(aligned,axis=0)
    views.append(encode(center+.55*(typical-smooth(typical,2.4))))
    return np.stack(views)


def evidence(rows):
    values = []
    for r in rows:
        if len(r['inner'])!=4 or not np.isfinite([r[k] for k in ('match','feature','clarity','detector','periodicity','eye','train','raw_eye','raw_other')]+r['inner']).all():
            values.append(None)
            continue
        score = .4*r['match']+.3*r['feature']+.2*np.mean(r['inner'])+.1*np.tanh(r['clarity'])
        ok = (r['clear'] and r['periodicity']<=.05 and r['detector']>=.32
              and r['feature']>=.4 and r['match']>=.74 and min(r['inner'])>=.6
              and min(r['eye'],r['train'],r['raw_eye'],r['raw_other'])>=.55)
        values.append(float(score) if ok else None)
    return values


def select(report):
    from portrait_exposure_replay_1038 import choose
    values = evidence(report['rows'])
    ids = choose(values,report['links'])
    # For near ties prefer a whole render to a splice of the same cardinality.
    if ids and 0 not in ids and values[0] is not None:
        compatible = {j for i,j in report['links'] if i==0}
        keep = [s if k in compatible else None for k,s in enumerate(values)]
        anchored = [0,*choose(keep,report['links'])]
        if len(ids)==len(anchored) and (sum(values[j] for j in anchored)>=
                                        sum(values[j] for j in ids)-.015):
            return anchored
    return ids


def localize(raw,bank):
    """Retain alternative eyes and mouth while grounding occluded or unstable regions."""
    if (raw.shape!=(512,512,3) or bank.shape!=(16,*raw.shape) or
            raw.dtype!=np.uint8 or bank.dtype!=raw.dtype):
        raise ValueError('invalid aligned bank')
    v,u = np.indices(raw.shape[:2],dtype='f')
    def region(x,y,w,h):
        return np.exp(-.5*(((u-x)/w)**4+((v-y)/h)**4))
    eyes = region(256,234,98,34)
    lips = region(256,372,76,29)
    nose = region(256,305,54,33)
    out = [bank[0]]
    for j in (1,3,4,2,0):
        z = bank[10+j].astype('f')
        y = gray(z)
        a = gray(bank[j])
        # Match ambient illumination at a scale larger than each feature.
        delta = a-y
        delta -= smooth(delta,22.)
        for mask in (eyes+lips,nose+lips,eyes+nose):
            out.append(byte(z+(.84*mask*delta)[...,None]))
    return np.stack(out)


def split_views(raw,bank):
    """Keep upper and lower face alternatives independent across a feathered transition."""
    if (raw.shape!=(512,512,3) or bank.shape!=(16,*raw.shape) or
            raw.dtype!=np.uint8 or bank.dtype!=raw.dtype):
        raise ValueError('invalid aligned bank')
    v = np.arange(512,dtype='f')[:,None]
    views = [bank[0]]
    for j in (1,3,4,2,0):
        z = bank[10+j].astype('f')
        a = bank[j].astype('f')
        delta = a-z
        # Match only the slowly varying lighting field to avoid visible seams.
        color = smooth(delta,32.)
        for cut,side in ((302,1),(273,-1),(346,1)):
            t = np.clip(.5+side*(cut-v)/56.,0.,1.)
            alpha = (t*t*(3.-2.*t))[...,None]
            views.append(byte(z+alpha*(delta-color)))
    return np.stack(views)


def colorize(raw,pic,amount=.18):
    """Use a common low-frequency chroma, avoiding contrast shifts at gamut limits."""
    if (raw.shape!=(512,512,3) or raw.shape!=pic.shape or
            raw.dtype!=np.uint8 or pic.dtype!=np.uint8 or not 0.<=amount<=.5):
        raise ValueError('invalid color transfer')
    y = cv2.cvtColor(pic,cv2.COLOR_BGR2GRAY).astype('f')
    y += amount*(smooth(y,.85)-y)
    chroma = smooth(raw.astype('f')-gray(raw)[...,None],3.)
    scale = np.minimum(1.,np.minimum(y/np.maximum(-chroma.min(2),.01),
                                     (255.-y)/np.maximum(chroma.max(2),.01)))
    z = byte(y[...,None]+chroma*scale[...,None])
    # When possible round channels together to keep the chosen luminance.
    error = byte(y).astype('f')-gray(z)
    return byte(z.astype('f')+error[...,None])


def harmonize(raw,views):
    """Put whole and partial renders under the same broad lighting and chroma."""
    adjusted = []
    y = gray(raw)
    for j,q in enumerate(views):
        shift = smooth(y-gray(q),36.)
        normalized = byte(q.astype('f')+shift[...,None])
        adjusted.append(colorize(raw,normalized,.18 if j==0 else 0.))
    return np.stack(adjusted)


def infer(raw,valid,experts,donors,cal,detect,vectors):
    from portrait_display_probes_1115 import assess
    z = harmonize(raw,split_views(raw,candidates(raw,valid,experts,donors)))
    report = assess(raw,raw,z,cal,detect,vectors)
    report['ids'] = select(report)
    return z,report