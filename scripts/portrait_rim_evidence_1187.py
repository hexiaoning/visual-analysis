"""Single-crop evidence for the spectacle hypothesis, independent of rendered rims."""
import numpy as np
import cv2


def evidence(raw,run):
    if raw.shape!=(512,512,3) or raw.dtype!=np.uint8:
        raise ValueError("expected aligned BGR8")
    results = []
    for q in (raw,cv2.GaussianBlur(raw,(0,0),1.6)):
        for flip in (False,True):
            pic = cv2.flip(q,1) if flip else q
            rgb = pic[:,:,::-1].astype('f')/255
            x = (rgb-np.float32([.485,.456,.406]))/np.float32([.229,.224,.225])
            logits = run(np.ascontiguousarray(x.transpose(2,0,1)[None]))
            if logits.shape!=(1,19,512,512) or not np.isfinite(logits).all():
                raise ValueError("expected 19 parsing logits")
            a = np.exp(logits[0]-logits[0].max(0))
            p = a[6]/a.sum(0)
            results.append(p[:,::-1] if flip else p)
    return np.stack(results)


def support(probs):
    if (probs.shape!=(4,512,512) or not np.isfinite(probs).all()
            or probs.min()<0 or probs.max()>1):
        raise ValueError("expected four normalized response maps")
    eye = probs[:,160:316,86:426]
    mass = (eye>.5).sum((1,2))
    joint = np.sort(probs,axis=0)[1]
    roi = joint[160:316,86:426]
    y,x = np.where(roi>.5)
    width = float(np.ptp(x)) if len(x) else 0.
    active = len(x)>=900 and width>=100
    return joint,dict(area=len(x),width=width,views=mass.tolist(),active=bool(active))

def contrast(raw):
    """Local luminance contrast before parsing. No geometric changes or generation."""
    gray = cv2.cvtColor(raw,cv2.COLOR_BGR2GRAY)
    equal = cv2.createCLAHE(clipLimit=3.,tileGridSize=(6,6)).apply(gray)
    diff = equal.astype('f')-cv2.GaussianBlur(equal.astype('f'),(0,0),3)
    delta = equal.astype('f')-gray+.65*diff
    return np.clip(np.rint(raw.astype('f')+delta[...,None]),0,255).astype('u1')

def verify(raw,prior,decoder_map):
    """Check lower-rim dark lines against vertically displaced controls in raw pixels."""
    if (raw.shape!=(512,512,3) or prior.shape!=raw.shape or
            raw.dtype!=np.uint8 or prior.dtype!=np.uint8 or
            decoder_map.shape!=(512,512) or not np.isfinite(decoder_map).all()
            or decoder_map.min()<0 or decoder_map.max()>1):
        raise ValueError("invalid observation, hypothesis or prior mask")
    def band(pic):
        g = cv2.cvtColor(pic,cv2.COLOR_BGR2GRAY).astype('f')
        b = cv2.GaussianBlur(g,(0,0),5)-cv2.GaussianBlur(g,(0,0),1.)
        return np.clip(b/np.sqrt(cv2.GaussianBlur(b*b,(0,0),10)+1.),-3.,3.)
    x = np.arange(112,400)
    y = np.arange(236,308)[:,None]
    area = decoder_map[y,x]>.1
    edge = np.max(np.where(area,y,0),axis=0)
    mask = np.abs(y-edge)<=9
    weight = np.maximum(0.,band(prior)[y,x])**2*mask
    count = int(np.count_nonzero(weight.max(0)>.25))
    a = band(raw)
    def score(d):
        return float((a[y+d,x]*weight).sum()/max(1.,weight.sum()))
    aligned = [score(j) for j in range(-3,4)]
    controls = [score(j) for j in (-24,-16,-10,10,16,24)]
    hit = max(aligned)
    return dict(columns=count,peak=hit,control=max(controls),
                supported=bool(count>=45 and hit>.25 and hit>max(controls)+.1))


def combine(raw,generated,proposals):
    """Preserve the original prediction and add a source-colour, edge-guided version."""
    if (raw.shape!=(512,512,3) or raw.dtype!=np.uint8 or
            generated.shape!=(4,*raw.shape) or generated.dtype!=np.uint8 or len(proposals)!=4):
        raise ValueError("expected four aligned predictions")
    votes = sum(bool(m['supported']) for m in proposals)
    state = 'consistent' if votes>=3 else ('uncertain' if votes else 'unsupported')
    y = cv2.cvtColor(raw,6).astype('f')
    def blur(a,s):
        return cv2.GaussianBlur(a,(0,0),s)
    a = y-blur(y,2.)
    out = []
    for q in generated:
        v = cv2.cvtColor(q,6).astype('f')
        b = v-blur(v,2.)
        corr = blur(a*b,5)/np.sqrt((blur(a*a,5)+.5)*(blur(b*b,5)+.5))
        # Restore sensor edges where their orientation agrees; retain hallucination flags.
        delta = v-y-.85*blur(v-y,5)+np.clip(corr,0.,1.)*(1.25*a-.4*b)
        out.append(np.clip(np.rint(raw.astype('f')+delta[...,None]),0,255).astype('u1'))
    return np.stack(out),state

def shortlist(report,proposals):
    """Rank decoded faces separately from detail probes, retaining the distinctness gate."""
    from portrait_display_probes_1115 import select
    if len(proposals)!=4 or len(report['rows'])!=8:
        raise ValueError("expected four proposals and four diagnostic blends")
    rows = [dict(q) for q in report['rows'][:4]]
    for row,info in zip(rows,proposals):
        if info['active'] and not info['supported']:
            row['clear'] = False
    links = [(a,b) for a,b in report['links'] if max(a,b)<4]
    return select(rows,links)