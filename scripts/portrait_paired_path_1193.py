"""Couple two appearance hypotheses by fitting a shared sharp prior under motion."""
import cv2
import numpy as np
from portrait_motion_path_1178 import emphasize


def blur(a,s):
    return cv2.GaussianBlur(a,(0,0),s)


def gray(pic):
    if pic.shape!=(512,512,3) or pic.dtype!=np.uint8:
        raise ValueError("Expected a 512px aligned BGR crop")
    return cv2.cvtColor(pic,cv2.COLOR_BGR2GRAY).astype('f')


def line(v):
    v=np.asarray(v,'f')
    if v.shape!=(2,) or not np.isfinite(v).all() or np.linalg.norm(v)>64:
        raise ValueError("Expected a finite shutter vector")
    k=np.zeros((69,69),'f')
    # Equal-duration subintervals with subpixel splatting.
    for t in (np.arange(64)+.5)/64-.5:
        x,y=34+v*t
        for i in (int(x),int(x)+1):
            for j in (int(y),int(y)+1):
                k[j,i]+=(1-abs(i-x))*(1-abs(j-y))
    return k/k.sum()


def remap(q,field):
    y,x=np.indices(q.shape[:2],dtype='f')
    return cv2.remap(q,x+field[...,0],y+field[...,1],cv2.INTER_CUBIC,
                     borderMode=cv2.BORDER_REFLECT_101)


def align(raw,prior,v):
    """Fit only under the exposure operator, never against a sharp reference."""
    a,b=gray(raw),gray(prior)
    kernel=line(v)
    def norm(y):
        d=y-blur(y,14.)
        return np.clip(128+42*d/np.sqrt(blur(d*d,13.)+25),0,255).astype('u1')
    dis=cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
    field=np.zeros((*a.shape,2),'f')
    for sigma in (7.,4.):
        rendered=cv2.filter2D(remap(b,field),-1,kernel)
        update=blur(dis.calc(norm(a),norm(rendered),None),sigma)
        field=remap(field,update)+update
        field*=np.minimum(1.,14./np.maximum(.01,np.linalg.norm(field,axis=2)))[...,None]
    return remap(b,field)


def pair(raw,prior,ends,v):
    """Retain the differential motion as the common appearance is refined."""
    a=gray(raw)
    if ends.shape!=(2,512,512,3) or ends.dtype!=np.uint8:
        raise ValueError('Expected an endpoint pair')
    q=align(raw,prior,v)
    x,y=map(gray,ends)
    mid=(x+y)*.5
    diff=(x-y)*.5
    # Estimate how much of the generated detail would survive the shutter.
    observed=cv2.filter2D(q,-1,line(v))
    u,w=[blur(t,1.4)-blur(t,8.) for t in (observed,a)]
    corr=blur(u*w,9.)/np.sqrt((blur(u*u,9.)+1)*(blur(w*w,9.)+1))
    confidence=np.clip((corr-.05)/.8,0.,1.)
    gain=np.clip(np.sqrt((blur(w*w,12.)+4)/(blur(u*u,12.)+4)),.6,1.6)
    common=mid-blur(mid,11.)
    detail=gain*(q-blur(q,11.))
    out=[]
    for strength in (.45,.9):
        weight=strength*(.2+.8*confidence)
        base=mid+weight*(detail-common)
        for s,p in zip((1,-1),ends):
            # Preserve antisymmetry in luminance before quantization.
            change=base+s*diff-gray(p)
            out.append(np.clip(np.rint(p.astype('f')+change[...,None]),0,255).astype('u1'))
    return np.stack(out)


def generate(raw,prior,predictions,vectors):
    if len(vectors)!=2:
        raise ValueError("Expected two motion directions")
    ends=emphasize(predictions)
    return np.concatenate([ends]+[pair(raw,prior,ends[j:j+2],v)
                                    for j,v in zip((0,2),vectors)])

def refine(predictions,bank):
    """Use shared contour corrections below the input's texture cutoff."""
    if (bank.shape!=(12,512,512,3) or bank.dtype!=np.uint8 or
            predictions.shape!=bank.shape or predictions.dtype!=np.uint8):
        raise ValueError('Expected the aligned twelve-frame banks')
    out=[]
    for d,start in enumerate((3,9)):
        for j in range(2):
            p=bank[2*d+j]
            correction=gray(bank[6+4*d+j])-gray(p)
            direct=gray(predictions[start+2*j])
            # Retain the endpoint phase in the fine band. Avoid transplanting
            # the decoder's fine skin texture and specular highlights.
            detail=direct-blur(direct,1.5)
            detail=.95*blur(detail,.55)
            shift=.75*blur(correction,1.65)+detail
            out.append(np.clip(np.rint(p.astype('f')+shift[...,None]),0,255).astype('u1'))
    return np.stack(out)


def paired_ids(report):
    """Compare opposite ends of the same trajectory at the same refinement level."""
    from portrait_complement_1117 import evidence
    rows=report['rows']
    if len(rows) not in (4,12,16):
        raise ValueError('Expected complete pairs')
    merits=evidence(rows)
    links={tuple(sorted(p)) for p in report['links']}
    choices=[]
    for j in range(0,len(rows),2):
        if (j,j+1) not in links or None in merits[j:j+2]:
            continue
        # Prefer pairs whose weaker endpoint also replays well.
        value=min(merits[j:j+2])+.15*min(rows[k]['match'] for k in (j,j+1))
        choices.append((value,j))
    if choices:
        j=max(choices)[1]
        return [j,j+1]
    available=[j for j,v in enumerate(merits) if v is not None]
    return [max(available,key=merits.__getitem__)] if available else []

def upgrade(pool,report):
    """Only substitute a complete supported path, keeping its two endpoint labels."""
    from portrait_motion_phase_1176 import rank,screen_score
    from portrait_complement_1117 import evidence
    if pool.shape!=(12,512,512,3) or pool.dtype!=np.uint8 or len(report['rows'])!=12:
        raise ValueError('Expected four endpoints and two refinements each')
    rows=[dict(t,periodicity=screen_score(q)) for t,q in zip(report['rows'],pool)]
    links={tuple(sorted(p)) for p in report['links']}
    base=rank(pool[:4],dict(rows=rows[:4],links=sorted(p for p in links if p[1]<4)))
    if sorted(base) not in ([0,1],[2,3]):
        return base
    lo=min(base)
    for start in (4+2*lo,6+2*lo):
        if (start,start+1) not in links:
            continue
        if None in evidence(rows[start:start+2]):
            continue
        if all(rows[j]['clarity']>rows[b]['clarity'] and
               rows[j]['feature']>=rows[b]['feature']-.03 and
               rows[j]['match']>=rows[b]['match']-.02
               for j,b in zip(range(start,start+2),range(lo,lo+2))):
            return [start,start+1]
    return base

def route(raw,pool,report,calibration):
    """Return the input explicitly when sharp and without a coherent endpoint pair."""
    from portrait_reference_gate_1031 import features,resolved
    ids=upgrade(pool,report)
    complete=sorted(ids) in ([j,j+1] for j in range(0,12,2))
    if not complete and resolved(features(raw),calibration):
        return dict(source=True,ids=[])
    return dict(source=False,ids=ids)