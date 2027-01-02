"""Learn spatial GFPGAN conditioning changes associated with missing eye and lip contrast."""
import cv2
import numpy as np
from portrait_preimage import BlockMeanCamera


def attributes(pic):
    if pic.shape != (512,512,3) or pic.dtype != np.uint8:
        raise ValueError("expected 512px aligned BGR8 portrait")
    y = cv2.cvtColor(pic,cv2.COLOR_BGR2GRAY).astype('f')
    detail = cv2.GaussianBlur(y,(0,0),1.3)-cv2.GaussianBlur(y,(0,0),7.)
    # Local extreme gradients reflect dark lids and bright teeth lost to downsampling.
    eyes = np.hstack([detail[212:252,x-45:x+45] for x in (193,319)])
    mouth = detail[350:392,200:312]
    return np.array([-np.percentile(eyes,3),np.percentile(mouth,97)])


def weights(attrs):
    a = np.asarray(attrs,dtype=float)
    if a.ndim != 2 or a.shape[1] != 2 or len(a)<4 or not np.isfinite(a).all():
        raise ValueError("need at least four finite pairs of feature contrasts")
    z = np.clip((a-a.mean(0))/np.maximum(a.std(0),1.),-2.,2.)
    z -= z.mean(0)
    # Separate the two directions despite common changes in exposure and sharpness.
    reg = np.linalg.solve(z.T@z+.18*len(z)*np.eye(2),z.T)
    return np.vstack([np.full(len(z),1/len(z)),reg]).astype('f')


def learn(attrs, residuals):
    matrix = weights(attrs)
    acc = None
    seen = 0
    for i,row in enumerate(residuals):
        if i>=matrix.shape[1] or len(row)!=9:
            raise ValueError("unexpected paired feature count")
        if acc is None:
            acc = [np.zeros((3,)+a.shape,'f') for a in row]
        for a,t in zip(row,acc):
            if a.shape!=t.shape[1:] or not np.isfinite(a).all():
                raise ValueError("invalid residual")
            for dst,w in zip(t,matrix[:,i]):
                dst += w*a.astype('f',copy=False)
        seen += 1
    if seen!=matrix.shape[1]:
        raise ValueError("missing residual")
    return acc


def masks(side):
    v,u = (np.indices((side,side),dtype='f')+.5)*(512/side)
    def bump(y,width,height):
        return np.exp(-.5*(((u-256)/width)**4+((v-y)/height)**4))
    return bump(232,125,44),bump(370,89,38)


def steer(features, learned, eye, lip):
    if len(features)!=15 or len(learned)!=9 or not np.isfinite([eye,lip]).all():
        raise ValueError("expected split encoder output and finite strengths")
    result = list(features)
    for j,(src,(center,e,m)) in enumerate(zip(features,learned)):
        if not j:
            # Preserve coarse pose, use the shared attributes only on middle style layers.
            style = src.copy()
            style[:,4:11] += (.45*center+.55*(eye*e+lip*m))[:,4:11]
            result[j] = style
        elif j>=3:
            a,b = masks(src.shape[-1])
            result[j] = src+.7*center*(a+b)+eye*e*a+lip*m*b
    return tuple(result)


def candidates(obs, learned, encode, decode):
    if obs.shape!=(32,32,3) or obs.dtype!=np.uint8:
        raise ValueError("expected 32px BGR8 thumbnail")
    cam = BlockMeanCamera(16)
    base = encode(cv2.resize(obs,(512,512),interpolation=cv2.INTER_CUBIC))
    for pair in (None,(0,0),(3,3),(3,-3),(-3,3),(-3,-3)):
        raw = decode(base if pair is None else steer(base,learned,*pair))
        yield cam.project_smooth(obs,raw),float(np.mean(abs(cam.forward(raw).astype('f')-obs)))