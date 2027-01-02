"""Single-image mouth hypotheses and separate contour and low-frequency checks."""
import cv2
import numpy as np
from portrait_gaze_grid_1151 import merge
from portrait_preimage import BlockMeanCamera


def mouth_guide(pic, opening):
    if pic.dtype != np.uint8 or pic.shape != (512,512,3) or opening not in (0,18):
        raise ValueError("expected aligned BGR8 and a supported lip opening")
    gray = cv2.cvtColor(pic,cv2.COLOR_BGR2GRAY).astype('f')
    region = np.s_[304:432,144:368]
    src = gray[region]
    # Locate the horizontal band of strongest vertical transitions in the central mouth.
    edge = abs(cv2.Sobel(cv2.GaussianBlur(src,(0,0),2.),-1,0,1))
    profile = cv2.GaussianBlur(edge,(1,41),0,9.)[:,66:158].mean(1)
    center = 66+int(np.clip(np.argmax(profile[48:85])-18,-13,13))
    y,x = np.indices(src.shape,dtype='f')
    x -= 112
    arch = np.maximum(0,1-(x/62)**2)
    y -= center+7*(arch-1)
    gap = opening*arch
    inner = np.clip(.5*gap-np.abs(y)+.5,0,1)
    stripe = np.exp(-.5*((np.abs(y)-gap*.5)/1.7)**2)
    shade = -32*np.exp(-.5*(y/12)**2)-56*stripe
    if opening:
        teeth = 44-24*np.exp(-.5*((x%14-7)/1.2)**2)
        shade = shade*(1-inner)+inner*np.where(y<gap*.22,teeth,-82)
    shape = shade*np.minimum(1,arch*5)
    def band(a):
        return a-cv2.GaussianBlur(a,(0,0),9.)
    alpha = np.clip(2*(1-(x/79)**4-(y/32)**4),0,1)
    out = pic.copy()
    change = alpha*(band(shape.astype('f'))-band(src))
    out[region] = np.uint8((pic[region]+change[...,None]).round().clip(0,255))
    return out


def generate(obs, seeds, decode):
    if (seeds.shape!=(7,512,512,3) or seeds.dtype!=np.uint8 or
            obs.shape!=(32,32,3) or obs.dtype!=np.uint8):
        raise ValueError("expected a thumbnail and seven input-derived seeds")
    cam = BlockMeanCamera(16)
    prior = [cam.project_smooth(obs,x) for x in seeds]
    base = prior[0]
    mouths = [base,*prior[5:]]
    for gap in (0,18):
        raw = decode(mouth_guide(base,gap))
        mouths.append(cam.project_smooth(obs,merge(base,raw,False)))
    return np.stack([np.concatenate([top[:304],bot[304:]])
                     for top in prior[:5] for bot in mouths])


def separation(bank):
    """Return pairwise legacy scores plus independent, translation-tolerant lip evidence."""
    from portrait_patch_posterior_1142 import patches, disagreement
    if bank.shape!=(25,512,512,3) or bank.dtype!=np.uint8:
        raise ValueError("expected a 5 by 5 grid")
    for j,pic in enumerate(bank):
        if (not np.array_equal(pic[:304],bank[(j//5)*5,:304]) or
                not np.array_equal(pic[304:],bank[j%5,304:])):
            raise ValueError("grid is not factorized")
    upper = [patches(x) for x in bank[::5]]
    lower = [patches(x)[2] for x in bank[:5]]
    # Each region is compared only ten times, independently of the other two.
    values = np.zeros((3,5,5))
    for k,parts in enumerate(([a[0] for a in upper],[a[1] for a in upper],lower)):
        expanded = [np.stack([a]*3) for a in parts]
        for i in range(5):
            for j in range(i):
                values[k,i,j] = values[k,j,i] = disagreement(expanded[i],expanded[j])
    def structure(x):
        gray = cv2.cvtColor(x[332:404,184:328],cv2.COLOR_BGR2GRAY).astype('f')
        return cv2.GaussianBlur(gray,(0,0),2.)-cv2.GaussianBlur(gray,(0,0),9.)
    forms = [structure(x) for x in bank[:5]]
    coarse = np.zeros((5,5))
    for i,a in enumerate(forms):
        for j,b in enumerate(forms[:i]):
            def rms(x,y):
                center = x[3:-3,3:-3]
                return np.sqrt(max(0.,cv2.matchTemplate(y,center,cv2.TM_SQDIFF).min())/center.size)
            coarse[i,j] = coarse[j,i] = min(rms(a,b),rms(b,a))
    u,v = np.divmod(np.arange(25),5)
    eye = np.ix_(u,u)
    mouth = np.ix_(v,v)
    legacy = np.median([values[0][eye],values[1][eye],values[2][mouth]],axis=0)
    return legacy,values[2][mouth],coarse[mouth]


def select(obs, bank, clarity, similarity):
    if (np.shape(clarity)!=(25,) or np.shape(similarity)!=(25,)
            or not np.isfinite([clarity,similarity]).all()):
        raise ValueError("invalid scores")
    cam = BlockMeanCamera(16)
    if not all(cam.contains(obs,x) for x in bank):
        raise ValueError("inconsistent replay")
    legacy,lip,rms = separation(bank)
    different = legacy>.30
    extra = (lip>.30)&(rms>=6.)
    keep = [i for i in range(25) if clarity[i]>0 and similarity[i]>=.78]
    order = sorted(keep,key=lambda j:(j!=0,-similarity[j],-clarity[j],j))
    def greedy(ids,allowed):
        result = []
        for i in ids:
            if all(allowed[i,j] for j in result):
                result.append(i)
        return result
    old = greedy(order,different)
    chosen = greedy(old+[i for i in order if i not in old],different|extra)
    return chosen,old