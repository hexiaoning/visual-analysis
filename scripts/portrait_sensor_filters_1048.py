"""Native raster filters for aligned exposure hypotheses from a single image."""
import cv2
import numpy as np

from portrait_supported_crop import supported_crop

OFFSETS = [(y,x) for y in range(-3,4) for x in range(-3,4) if x or y]
OFFSETS += [(d*y,d*x) for d in (5,9) for y in (-1,0,1) for x in (-1,0,1) if x or y]
N = len(OFFSETS)
BINS = 8*3*2


def gray(image):
    if image.ndim != 3 or image.shape[2] != 3 or image.dtype != np.uint8:
        raise ValueError("expected BGR8")
    return cv2.cvtColor(image,cv2.COLOR_BGR2GRAY).astype('f')


def blur(y,s):
    return cv2.GaussianBlur(y,(0,0),s)


def orientation(y):
    x,v = [cv2.Sobel(y,-1,j,1-j,scale=.125) for j in (1,0)]
    a,b,c = [blur(z,1.8) for z in (x*x,x*v,v*v)]
    strength = a+c
    direction = np.floor(np.arctan2(2*b,a-c)*(4/np.pi)+.5).astype(int)%8
    coherence = np.hypot(a-c,2*b)/(strength+1.)
    group = direction + 8*((strength>6.).astype(int)+(strength>50.)+3*(coherence>.55))
    return group, np.sqrt(strength+5.)


def features(y, rows, cols):
    p = cv2.copyMakeBorder(y,9,9,9,9,cv2.BORDER_REFLECT_101)
    center = y[rows,cols]
    return np.stack([p[rows+9+dy,cols+9+dx]-center for dy,dx in OFFSETS],1)


def targets(y, refs):
    """Order four reference residuals by local translation evidence, not time."""
    if refs.shape != (4,*y.shape):
        raise ValueError("expected four aligned planes")
    diffs = np.stack([(x-y)-blur(x-y,5.) for x in refs])
    out = [diffs.mean(0)]
    for dx in (1,0):
        grad = cv2.Sobel(blur(y,1.),-1,dx,1-dx,scale=.125)
        scores = np.stack([blur(grad*d,4.) for d in diffs])
        # Soft extrema avoid selecting a reference arbitrarily on flat areas.
        for sign in (-1,1):
            logits = sign*scores/np.sqrt((scores*scores).mean(0)+.04)
            w = np.exp(2.*logits)
            out.append((diffs*w).sum(0)/w.sum(0))
    return np.stack(out,-1)


def accumulate(stats, raw, refs, valid):
    y = gray(raw)
    if valid.shape != y.shape or not np.any(valid):
        raise ValueError("missing valid training pixels")
    label = targets(y,np.stack([gray(q) for q in refs]))
    bins, scale = orientation(y)
    r,c = np.nonzero(valid)
    r,c = r[::2],c[::2]
    x = features(y,r,c)
    z = np.concatenate([x,label[r,c]],1)/scale[r,c,None]
    for j in np.unique(bins[r,c]):
        rows = z[bins[r,c]==j]
        stats[j] += cv2.gemm(rows,rows,1.,None,0.,flags=cv2.GEMM_1_T)


def fit(stats):
    if stats.shape != (BINS,N+5,N+5) or not np.isfinite(stats).all() or not stats.any():
        raise ValueError("invalid filter statistics")
    gram = stats[:,:N,:N]
    ridge = np.trace(gram,axis1=1,axis2=2)*.001 + 1.
    return np.linalg.solve(gram+ridge[:,None,None]*np.eye(N),stats[:,:N,N:]).astype('f')


def restore(image, matrix, weights):
    y = gray(image)
    if weights.shape != (BINS,N,5) or not np.isfinite(weights).all():
        raise ValueError("invalid filters")
    bins, scale = orientation(y)
    delta = np.zeros((*y.shape,5),'f')
    for j in np.unique(bins):
        r,c = np.nonzero(bins==j)
        for start in range(0,len(r),32768):
            u,v = r[start:start+32768],c[start:start+32768]
            delta[u,v] = cv2.gemm(features(y,u,v),weights[j],1.,None,0.)
    bound = np.minimum(35.,3.*scale)
    result = []
    for z in delta.transpose(2,0,1):
        x = image.astype('f')+np.clip(z,-bound,bound)[...,None]
        result.append(supported_crop(np.clip(np.rint(x),0,255).astype('uint8'),matrix)[0])
    return np.stack(result)


def hybrid(measured, predicted, strength):
    """Combine correlated signals once and bound unsupported generated detail."""
    a,b = gray(measured),gray(predicted)
    if not 0 <= strength <= 1 or a.shape != b.shape:
        raise ValueError("expected equal images and unit weight")
    result = predicted.astype('f')
    result += .7*blur(measured.astype('f')-result,12.)
    for sigma in (.95,2.2,5.):
        u,v = blur(a,sigma),blur(b,sigma)
        x,y = a-u,b-v
        xx,xy,yy = [blur(z,4.) for z in (x*x,x*y,y*y)]
        coherence = np.clip(xy/np.sqrt((xx+.04)*(yy+.04)),0.,1.)
        scale = np.clip(np.sqrt((yy+.25)/(xx+.25)),.8,1.7)
        # Boost measured edges only where their phase agrees with the decoder.
        z = x*(1.+coherence*(scale-1.))
        weight = strength*(.5+.5*coherence)
        detail = (1.-weight)*y + weight*z
        # Avoid erasing both components when they are uncorrelated.
        energy = blur(detail*detail,4.)
        target = (1.-weight)*yy+weight*blur(z*z,4.)
        gain = np.clip(np.sqrt((target+.1)/(energy+.1)),1.,1.3)
        result += (detail*gain-y)[...,None]
        a,b=u,v
    return np.clip(np.rint(result),0,255).astype('uint8')


def decode_pair(raw, predictions, decode):
    """Use the axis with greater observable variation, chosen before decoding."""
    from portrait_camera_979 import condition
    from portrait_covering_1046 import preserve
    from portrait_ridge_1013 import variants
    if predictions.shape != (5,512,512,3) or predictions.dtype != np.uint8:
        raise ValueError('expected five sensor predictions')
    def energy(i):
        x = gray(predictions[i])-gray(predictions[i+1])
        return np.mean(blur(x,1.)[170:410,128:384]**2)
    axis = max((1,3),key=energy)
    out = []
    for k in (axis,axis+1):
        source = predictions[k]
        direct = decode(condition(source,False))
        aligned = variants(source,direct)[1]
        out.extend([direct,hybrid(source,aligned,.55),hybrid(source,aligned,1.)])
    return preserve(raw,np.stack(out)), axis

def prepare(image, matrix, weights):
    """Remove strong periodic components before forming native differences."""
    from portrait_contour_969 import screen_route
    from portrait_spectral_source import periodic
    raw = supported_crop(image,matrix)[0]
    _,_,striped = screen_route(raw)
    if striped:
        x = np.stack([periodic(c.astype('f')) for c in cv2.split(image)],axis=-1)
        image = np.clip(np.rint(blur(x,1.25)),0,255).astype(np.uint8)
    return raw,restore(image,matrix,weights),striped


def coarse_guidance(raw, sensor, decoded):
    """Preserve native fine scales. Let the decoder influence only broad shape."""
    from portrait_covering_1046 import preserve
    if sensor.shape != (5,512,512,3) or decoded.shape != (2,512,512,3):
        raise ValueError('expected five sensor estimates and two decoded views')
    center = sensor[0].astype('f')
    anchor = (raw.astype('f')+center)*.5
    outputs = []
    for pic in decoded:
        delta = pic.astype('f')-anchor
        low = blur(delta, 9.)
        mid = blur(delta, 3.)-low
        for amount in (.25,.55):
            result = anchor+.35*low+amount*mid
            outputs.append(np.clip(np.rint(result),0,255).astype(np.uint8))
    # Keep color constant in the final four alternatives to isolate
    # orientation-specific luminance differences.
    for src in (sensor[1],sensor[2],sensor[3],sensor[4]):
        change = gray(src)-gray(raw)
        result = anchor+.4*change[...,None]
        outputs.append(np.clip(np.rint(result),0,255).astype(np.uint8))
    return preserve(raw,np.stack(outputs))

def compensate(base, decoded):
    """Restore missing local contrast, bounded by the decoder's band energy."""
    a, b = gray(base),gray(decoded)
    residual = np.zeros_like(a)
    innovation = residual.copy()
    for sigma in (1.,2.5):
        u,v = blur(a,sigma),blur(b,sigma)
        x,y = a-u,b-v
        xx,xy,yy = [blur(z,6.) for z in (x*x,x*y,y*y)]
        scale = np.clip(np.sqrt((yy+.10)/(xx+.10)),1.,2.25)
        residual += (scale-1.)*x
        # Retain little uncorrelated synthetic texture.
        corr = np.clip(xy/np.sqrt((xx+.1)*(yy+.1)),0.,1.)
        innovation += corr*(y-x*xy/(xx+.1))
        a,b=u,v
    out = []
    for factor in (.35,.65,1.):
        x = base.astype('f')+factor*(residual+.30*innovation)[...,None]
        out.append(np.clip(np.rint(x),0,255).astype('uint8'))
    return np.stack(out)