"""Learn competing local GFPGAN conditioning residuals from paired examples."""
import numpy as np
import cv2
from portrait_feature_fidelity_1051 import camera_for
from portrait_motion_posterior_1165 import Motion


def region(side):
    if side not in (32,64):
        raise ValueError('unsupported conditioning scale')
    return np.s_[:,:,5*side//16:13*side//16,side//4:3*side//4]


def window(side):
    y,x = (np.indices((side,side),dtype='f')+.5)*512/side
    eyes = (((x-256)/124)**8+((y-234)/45)**4)
    mouth = (((x-256)/92)**4+((y-368)/43)**4)
    return np.exp(-.5*np.minimum(eyes,mouth))[None,None][region(side)]


def learn(samples):
    """Dual PCA with equal contribution from each of four modulation fields."""
    if len(samples)!=4:
        raise ValueError('four paired fields required')
    n = len(samples[0])
    if n<3:
        raise ValueError('too few pairs')
    gram = np.zeros((n,n),'d')
    blocks = []
    for side,z in zip((32,32,64,64),samples):
        if z.shape!=(n,256,side//2,side//2) or not np.isfinite(z).all():
            raise ValueError('invalid feature residuals')
        z = z.astype('f')*window(side)
        center = z.mean(0)
        x = (z-center).reshape(n,-1)
        g = x@x.T
        gram += g/max(float(np.trace(g)),1.e-8)
        blocks.append((center,x))
    values,axes = np.linalg.eigh(gram)
    if values[-1]<1.e-7:
        raise ValueError('no variable face details')
    # One standard deviation in the dominant mode. Also retain one real
    # centered residual far from that axis to probe less frequent features.
    w = axes[:,-1]
    w *= np.sign(w[np.argmax(abs(w))])
    k = np.argmax(np.diag(gram)-values[-1]*w*w)
    return tuple(np.stack([mean,((w.astype('f')@x)/np.sqrt(float(n))).reshape(mean.shape),
                           x[k].reshape(mean.shape)]).astype('f') for mean,x in blocks)


def adjust(features,model,mode):
    if mode not in (0,1,-1,2,-2) or len(model)!=4 or len(features)!=15:
        raise ValueError('invalid decoder controls')
    out = list(features)
    for i,block in enumerate(model,5):
        side = 32 if i<7 else 64
        if (block.shape!=(3,256,side//2,side//2) or not np.isfinite(block).all()
                or features[i].shape!=(1,256,side,side)):
            raise ValueError('invalid learned block')
        out[i] = features[i].copy()
        gain = 3. if abs(mode)==1 else 1.
        out[i][region(side)] += block[0]+np.sign(mode)*gain*block[abs(mode)]
    return tuple(out)


def predict(obs,model,encode,decode):
    cam = camera_for(obs)
    features = encode(cv2.resize(obs,(512,512),interpolation=cv2.INTER_CUBIC))
    for mode in (None,0,1,-1,2,-2):
        pic = decode(features if mode is None else adjust(features,model,mode))
        output = Motion(obs,pic).calibrated()
        if not cam.contains(obs,output):
            raise ValueError('replay failure')
        yield output


def select(obs,pool,quality,vectors):
    from portrait_patch_posterior_1142 import disagreement,patches
    cam = camera_for(obs)
    if (len(pool)!=6 or len(quality)!=6 or not np.isfinite(quality).all()
            or vectors.ndim!=2 or len(vectors)!=6 or not np.isfinite(vectors).all()
            or not np.allclose(np.linalg.norm(vectors,axis=1),1.,atol=1.e-4)
            or not all(cam.contains(obs,x) for x in pool)):
        raise ValueError('expected six replayable outputs and normalized descriptors')
    sim = vectors@vectors[0]
    codes = [patches(x) for x in pool]
    kept = []
    for j in [0]+sorted(range(1,6),key=lambda i:-sim[i]):
        if quality[j]>0 and sim[j]>=.78 and all(disagreement(codes[j],codes[k])>.30 for k in kept):
            kept.append(j)
    return kept


def confine(obs,pool):
    """Keep changes near eyes and lips. Protect brows and nasal bridge."""
    cam = camera_for(obs)
    if len(pool)!=6 or not all(cam.contains(obs,x) for x in pool):
        raise ValueError('expected six replayable views')
    y,x = np.indices((512,512),dtype='f')
    eye = ((np.abs(x-256)-64)/61)**4+((y-235)/34)**4
    mouth = ((x-256)/85)**4+((y-368)/42)**4
    t = np.clip(1.4-.52*np.minimum(eye,mouth),0.,1.)
    brow = np.clip((y-210.)/15.,0.,1.)
    t *= brow*brow*(3-2*brow)
    w = (t*t*(3-2*t))[...,None]
    anchor = pool[0].astype('f')
    # Whole observation cells may be copied verbatim without changing replay.
    h = cam.scale
    n = len(obs)
    fixed = (w.reshape(n,h,n,h).max((1,3))==0).repeat(h,0).repeat(h,1)
    out = [pool[0]]
    for variant in pool[1:]:
        mix = np.rint(anchor+w*(variant-anchor)).clip(0,255).astype('u1')
        pic = cam.project_smooth(obs,mix)
        pic[fixed] = pool[0][fixed]
        out.append(pic)
    return np.stack(out)