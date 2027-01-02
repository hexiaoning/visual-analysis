"""Offline experiment with non-overlapping rectangular sensor integration."""
import cv2
import numpy as np
from portrait_preimage import BlockMeanCamera


def strips(image):
    if image.shape!=(512,512,3) or image.dtype!=np.uint8:
        raise ValueError('expected BGR8 crop')
    return image.reshape(128,4,32,16,3).transpose(0,2,1,3,4)


def observe(image):
    return ((strips(image).sum((2,3),dtype=np.int32)+32)//64).astype('uint8')


def project(obs,proposal):
    """Smooth correction, then solve the remaining integer constraints per footprint."""
    if obs.shape!=(128,32,3) or obs.dtype!=np.uint8 or proposal.shape!=(512,512,3):
        raise ValueError('invalid strip camera geometry')
    x = proposal.astype('f')
    if not np.isfinite(x).all():
        raise ValueError('nonfinite proposal')
    for _ in range(3):
        delta = obs-x.reshape(128,4,32,16,3).mean((1,3))
        x = np.clip(x+cv2.resize(delta,(512,512),interpolation=cv2.INTER_CUBIC),0,255)
    packed = strips(np.rint(x).astype('uint8')).reshape(128,32,8,8,3)
    square = packed.transpose(0,2,1,3,4).reshape(1024,256,3)
    fixed = BlockMeanCamera(8).project(obs,square)
    z = fixed.reshape(128,8,32,8,3).transpose(0,2,1,3,4)
    return z.reshape(128,32,4,16,3).transpose(0,2,1,3,4).reshape(512,512,3)


def restore(obs,responses):
    if responses.shape!=(5,512,512) or not np.isfinite(responses).all():
        raise ValueError('expected five finite estimates')
    initial = cv2.resize(obs,(512,512),interpolation=cv2.INTER_CUBIC)
    color = initial.astype('f')
    chroma = color-cv2.cvtColor(color,cv2.COLOR_BGR2GRAY)[...,None]
    return np.stack([project(obs,initial)]+[project(obs,chroma+y[...,None]) for y in responses])


def hypotheses(obs,center,rendered):
    """Move fine transitions within the long axis of a strip and reproject."""
    if (rendered.shape!=(2,512,512,3) or rendered.dtype!=np.uint8 or
            not np.array_equal(observe(center),obs)):
        raise ValueError('invalid proposal bank')
    v,u = np.indices(center.shape[:2],dtype='f')
    scale = 512./obs.shape[1]
    taper = np.exp(-.5*(((u-256.)/115.)**6+((v-300.)/110.)**6))
    pitch = np.tanh((v-297.)/30.)
    yaw = np.tanh((u-256.)/55.)
    views = []
    for q in rendered:
        for phase in (0.,pitch,-pitch,yaw,-yaw):
            x = u+.25*scale*taper*phase
            prior = cv2.remap(q,x,v,cv2.INTER_CUBIC,borderMode=cv2.BORDER_REFLECT101)
            views.append(project(obs,prior))
    return np.stack(views)


def choose_views(center,views,cal,detect):
    from portrait_exposure_replay_1038 import screen,choose
    from portrait_display_probes_1115 import clarity,periodicity
    report = screen(center,views,cal,detect,shape_cutoff=.16)
    scores = []
    for i,(q,r) in enumerate(zip(views,report['rows'])):
        r.update(clarity=clarity(q,cal),periodicity=periodicity(q))
        valid = (r['clear'] and r['detector']>=.32 and r['periodicity']<=.05 and
                 min(r['eye'],r['train'])>=.55)
        scores.append(r['eye']+r['train']+.1*r['detector'] if valid else None)
    report['ids'] = choose(scores,report['links'])
    return report