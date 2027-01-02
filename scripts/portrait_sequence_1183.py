"""Remove common displacement from predicted video and sample facial pose changes."""
import cv2
import numpy as np
from portrait_shutter_consistency_1118 import track
from portrait_motion_inverse import translate,offset,structural_band
from portrait_supported_crop import supported_crop


def byte(x):
    return np.clip(np.rint(x),0,255).astype('uint8')


def stabilize(raw,frames):
    if (raw.shape!=(512,512,3) or frames.shape!=(7,*raw.shape)
            or raw.dtype!=np.uint8 or frames.dtype!=np.uint8):
        raise ValueError("expected aligned face and seven frames")
    target = structural_band(raw)
    try:
        path = track(frames)
    except ValueError:
        path = np.array([offset(target,structural_band(q)) for q in frames],dtype='f')
    center = byte(np.mean([translate(q,-v) for q,v in zip(frames,path)],0))
    path += offset(target,structural_band(center))
    return np.stack([translate(q,-v) for q,v in zip(frames,path)]),path


def alternatives(raw,frames):
    """Transport midpoint detail with nonrigid endpoint motion at two amplitudes."""
    stable,path = stabilize(raw,frames)
    ref = cv2.cvtColor(stable[3],6)
    dis = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
    grid = np.indices(ref.shape,dtype='f')[::-1].transpose(1,2,0)
    extra = []
    for frame in stable[::6]:
        flow = dis.calc(cv2.cvtColor(frame,6),ref,None)
        flow = cv2.GaussianBlur(flow,(0,0),4.)
        flow -= np.median(flow[190:410:3,130:380:3],(0,1))
        flow *= np.minimum(1.,16./np.maximum(np.linalg.norm(flow,axis=2),.01))[...,None]
        for scale in (1.,1.65):
            aligned = cv2.remap(stable[3],grid+flow*scale,None,cv2.INTER_CUBIC,
                                borderMode=cv2.BORDER_REPLICATE).astype('f')
            g = cv2.cvtColor(aligned,6)
            extra.append(byte(aligned+.45*(g-cv2.GaussianBlur(g,(0,0),1.5))[...,None]))
    return np.concatenate([stable,np.stack(extra)]),path


def predict(frame,mat,decode):
    raw = supported_crop(frame,mat)[0]
    aligned = cv2.resize(raw,(240,240),interpolation=cv2.INTER_AREA)
    result,paths = [],[]
    for pic in (frame,aligned):
        z = decode(pic)
        if z.shape!=(7,*pic.shape) or z.dtype!=np.uint8:
            raise ValueError("invalid decoded frames")
        views = ([supported_crop(q,mat)[0] for q in z] if pic is frame else
                 [cv2.resize(q,(512,512),interpolation=cv2.INTER_CUBIC) for q in z])
        bank,path = alternatives(raw,np.stack(views))
        result.append(bank)
        paths.append(path)
    return np.concatenate(result),np.stack(paths)


def shifted_sequence(raw,decode,side=180):
    """Align predicted temporal direction before robust aggregation over pixel phases."""
    if raw.shape!=(512,512,3) or raw.dtype!=np.uint8 or side not in (180,240):
        raise ValueError("invalid face or scale")
    base = cv2.resize(raw,(side,side),interpolation=cv2.INTER_AREA)
    all_frames,paths = [],[]
    for dx,dy in ((0,0),(1,2),(2,-1),(-1,-2),(-2,1)):
        pad = cv2.copyMakeBorder(base,2,2,2,2,cv2.BORDER_REFLECT101)
        z = decode(pad[2+dy:2+dy+side,2+dx:2+dx+side].copy())
        if z.shape!=(7,side,side,3) or z.dtype!=np.uint8:
            raise ValueError("invalid sequence")
        views = np.stack([cv2.resize(cv2.warpAffine(a,np.float32([[1,0,dx],[0,1,dy]]),
                         (side,side),borderMode=cv2.BORDER_REFLECT101),(512,512),
                         interpolation=cv2.INTER_CUBIC) for a in z])
        stable,path = stabilize(raw,views)
        if paths and (path[-1]-path[0])@(paths[0][-1]-paths[0][0])<0:
            stable,path = stable[::-1],path[::-1]
        paths.append(path)
        all_frames.append(stable)
    avg = np.sort(np.stack(all_frames),axis=0)[1:-1].mean(0,dtype='f')
    # Use predicted luminance but avoid hallucinated colour stripes.
    out = []
    for pic in avg:
        y = cv2.cvtColor(pic,6)
        detail = y-cv2.GaussianBlur(y,(0,0),1.5)
        obs = cv2.cvtColor(raw,6).astype('f')
        out.append(byte(raw.astype('f')+(y-obs+.65*detail)[...,None]))
    return np.stack(out),np.stack(paths)