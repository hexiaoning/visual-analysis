"""Single-observation alignment and a separate held-reference shift diagnostic."""
import cv2
import numpy as np

from portrait_preimage import BlockMeanCamera


def displaced(obs, raw):
    """Estimate local displacement in the sensor grid before mean projection."""
    if (obs.shape not in [(n,n,3) for n in (16,32,64)] or obs.dtype != np.uint8
            or raw.shape != (512,512,3) or raw.dtype != np.uint8):
        raise ValueError("expected a BGR8 thumbnail and a 512px prediction")
    n = len(obs)
    cam = BlockMeanCamera(512//n)
    yield raw
    target = cv2.cvtColor(obs,cv2.COLOR_BGR2GRAY).astype('f')
    y = cv2.cvtColor(raw,cv2.COLOR_BGR2GRAY).astype('f')
    v,u = np.indices(y.shape,dtype='f')
    flow = np.zeros((n,n,2),'f')
    def reduce(a):
        return cv2.resize(a,(n,n),interpolation=cv2.INTER_AREA)
    def local(a):
        return cv2.GaussianBlur(a,(0,0),.95)
    for step in range(4):
        dx,dy = cv2.split(cv2.resize(flow,(512,512),interpolation=cv2.INTER_CUBIC))
        z = cv2.remap(y,u+dx,v+dy,cv2.INTER_LINEAR,borderMode=cv2.BORDER_REFLECT)
        gx,gy = [reduce(cv2.Sobel(z,-1,j,1-j,scale=.125))*cam.scale for j in (1,0)]
        residual = target-reduce(z)
        # Eliminate a local additive exposure term from the normal equations.
        def cov(a,b):
            return local(a*b)-local(a)*local(b)
        xx,xy,yy = cov(gx,gx)+36, cov(gx,gy), cov(gy,gy)+36
        rx,ry = cov(gx,residual), cov(gy,residual)
        determinant = np.maximum(xx*yy-xy*xy,1.)
        update = np.stack([yy*rx-xy*ry,xx*ry-xy*rx],axis=-1)/determinant[...,None]
        flow = np.clip(flow+.8*cam.scale*np.clip(update,-.35,.35),
                       -.65*cam.scale,.65*cam.scale)
        if step in (0,3):
            dx,dy = cv2.split(cv2.resize(flow,(512,512),interpolation=cv2.INTER_CUBIC))
            image = cv2.remap(raw,u+dx,v+dy,cv2.INTER_CUBIC,borderMode=cv2.BORDER_REFLECT)
            yield image


def align(obs, raw):
    for image in displaced(obs, raw):
        yield BlockMeanCamera(512//len(obs)).project_smooth(obs,image)


def shift_audit(left, right, similarity):
    """Reference-only. Allow at most two pixels per region. Never render with this."""
    from portrait_pose_control_1012 import translated
    result = translated(left,right,radius=2)
    if result is None:
        return dict(shift_hit=False, offsets=[])
    return dict(shift_hit=bool(result['detail'] and result['g']>=.55 and similarity>=.4),
                offsets=result['offsets'])