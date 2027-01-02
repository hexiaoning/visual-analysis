"""Continuous expression hypotheses with shared measurement and no donor pixels."""
import cv2
import numpy as np
from portrait_feature_fidelity_1051 import camera_for

BOX = np.s_[144:448,80:432]


def velocity(gaze, opening, smile, width):
    if not np.all(np.abs([gaze,opening,smile,width])<=1):
        raise ValueError('controls must be in [-1,1]')
    y,x = np.indices((304,352),dtype='f')
    x -= 176
    y += 144
    dx,dy = np.zeros_like(x),np.zeros_like(y)
    for center in (-64,64):
        u,v = (x-center)/35.,(y-234)/17.
        w = np.exp(-.5*(u*u+v*v))
        dx += 7*gaze*w
        dy += 11*opening*v*w
    u,v = x/53.,(y-368)/21.
    w = np.exp(-.5*(u*u+v*v))
    dx += 12*width*u*w
    dy += (12*smile*(u*u-.55)+6*opening*v)*w
    edge = np.minimum.reduce([x+176,175-x,y-144,447-y])
    return np.stack([dx,dy],axis=2)*np.minimum(1.,edge[...,None]/24.)


def coordinates(field):
    """Integrate a stationary inverse velocity by scaling and squaring."""
    if field.shape!=(304,352,2) or not np.isfinite(field).all():
        raise ValueError('invalid displacement field')
    v,u = np.indices(field.shape[:2],dtype='f')
    grid = np.stack([u,v],axis=-1)
    offset = field.astype('f')/16
    for _ in range(4):
        offset += cv2.remap(offset,grid+offset,None,cv2.INTER_LINEAR,
                            borderMode=cv2.BORDER_REFLECT_101)
    coords = grid+offset
    du,dv = np.gradient(coords,axis=1),np.gradient(coords,axis=0)
    if np.min(du[:,:,0]*dv[:,:,1]-dv[:,:,0]*du[:,:,1])<=0:
        raise ValueError('folding warp')
    return coords


def render(obs, source, coords):
    cam = camera_for(obs)
    if not cam.contains(obs,source) or coords.shape!=(304,352,2) or not np.isfinite(coords).all():
        raise ValueError('invalid source or map')
    draft = source.copy()
    draft[BOX] = cv2.remap(source[BOX],coords,None,cv2.INTER_CUBIC,
                           borderMode=cv2.BORDER_REFLECT_101)
    return cam.project_smooth(obs,draft)


def maps():
    # Balance every pair of binary controls in eight proposals.
    return [coordinates(velocity(a,b,c,a*b*c))
            for a in (-1,1) for b in (-1,1) for c in (-1,1)]


def independent(angles):
    """Independently vary horizontal stretch and tilt of each eye and the mouth."""
    if len(angles)!=3 or not np.isfinite(angles).all():
        raise ValueError('expected three finite angles')
    v,u = np.indices((304,352),dtype='f')
    field = np.zeros((304,352,2),'f')
    for angle,(x,y) in zip(angles,[(113,90),(239,90),(176,225)]):
        a,b = (u-x)/24.,(v-y)/21.
        amount = 11*a*np.exp(-.5*(a*a+b*b))
        field += amount[...,None]*np.array([np.cos(angle),np.sin(angle)],'f')
    edge = np.minimum.reduce([u,v,351-u,303-v])
    return coordinates(field*np.minimum(1.,edge[...,None]/18.))


def directional_maps():
    # Four directions per region, covering all pairwise combinations in 16 rows.
    return [independent(np.array([i,j,(i+j)%4])*np.pi/2)
            for i in range(4) for j in range(4)]