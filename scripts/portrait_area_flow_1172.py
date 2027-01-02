"""Localized portrait deformations from a divergence-free velocity field."""
import numpy as np
from portrait_expression_pairs_1169 import coordinates,render


def field(angle):
    """Take the perpendicular gradient of a compact stream function per feature."""
    if not np.isfinite(angle):
        raise ValueError('non-finite direction')
    v,u = np.indices((304,352),dtype='f')
    psi = np.zeros_like(u)
    for x,y,radius in ((113,90,57),(239,90,57),(176,225,61)):
        a,b = (u-x)/radius,(v-y)/radius
        falloff = np.maximum(1-a*a-b*b,0.)**3
        # The quadratic part controls width and tilt. Taper to zero inside
        # each independently composable region, including the outer gradient.
        psi += .44*radius**2*falloff*(np.cos(angle)*a*b-.5*np.sin(angle)*a*a)
    dy,dx = np.gradient(psi)
    return np.stack([dy,-dx],axis=-1)


def maps():
    return [coordinates(field(j*np.pi/4)) for j in range(8)]


def sources(obs, anchor):
    return np.stack([anchor]+[render(obs,anchor,m) for m in maps()])


def distortion(coords):
    """Area ratio and anisotropic stretch, measured before replay correction."""
    if coords.shape!=(304,352,2) or not np.isfinite(coords).all():
        raise ValueError('invalid coordinates')
    dy,dx = np.gradient(coords,axis=(0,1))
    det = dx[:,:,0]*dy[:,:,1]-dy[:,:,0]*dx[:,:,1]
    if np.min(det)<=0:
        raise ValueError('folded map')
    e = (dx*dx+dy*dy).sum(2)
    ratio = (e+np.sqrt(np.maximum(0.,e*e-4*det*det)))/(2*det)
    return [float(det.min()),float(det.max()),float(ratio.max())]