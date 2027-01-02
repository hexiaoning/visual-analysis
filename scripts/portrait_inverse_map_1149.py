"""Conditional geometry draws from the block integrals of a single decoded portrait."""
import cv2
import numpy as np
from portrait_preimage import BlockMeanCamera

ROI = np.s_[160:448, 96:416]
H, W = 18, 20


def kernel(h, w, radius):
    y, x = np.indices((h, w), dtype=float).reshape(2, -1)
    d = (x[:, None]-x)**2+(y[:, None]-y)**2
    return np.exp(-d/(2*radius**2))


def basis():
    """Piecewise bilinear displacement on cell corners, tapered at crop boundaries."""
    t = (np.arange(16)+.5)/16
    weights = np.stack([np.outer(a,b) for a in (1-t,t) for b in (1-t,t)])
    y,x = np.indices((H+1,W+1))
    scale = np.clip(np.minimum.reduce([y,x,H-y,W-x])/2,0,1)
    corners = np.arange(scale.size).reshape(scale.shape)
    ids = np.stack([corners[i:H+i,j:W+j].ravel() for i in (0,1) for j in (0,1)],1)
    return weights.reshape(4,256), ids, scale.ravel()


def field(state):
    # Interpolate samples at corners rather than at cell centres.
    grid = state.reshape(2,H+1,W+1).transpose(1,2,0)
    y,x = np.indices((H*16,W*16),dtype='f')
    return cv2.remap(grid.astype('f'), (x+.5)/16, (y+.5)/16, cv2.INTER_LINEAR)


def linearize(gray, coords, weights, ids):
    """Derivative of each block integral w.r.t. its eight corner coordinates."""
    source = cv2.GaussianBlur(gray,(5,5),.85)
    jac = np.zeros((H*W,2*(H+1)*(W+1)))
    for k in range(2):
        g = cv2.Sobel(source,-1,1-k,k,scale=.125)
        g = cv2.remap(g,coords,None,cv2.INTER_LINEAR)
        cells = g.reshape(H,16,W,16).transpose(0,2,1,3).reshape(-1,256)
        jac[np.arange(H*W)[:,None],ids+k*(H+1)*(W+1)] = cells@weights.T/256
    return jac


def fit(obs, prior, spread=3., exposure=7.):
    if (obs.shape != (32,32,3) or prior.shape != (512,512,3)
            or obs.dtype != np.uint8 or prior.dtype != np.uint8
            or not np.isfinite([spread,exposure]).all() or min(spread,exposure)<=0):
        raise ValueError('expected a 32px observation and 512px aligned BGR8 decoder output')
    gray = cv2.cvtColor(prior.astype('f'),cv2.COLOR_BGR2GRAY)
    target = cv2.cvtColor(obs.astype('f'),cv2.COLOR_BGR2GRAY)[10:28,6:26].ravel()
    v,u = np.indices(gray.shape,dtype='f')
    grid = np.stack([u,v],2)[ROI]
    weights, ids, scale = basis()
    k = .68*kernel(H+1,W+1,.92)+.32*kernel(H+1,W+1,2.8)
    cov = np.kron(np.eye(2),k*scale[:,None]*scale*spread**2)
    noise = exposure**2*kernel(H,W,1.8)+np.eye(H*W)*2.8**2
    state = np.zeros(len(cov))
    for _ in range(4):
        coords = grid+field(state)
        current = cv2.remap(gray,coords,None,cv2.INTER_CUBIC)
        residual = target-current.reshape(H,16,W,16).mean((1,3)).ravel()
        j = linearize(gray,coords,weights,ids)
        cross = cov@j.T
        gain = np.linalg.solve(j@cross+noise,cross.T).T
        update = gain@(residual+j@state)
        state += .72*(update-state)
    return grid,state,cov-gain@cross.T


def variants(obs, prior):
    """Paired alternatives in the locally least constrained displacement directions."""
    cam = BlockMeanCamera(16)
    grid,mean,cov = fit(obs,prior)
    yield cam.project_smooth(obs,prior)
    def render(state):
        pic = prior.copy()
        pic[ROI] = cv2.remap(prior,grid+field(np.clip(state,-9,9)),None,cv2.INTER_CUBIC)
        return cam.project_smooth(obs,pic)
    yield render(mean)
    # Conditional shifts of left eye, right eye, lips and nose, in both directions.
    y,x = np.indices((H+1,W+1))
    for cx,cy,axis in [(6,4.5,1),(14,4.5,1),(10,13,1),(10,9,0)]:
        w = np.exp(-((x-cx)**2+(y-cy)**2)/2).ravel()
        query = np.zeros_like(mean)
        query.reshape(2,-1)[axis] = w/w.sum()
        delta = cov@query
        delta *= 1.65/np.sqrt(max(1.e-9,query@delta))
        for sign in (1,-1):
            yield render(mean+sign*delta)


def coupled(obs, prior):
    """Move several features together using balanced signs and a weaker mean correction."""
    grid,mean,cov = fit(obs,prior,spread=2.2,exposure=10.)
    cam = BlockMeanCamera(16)
    y,x = np.indices((H+1,W+1))
    probes = []
    for cx,cy,axis in [(6,4.5,1),(14,4.5,1),(10,13,1),(10,13,0),
                       (6,4.5,0),(14,4.5,0),(10,9,1)]:
        w = np.exp(-((x-cx)**2+(y-cy)**2)/1.6).ravel()
        query = np.zeros_like(mean)
        query.reshape(2,-1)[axis] = w/w.sum()
        probes.append(query)
    cross = cov@np.stack(probes).T
    factor = np.linalg.cholesky(np.stack(probes)@cross+1.e-8*np.eye(7))
    directions = np.linalg.solve(factor,cross.T)
    for i in range(8):
        signs = np.array([(-1)**((i&j).bit_count()) for j in range(1,8)])
        state = .6*mean+1.25*(signs@directions)
        pic = prior.copy()
        pic[ROI] = cv2.remap(prior,grid+field(np.clip(state,-7,7)),None,cv2.INTER_CUBIC)
        yield cam.project_smooth(obs,pic)