"""Quantized local flow and contrast proposals around a single-image portrait prior."""
import cv2
import numpy as np
from portrait_preimage import BlockMeanCamera

ROI = np.s_[160:448,96:416]
SIZE = (320,288)


def code(field, step):
    """Two half-pixel offsets and log contrast in eighth-stops at each control point."""
    if (field.shape!=(288,320,3) or not np.isfinite(field).all()
            or not isinstance(step,(int,np.integer)) or step not in (2,4,8,16,32)):
        raise ValueError('invalid parameter field or lattice pitch')
    a = cv2.resize(field.astype('f'),(320//step,288//step),interpolation=cv2.INTER_AREA)
    return np.int8(np.clip(np.rint(a*[2,2,8]),[-24,-24,-8],[24,24,8]))


class Family:
    def __init__(self, obs, prior):
        if (obs.shape!=(32,32,3) or obs.dtype!=np.uint8 or
                prior.shape!=(512,512,3) or prior.dtype!=np.uint8):
            raise ValueError('expected one 32px thumbnail and its 512px decoded prior')
        self.obs = obs.copy()
        self.camera = BlockMeanCamera(16)
        self.base = self.camera.project_smooth(obs,prior)
        y,x = np.indices((288,320),dtype='f')
        self.grid = np.stack([x+96,y+160],-1)
        self.mask = np.minimum(1,np.minimum.reduce([x,y,319-x,287-y])/20)[...,None]
        self.light = cv2.GaussianBlur(self.base.astype('f'),(0,0),5.)

    def render(self, address, *, lock_background=False):
        """Full smooth replay can adjust adjacent blocks. Optionally keep only ROI corrections."""
        if (address.dtype!=np.int8 or address.shape not in
                [(288//s,320//s,3) for s in (2,4,8,16,32)]
                or np.any(np.abs(address.astype('i'))>[24,24,8])):
            raise ValueError('invalid lattice address')
        params = cv2.resize(address.astype('f'),SIZE,interpolation=cv2.INTER_LINEAR)
        coords = self.grid+.5*params[:,:,:2]
        warp = cv2.remap(self.base.astype('f'),coords,None,cv2.INTER_CUBIC)
        low = cv2.remap(self.light,coords,None,cv2.INTER_CUBIC)
        warp += (np.exp2(params[:,:,2:]/8)-1)*(warp-low)
        result = self.base.copy()
        result[ROI] = np.uint8(np.clip(np.rint(result[ROI]+self.mask*(warp-result[ROI])),0,255))
        fitted = self.camera.project_smooth(self.obs,result)
        if lock_background:
            # Both versions are exact preimages and ROI follows whole block boundaries.
            fixed = self.base.copy()
            fixed[ROI] = fitted[ROI]
            return fixed
        return fitted


def structure(pic):
    if pic.shape!=(512,512,3) or pic.dtype!=np.uint8:
        raise ValueError('expected aligned BGR8')
    a = cv2.cvtColor(pic[ROI],cv2.COLOR_BGR2GRAY).astype('f')
    b = a-cv2.GaussianBlur(a,(0,0),8.)
    rms = np.sqrt(36+cv2.GaussianBlur(b*b,(0,0),6.))
    return b/rms,rms


def estimate(source, target):
    """Fit between two proposals. For diagnostic fits only, target may be a known image."""
    a,sa = structure(source)
    b,sb = structure(target)
    def byte(x):
        return np.uint8(np.clip(128+56*x,0,255))
    f = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
    f.setFinestScale(0)
    flow = f.calc(byte(b),byte(a),None)
    y,x = np.indices(a.shape,dtype='f')
    grid = np.stack([x,y],-1)
    def sample(z):
        return cv2.remap(z,grid+flow,None,cv2.INTER_LINEAR,borderMode=cv2.BORDER_REFLECT)
    # Use local gradient least squares to refine subpixel displacements.
    for sigma in (3.,2.,1.5):
        w = sample(a)
        gx,gy = [sample(cv2.Sobel(a,-1,j,1-j,scale=.125)) for j in (1,0)]
        def avg(z):
            return cv2.GaussianBlur(z,(0,0),sigma)
        p,q,r = avg(gx*gx)+.025,avg(gy*gy)+.025,avg(gx*gy)
        u,v = avg((b-w)*gx),avg((b-w)*gy)
        flow += np.clip(np.stack([q*u-r*v,p*v-r*u],-1)/(p*q-r*r)[...,None],-1,1)
    return np.dstack([flow,np.log2(sb/sample(sa))])


def auto(obs, proposals):
    """Sample consensus and opposed modes from decodes of one thumbnail only."""
    if proposals.shape!=(5,512,512,3) or proposals.dtype!=np.uint8:
        raise ValueError('expected five BGR8 proposals')
    f = Family(obs,proposals[0])
    flows = np.stack([estimate(f.base,x) for x in proposals[1:]])
    center = np.median(flows,axis=0)
    # Two orthogonal contrasts in the 2x2 matrix of eye/mouth conditioning.
    a,b,c,d = flows
    eye = .5*(b+c-a-d)
    mouth = .5*(a+c-b-d)
    yield f.base
    yield f.render(code(center,4))
    for u,v in ((1,1),(1,-1),(-1,1),(-1,-1)):
        yield f.render(code(center+1.4*(u*eye+v*mouth),4))


def predictors(obs, prior):
    """Local regression features from *unprojected* decoder and observed cell residuals."""
    cam = BlockMeanCamera(16)
    def mono(pic):
        return cv2.cvtColor(pic.astype('f'),cv2.COLOR_BGR2GRAY)
    y = mono(prior)
    residual = mono(obs)-mono(cam.forward(prior))
    cols = []
    def pool(x):
        return cv2.resize(x[ROI],(80,72),interpolation=cv2.INTER_AREA)
    for s in (2.,6.,12.):
        a = cv2.GaussianBlur(y,(0,0),s)
        g = [cv2.Sobel(a,-1,k,1-k,scale=.125) for k in (1,0)]
        strength = np.sqrt(4+g[0]**2+g[1]**2)
        dx,dy = [pool(x/strength) for x in g]
        cols.extend([dx,dy,dx*dy,dx**2,dy**2,pool(strength)])
    for radius in (1,2):
        p = cv2.resize(residual,(512,512),interpolation=cv2.INTER_CUBIC)
        for dj,di in ((0,0),(0,1),(0,-1),(1,0),(-1,0)):
            if radius==2 and di==dj==0:
                continue
            value = pool(np.roll(p,(di*radius*8,dj*radius*8),axis=(0,1)))
            cols.extend([value,value*cols[0],value*cols[1],value*cols[6],value*cols[7]])
    v,u = np.indices((72,80),dtype='f')
    cols.extend([u,v,np.sin(u*np.pi/2),np.sin(v*np.pi/2)])
    return np.stack(cols,-1).reshape(72*80,-1)


def regress(rows):
    xx = xy = None
    for obs,prior,target in rows:
        x = predictors(obs,prior).astype(float)
        x = np.column_stack([x,np.ones(len(x))])
        y = cv2.resize(target,(80,72),interpolation=cv2.INTER_AREA).reshape(-1,3)
        if xx is None:
            xx,xy = x.T@x,x.T@y
        else:
            xx += x.T@x
            xy += x.T@y
    if xx is None:
        raise ValueError("no training data")
    return np.linalg.solve(xx+.02*np.diag(xx.diagonal()+1),xy).astype('f')


def proposals(obs, prior, weights):
    f = Family(obs,prior)
    features = predictors(obs,prior)
    if weights.shape!=(features.shape[1]+1,3) or not np.isfinite(weights).all():
        raise ValueError("invalid regression")
    estimate = (features@weights[:-1]+weights[-1]).reshape(72,80,3)
    dense = cv2.resize(estimate,SIZE,interpolation=cv2.INTER_LINEAR)
    for amount in (.6,1.,1.7):
        yield f.render(code(dense*amount,4))