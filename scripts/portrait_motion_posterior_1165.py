"""Condition a smooth displacement field on a single low-resolution measurement."""
import cv2
import numpy as np
from portrait_feature_fidelity_1051 import camera_for


def _smooth(z, sigma):
    # Zero padding makes the convolution its own adjoint.
    k = 2*int(3*sigma)+1
    kernel = cv2.getGaussianKernel(k,sigma,cv2.CV_32F)
    kernel /= np.linalg.norm(kernel)
    return cv2.sepFilter2D(z,-1,kernel,kernel,borderType=cv2.BORDER_CONSTANT)


class Motion:
    def __init__(self, obs, prior):
        self.cam = camera_for(obs)
        if prior.shape!=(512,512,3) or prior.dtype!=np.uint8:
            raise ValueError('expected a 512px BGR8 prior')
        self.obs = obs.copy()
        self.prior = prior.copy()
        self.n = len(obs)
        self.pitch = 128//self.n
        lum = cv2.cvtColor(prior,cv2.COLOR_BGR2GRAY).astype('f')
        self.residual = cv2.cvtColor(obs,cv2.COLOR_BGR2GRAY).astype('f')-self.reduce(lum)
        self.jac = np.stack([cv2.resize(cv2.Sobel(lum,-1,j,1-j,scale=.125),
                                       (128,128),interpolation=cv2.INTER_AREA)
                             for j in (1,0)],axis=-1)
        self.scale = self.pitch*.95
        self.noise = 4.

    def reduce(self, x):
        return cv2.resize(x,(self.n,self.n),interpolation=cv2.INTER_AREA)

    def transform(self, z):
        return _smooth(z[:,:,:2],2.)*self.scale, _smooth(z[:,:,2],4.)*9.

    def forward(self, z):
        motion,shade = self.transform(z)
        return self.reduce((self.jac*motion).sum(-1)+shade)

    def adjoint(self, delta):
        grid = cv2.resize(delta,(128,128),interpolation=cv2.INTER_NEAREST)/self.pitch**2
        vec = _smooth(grid[...,None]*self.jac,2.)*self.scale
        return np.dstack([vec,_smooth(grid,4.)*9.])

    def solve(self, rhs, steps=36):
        """Solve (H H^T + noise^2 I) x = rhs in observation coordinates."""
        r = rhs.copy()
        x = np.zeros_like(r)
        p = r.copy()
        initial = rr = float((r*r).sum())
        for _ in range(steps):
            if rr<=max(1.e-10,initial*1.e-9):
                break
            h = self.forward(self.adjoint(p))+self.noise**2*p
            alpha = rr/float((p*h).sum())
            x += alpha*p
            r -= alpha*h
            new = float((r*r).sum())
            p = r+(new/rr)*p
            rr = new
        return self.adjoint(x)

    def render(self, z):
        motion,_ = self.transform(z)
        motion = cv2.resize(motion,(512,512),interpolation=cv2.INTER_CUBIC)
        y,x = np.indices((512,512),dtype='f')
        coords = np.stack([x,y],axis=-1)+np.clip(motion,-10.,10.)
        warped = cv2.remap(self.prior,coords,None,cv2.INTER_CUBIC,
                           borderMode=cv2.BORDER_REFLECT_101)
        return self.cam.project_smooth(self.obs,warped)

    def variants(self, pairs=4, seed=1165):
        if not isinstance(pairs,int) or not 0<=pairs<=32:
            raise ValueError('invalid number of antithetic pairs')
        yield self.cam.project_smooth(self.obs,self.prior)
        mean = self.solve(self.residual)
        yield self.render(mean)
        rng = np.random.default_rng(seed)
        for _ in range(pairs):
            z = rng.standard_normal(mean.shape,dtype='f')
            noise = rng.standard_normal(self.residual.shape,dtype='f')*self.noise
            innovation = z-self.solve(self.forward(z)+noise)
            for sign in (-1,1):
                yield self.render(mean+sign*innovation)

    def corrections(self):
        """Try alternative motion scales and allowances for brightness error."""
        for scale, noise in ((.35,8.),(.55,4.),(.95,4.),(.95,2.),(1.4,3.)):
            other = Motion(self.obs,self.prior)
            other.scale = self.pitch*scale
            other.noise = noise
            z = other.solve(other.residual)
            yield other.render(z)

    def calibrated(self):
        """Development setting chosen on the eight paired scale trials."""
        other = Motion(self.obs,self.prior)
        other.scale = self.pitch*(.55 if self.n==64 else .35)
        other.noise = 4. if self.n==64 else 8.
        return other.render(other.solve(other.residual))