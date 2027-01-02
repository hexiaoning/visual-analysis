"""A block-addressable high-frequency displacement family with exact replay."""
import cv2
import numpy as np
from portrait_feature_fidelity_1051 import camera_for
from portrait_pose_control_1012 import WINDOWS

SHIFTS = ((0,0),) + tuple((x,y) for y in range(-2,3) for x in range(-2,3) if x or y)


def cells(a):
    return a.reshape(32,16,32,16).sum(axis=(1,3))


def region():
    mask = np.zeros((512,512),bool)
    for x,y,w in WINDOWS:
        mask[y:y+88,x:x+w] = True
    return mask


class PhaseFamily:
    def __init__(self, obs, pic):
        self.cam = camera_for(obs)
        if obs.shape != (32,32,3) or not self.cam.contains(obs,pic):
            raise ValueError('expected a replay-consistent 512px portrait')
        self.obs = obs.copy()
        self.pic = pic.copy()
        y = cv2.cvtColor(pic,cv2.COLOR_BGR2GRAY).astype('f')
        band = y-cv2.GaussianBlur(y,(0,0),1.35)
        self.order = np.argsort(-cells(band**2*region()).ravel(),kind='stable')
        self.order = self.order[cells(region()).ravel()[self.order]>0]
        # Feather phase changes at tile boundaries, leaving unchanged pixels
        # between independently selected offsets.
        q = np.arange(512)%16
        t = np.minimum(1,np.minimum(q,15-q)/2.)
        self.band = band
        self.weight = np.minimum.outer(t,t).astype('f')

    def variant(self, index):
        if not isinstance(index,(int,np.integer)) or not 0 <= index < len(SHIFTS):
            raise ValueError('invalid shift')
        if not index:
            return self.pic.copy()
        dx,dy = SHIFTS[index]
        change = (np.roll(self.band,(dy,dx),axis=(0,1))-self.band)*self.weight
        draft = self.pic.copy()
        box = np.s_[176:432,112:400]
        draft[box] = np.rint(self.pic[box]+change[box][...,None]).clip(0,255)
        return self.cam.project_smooth(self.obs,draft)

    def decode(self, address):
        if len(address)>len(self.order):
            raise ValueError('too many tiles')
        out = self.pic.copy()
        for j in set(address):
            source = self.variant(j)
            for pos,code in zip(self.order,address):
                if code==j:
                    y,x = divmod(int(pos),32)
                    box = np.s_[16*y:16*y+16,16*x:16*x+16]
                    out[box] = source[box]
        return out

    def consensus(self, bank, limit=32):
        """Align ambiguous fine contours to the mean of input-derived hypotheses."""
        if (bank.ndim != 4 or bank.shape[1:] != self.pic.shape or bank.dtype != np.uint8
                or not len(bank) or not 0 <= limit <= len(self.order)):
            raise ValueError("invalid proposal bank or tile budget")
        y = np.mean([cv2.cvtColor(pic,cv2.COLOR_BGR2GRAY) for pic in bank],
                    axis=0,dtype='f')
        target = y-cv2.GaussianBlur(y,(0,0),1.35)
        scores = []
        for dx,dy in SHIFTS:
            candidate = np.roll(self.band,(dy,dx),axis=(0,1))
            score = cells((candidate-target)**2*self.weight)
            scores.append(score.ravel()[self.order[:limit]])
        return np.argmin(scores,axis=0).tolist()