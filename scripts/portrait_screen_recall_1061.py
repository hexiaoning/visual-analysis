"""Rank supported candidates by local agreement with a single screen photo."""
import cv2
import numpy as np

from portrait_pose_control_1012 import WINDOWS
from portrait_screen_flow_1060 import descreen


def slopes(x):
    if x.shape != (512,512,3) or x.dtype != np.uint8:
        raise ValueError("expected a 512px BGR8 face")
    gray = cv2.cvtColor(x,cv2.COLOR_BGR2GRAY).astype('f')
    fields = []
    for sigma in (4.,9.):
        z = cv2.GaussianBlur(gray,(0,0),sigma)
        g = np.stack([cv2.Sobel(z,-1,k,1-k,scale=.125) for k in (1,0)],axis=-1)
        # Bound influence of isolated glare edges and high local contrast.
        g = g / np.sqrt(.35 + np.sum(g*g,axis=-1,keepdims=True))
        for u,v,w in WINDOWS:
            patch = g[v:v+88,u:u+w].ravel()
            fields.append(patch / max(1.e-6,float(np.linalg.norm(patch))))
    return fields


def rerank(raw, frames, record, stability):
    if len(record['rows']) != len(frames) or len(frames) != len(stability):
        raise ValueError('mismatched candidate metadata')
    measured = slopes(descreen(raw))
    quality = []
    for pic, row, s in zip(frames,record['rows'],stability):
        if (not row['clear'] or row['detector'] < .32 or not np.isfinite(s)
                or s < .80 or min(row['train'],row['eye']) < .55):
            quality.append(None)
            continue
        region = np.array([a@b for a,b in zip(measured,slopes(pic))]).reshape(2,4).mean(0)
        y = cv2.cvtColor(pic[192:384,128:384],cv2.COLOR_BGR2GRAY)
        clipping = np.mean((y < 25) | (y > 230))
        score = .6*region.mean()+.4*region.min()+.12*s-.25*clipping
        quality.append(float(score))
    order = sorted([i for i,q in enumerate(quality) if q is not None],
                   key=lambda i:-quality[i])
    links = set(map(tuple,record['links']))
    keep = []
    for i in order:
        if quality[i] < quality[order[0]]-.05:
            break
        if all(tuple(sorted((i,j))) in links for j in keep):
            keep.append(i)
    return keep,quality


def highlight_probe(raw):
    """Additional proposal only. Mask isolated, near-white periocular glare."""
    if raw.shape != (512,512,3) or raw.dtype != np.uint8:
        raise ValueError("expected a 512px BGR8 face")
    gray = cv2.cvtColor(raw,cv2.COLOR_BGR2GRAY)
    mask = np.zeros_like(gray)
    peaks = ((gray >= 214) & (raw.min(axis=2) >= 190)).astype('uint8')
    count, components, stats, centers = cv2.connectedComponentsWithStats(peaks)
    for index in range(1,count):
        x,y = centers[index]
        _,_,w,h,area = stats[index]
        if not (105 <= x <= 408 and 185 <= y <= 284 and 40 <= area <= 1600
                and max(w,h) <= 62):
            continue
        region = (components == index).astype('uint8')
        ring = cv2.dilate(region,np.ones((19,19),'uint8')) > region
        if np.median(gray[region > 0]) - np.median(gray[ring]) >= 25:
            mask |= region
    if not mask.any():
        return None
    mask = cv2.dilate(mask,cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(7,7)))
    return cv2.inpaint(raw,mask,5,cv2.INPAINT_NS),mask