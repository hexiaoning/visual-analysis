"""Frozen single-input comparison of patch and joint exposure models."""
import random

import numpy as np


def draw(previous, seed=1112):
    """Pick two distant frames from each development video without label access."""
    rng = random.Random(seed)
    result = []
    for video in (0,2,3,4,5,6):
        prefix = f'RB2V/Face/{video:05}/blur/'
        excluded = [int(p[-8:-4]) for p in previous if p.startswith(prefix)]
        for _ in range(2):
            available = [i for i in range(1000) if all(abs(i-j)>=125 for j in excluded)]
            if not available:
                raise ValueError('insufficient unused frames')
            choice = rng.choice(available)
            excluded.append(choice)
            result.append(f'{prefix}{choice:04}.png')
    return result


def infer(raw, valid, priors, model, cal, detect):
    """Run both frozen policies without any reference data."""
    from portrait_decoder_agreement_1108 import align,fuse
    from portrait_exposure_replay_1038 import screen
    from portrait_joint_capture_1111 import (propose, asymmetric, cross_pairs,
                                              trajectory_rank, replay_cost, prefer_pair)
    from portrait_patch_vote_1110 import render,route
    from portrait_reference_gate_1031 import features,resolved

    center = fuse(raw,align(raw,priors,valid),valid)
    base = np.concatenate([center,render(raw,center,valid,model)])
    report = screen(raw,base,cal,detect,shape_cutoff=.16)
    ids = route(raw,base,report,cal)
    clear = resolved(features(raw),cal)
    _,gains = trajectory_rank(raw,center,valid,[])
    data = dict(base=ids,selected=ids,clear=clear,gains=gains,ranked=[])
    # Equivalent early exit when the first two conditions preclude switching.
    if not ids or not prefer_pair(clear,gains,0.,1.):
        return base,data
    first,movement = propose(raw,center,valid,model)
    last = asymmetric(raw,center,valid,model,movement)
    # Only cross-bank links are used. Avoid computing intra-bank distances.
    def rows(bank):
        return dict(rows=report['rows'][:4]+[
            screen(raw,[q],cal,detect)['rows'][0] for q in bank[4:]])
    pairs = cross_pairs(raw,[first,last],[rows(first),rows(last)])
    ranks = [[*replay_cost(raw,first[j],last[k]),j,k] for _,j,k in pairs]
    ranked,_ = trajectory_rank(raw,center,valid,ranks)
    data['ranked'] = ranked
    if ranked:
        err,weight,j,k = ranked[0]
        single = min(replay_cost(raw,base[h],base[h])[0] for h in ids)
        if prefer_pair(clear,gains,err,single):
            data['selected'] = [16+j,32+k]
    return np.concatenate([base,first,last]),data


def coverage(rows, pairs, ids):
    """Count a pair only when two separate selected pictures match it."""
    hits = [[j for j in ids if row[j]['old']] for row in rows]
    return [sum(bool(g) for g in hits),
            sum(any(a!=b for a in hits[u] for b in hits[v]) for u,v in pairs),
            sum(any(all(row[j]['local']) for j in group) for row,group in zip(rows,hits))]


def bands(y):
    import cv2
    a = y.astype('f')
    levels = [a]+[cv2.GaussianBlur(a,(0,0),s) for s in (1.,2.5,6.,12.)]
    return np.stack([x-z for x,z in zip(levels,levels[1:])],-1)


def stats(y, valid):
    from portrait_pose_control_1012 import WINDOWS
    b = bands(y)
    x = []
    for u,v,w in WINDOWS:
        zone = np.s_[v:v+88,u:u+w]
        mask = valid[zone]>=.999
        rms = np.sqrt((b[zone][mask]**2).mean(0)+.04) if mask.any() else np.ones(4)
        x.append(np.log(rms))
    return np.array(x)


def design(x):
    local = np.asarray(x,float)
    if local.shape!=(4,4) or not np.isfinite(local).all():
        raise ValueError('invalid region strengths')
    return np.column_stack((local,np.tile(local.mean(0),(4,1)),np.eye(4)))


def fit_energy(samples):
    """Predict log energy from the observed face, not the generated candidates."""
    xs,ys = [],[]
    for frames,valid in samples:
        if frames.shape!=(5,512,512) or valid.shape!=(512,512):
            raise ValueError('expected aligned observations and four training exposures')
        source = stats(frames[0],valid)
        xs.append(design(source))
        ys.append(np.median([stats(q,valid) for q in frames[1:]],0))
    x,y = np.vstack(xs),np.vstack(ys)
    return np.linalg.solve(x.T@x+np.eye(12)*2,x.T@y)


def balance(raw, donor, valid, model):
    """Match measured fine and middle band amplitudes while keeping donor geometry."""
    import cv2
    from portrait_pose_control_1012 import WINDOWS
    if (raw.shape!=(512,512,3) or donor.shape!=raw.shape or valid.shape!=raw.shape[:2]
            or model.shape!=(12,4) or not np.isfinite(model).all()):
        raise ValueError('invalid input geometry or model')
    y,z = (cv2.cvtColor(pic,cv2.COLOR_BGR2GRAY) for pic in (raw,donor))
    target = design(stats(y,valid))@model
    residual = np.zeros((512,512),'f')
    v,u = np.indices(y.shape,dtype='f')
    weights = np.stack([np.exp(-.5*(((u-x-w/2)/(w*.45))**2+((v-h-44)/40)**2))
                        for x,h,w in WINDOWS])
    weights /= np.maximum(weights.sum(0),1.)
    weights *= (valid>=.999)
    for _ in range(3):
        current = z.astype('f')+residual
        shift = np.clip(target-stats(current,valid),-.4,.4)
        gains = np.expm1(shift[:,:2]*.72).astype('f')
        delta = np.einsum('kxy,kc,xyc->xy',weights,gains,bands(current)[...,:2])
        residual = np.clip(residual+delta,-16.,16.)
    return np.rint(donor+residual[...,None]).clip(0,255).astype('uint8')


def sensor_mix(raw, donor, valid, affine):
    """Keep more measured signal when the aligned face oversamples the sensor."""
    import cv2
    mat = np.asarray(affine,dtype=float)
    if mat.shape!=(2,3) or not np.isfinite(mat).all():
        raise ValueError('invalid image transform')
    scale = np.sqrt(abs(np.linalg.det(mat[:,:2])))
    if scale<1.e-5:
        raise ValueError('singular image transform')
    if raw.shape!=donor.shape or valid.shape!=raw.shape[:2]:
        raise ValueError('invalid support')
    # A two-pixel feature needs at least one independent source sample.
    # Downweight residuals by the fraction of independent samples in an area.
    residual = donor.astype('f')-raw
    fraction = min(1.,(2./scale)**2)
    fine = min(1.,fraction**2)
    low = cv2.GaussianBlur(residual,(0,0),float(max(1.,min(scale,8.))))
    delta = fraction*low+fine*(residual-low)
    return np.clip(np.rint(raw+delta*(valid>=.999)[...,None]),0,255).astype('uint8')


def anchored(raw, anchor, alternatives, cal, detect):
    """Keep a supported central view while testing complementary exposure states."""
    from portrait_exposure_replay_1038 import screen,choose
    pool = np.stack([anchor,*alternatives])
    report = screen(raw,pool,cal,detect,shape_cutoff=.16)
    links = {j for i,j in report['links'] if i==0}
    scores = [r['train']+r['eye'] if j==0 or j in links else None
              for j,r in enumerate(report['rows'])]
    # The anchor is already gated and participates in every maximal set.
    return choose(scores,report['links']),report