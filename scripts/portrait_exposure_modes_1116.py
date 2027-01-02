"""Cross-video exposure variation learned from paired single-image restorations."""
import cv2
import numpy as np


def gray(pic):
    return cv2.cvtColor(pic,cv2.COLOR_BGR2GRAY).astype('f')


def blur(x,s):
    return cv2.GaussianBlur(x,(0,0),s)


def basis(raw,experts,donors,valid):
    """Same inputs for training and inference. No access to the short exposures."""
    if (raw.shape!=(512,512,3) or experts.shape!=(12,*raw.shape) or
            (donors is not None and donors.shape!=(16,*raw.shape)) or valid.shape!=raw.shape[:2] or
            any(x is not None and x.dtype!=np.uint8 for x in (raw,experts,donors)) or
            not np.isfinite(valid).all()):
        raise ValueError('expected supported BGR8 observations')
    y = gray(raw)
    base = blur(y,6.)
    patches = np.stack([gray(x) for x in experts])
    pool = patches if donors is None else np.stack([gray(x) for x in donors])
    # Conditioning on camera detail, expert agreement and generator instability.
    stable = np.median(pool,axis=0)
    texture = pool-np.stack([blur(x,6.) for x in pool])
    spread = np.std(texture,axis=0)
    src = [y,*[.5*(a+b) for a,b in zip(patches[::4],patches[2::4])],
           patches[1::4].mean(0),stable,pool[4] if donors is not None else patches[0]]
    scale = np.sqrt(blur((y-base)**2,9.)+9.)
    reliable = 1./(1.+blur(spread,5.)/scale)
    strong = scale/(8.+scale)
    planes = []
    for j,z in enumerate(src):
        b = [z,blur(z,1.),blur(z,2.5),blur(z,6.)]
        for hi,lo in zip(b,b[1:]):
            band = hi-lo
            planes.extend((band,band*strong,band*reliable))
        # A coherent offset changes facial geometry. Learn its directions from
        # the frame-wise deviations without assuming a shutter trajectory.
        if j in (0,1,5):
            for s in (1.,3.):
                for k in (0,1):
                    planes.append(cv2.Sobel(blur(z,s),-1,k,1-k,scale=.125*s))
    return np.stack(planes,axis=-1),scale,base


def statistics(inputs,targets,mask):
    x,scale,base = inputs
    if (targets.shape!=(7,512,512,3) or targets.dtype!=np.uint8 or
            mask.shape!=scale.shape or not np.isfinite(mask).all()):
        raise ValueError('expected seven registered exposures with shared support')
    keep = np.zeros_like(mask,dtype=bool)
    keep[160:424:2,96:416:2] = True
    keep &= mask>=.999
    if keep.sum()<1024:
        raise ValueError('insufficient paired support')
    a = (x[keep]/scale[keep,None]).astype(float)
    y = np.stack([(gray(t)[keep]-base[keep])/scale[keep] for t in targets],1)
    return a.T@a/len(a),a.T@y.clip(-8,8)/len(a)


def fit(records,excluded):
    """Each record is (video, Gram, cross). Exclude the entire evaluation video."""
    train = [(a,b) for video,a,b in records if video!=excluded]
    if len(train)<2:
        raise ValueError('more training observations needed')
    gram,target = (np.stack(v) for v in zip(*train))
    if (gram.ndim!=3 or gram.shape[1]!=gram.shape[2] or
            target.shape!=(*gram.shape[:2],7) or not np.isfinite(gram).all() or
            not np.isfinite(target).all()):
        raise ValueError('invalid training moments')
    avg = gram.mean(0)
    reg = avg+.002*np.eye(len(avg))
    center = np.linalg.solve(reg,target.mean((0,2)))
    # PCA of seven short-exposure deviations per observation, in the
    # predicted-image metric. The mean residual of each clip cancels.
    delta = target-target.mean(2,keepdims=True)
    filters = np.linalg.solve(reg,delta.transpose(1,0,2).reshape(len(avg),-1))
    root = np.linalg.cholesky(reg)
    u,s,_ = np.linalg.svd(root.T@filters,full_matrices=False)
    modes = np.linalg.solve(root.T,u[:,:3]*s[:3]/np.sqrt(filters.shape[1]))
    return np.column_stack([center,modes]).astype('f')


def render(raw,valid,inputs,model):
    x,scale,base = inputs
    if (model.shape!=(x.shape[-1],4) or not np.isfinite(model).all()
            or valid.shape!=base.shape or raw.shape!=(*base.shape,3)):
        raise ValueError('invalid exposure model')
    y = gray(raw)
    center,*axes = (x@model).transpose(2,0,1)
    smooth = blur(center,1.6)
    fine = center-smooth
    # Include a detail-preserving central estimate and opposed structural modes.
    weight = cv2.erode((valid>=.999).astype('f'),np.ones((11,11),'uint8'))
    def encode(delta):
        change = np.clip(delta,-3.*scale,3.*scale)*weight
        return np.rint(raw+change[...,None]).clip(0,255).astype('uint8')
    shift = base+center-y
    boosted = shift+.68*fine+.14*smooth
    views = [encode(shift),encode(boosted)]
    for axis in axes:
        views.extend(encode(boosted+sign*1.8*axis) for sign in (-1,1))
    return np.stack(views)


def preserve(raw,valid,views,experts,matrix):
    """Transfer only slow changes from fitted modes, retaining sensor-band phase."""
    from portrait_sensor_expert_1114 import unstable
    mat = np.asarray(matrix,float)
    if (mat.shape!=(2,3) or not np.isfinite(mat).all() or
            raw.shape!=(512,512,3) or valid.shape!=raw.shape[:2] or
            views.shape!=(8,*raw.shape) or experts.shape!=(12,*raw.shape)
            or any(z.dtype!=np.uint8 for z in (raw,views,experts))):
        raise ValueError('invalid transfer inputs')
    scale = np.sqrt(abs(np.linalg.det(mat[:,:2])))
    if scale<1.e-5:
        raise ValueError('singular alignment')
    y = gray(raw)
    slow = np.stack([blur(gray(pic)-y,2.6) for pic in views])
    # Restore at native scale, using reflection agreement to damp novel edges.
    weight = np.minimum(1.,(2./scale)**2)*(valid>=.999)
    result = []
    for j in (0,4,8):
        a,b = experts[j],experts[j+2]
        if unstable(raw,a) or unstable(raw,b):
            continue
        left,right = gray(a)-y,gray(b)-y
        resid = (left+right)*.5
        signal = blur(resid**2,4.)
        disagreement = blur((left-right)**2,4.)
        confidence = (signal+2.)/(signal+2.+disagreement)
        detail = resid-blur(resid,2.6)
        base = weight*(confidence*detail+.45*blur(resid,2.6))
        for gain in (.6,1.25):
            delta = gain*base+weight*.42*slow[0]
            result.append(np.rint(raw+delta[...,None]).clip(0,255).astype('uint8'))
        if j==0:
            for shift in slow[2:]:
                delta = base+weight*(shift-.58*slow[0])
                result.append(np.rint(raw+delta[...,None]).clip(0,255).astype('uint8'))
    return np.stack(result) if result else np.empty((0,*raw.shape),'uint8')


def transplant(raw,valid,views,experts,donors,matrix):
    """Inject donor microstructure into weak patches of a supported motion estimate."""
    from portrait_sensor_expert_1114 import unstable
    from portrait_decoder_agreement_1108 import gradient,similarity
    if donors.shape not in ((4,512,512,3),(16,512,512,3)) or donors.dtype!=np.uint8:
        raise ValueError('expected display probes')
    preserved = preserve(raw,valid,views,experts,matrix)
    if not len(preserved):
        return preserved
    y = gray(raw)
    trusted = gray(preserved[0])
    grad = gradient(blur(trusted,2.))
    scale = np.sqrt(abs(np.linalg.det(np.asarray(matrix)[:,:2])))
    support = cv2.erode((valid>=.999).astype('f'),np.ones((9,9),'uint8'))
    strength = np.clip(2./scale,.34,1.)*support
    # Compare dispersion of the observed high pass to that of a donor.
    def rms(a):
        return np.sqrt(cv2.boxFilter(a*a,-1,(25,25))+.16)
    fine = trusted-blur(trusted,1.25)
    observed = rms(fine)
    medium = trusted-blur(trusted,4.)
    out = []
    for k in ((4,2,5,0) if len(donors)==16 else range(4)):
        donor = gray(donors[k])
        edge = similarity(grad,gradient(blur(donor,2.)))
        high = donor-blur(donor,1.25)
        low = donor-blur(donor,4.)
        ratio = np.minimum(1.,observed/rms(high))
        # Asymmetric: strong sensor detail takes precedence over a visually
        # sharper alternative with inconsistent local edge polarity.
        high = high*np.minimum(1.,(observed+1.25)/rms(high))
        low = low*np.minimum(1.,(rms(medium)+2.)/rms(low))
        modulation = strength*(.32+.68*np.sqrt(edge))*(1.-.55*ratio)
        for gain in (.48,.95):
            delta = gain*modulation*(.78*high+.52*low-.4*fine)
            pic = np.rint(raw+(trusted-y+delta)[...,None]).clip(0,255).astype('uint8')
            if not unstable(raw,pic):
                out.append(pic)
    return np.stack(out) if out else np.empty((0,*raw.shape),'uint8')


def select(raw,pics,cal,detect):
    """Use only structures supported by the observation for the final selection."""
    from portrait_exposure_replay_1038 import screen,choose
    from portrait_display_probes_1115 import clarity,periodicity
    if not len(pics):
        return [],dict(rows=[],links=[],ids=[])
    report = screen(raw,pics,cal,detect,shape_cutoff=.16)
    values = []
    for j,(pic,row) in enumerate(zip(pics,report['rows'])):
        row.update(clarity=clarity(pic,cal),periodicity=periodicity(pic))
        eligible = (row['clear'] and min(row['eye'],row['train'])>=.55
                    and row['detector']>=.32 and row['periodicity']<=.05)
        values.append(row['eye']+row['train']-.008*(j>=2) if eligible else None)
    return choose(values,report['links']),report


def infer(raw,valid,experts,donors,matrix,model,cal,detect):
    """One aligned photo and banks derived from it, using a pre-fitted sensor model."""
    views = render(raw,valid,basis(raw,experts,None,valid),model)
    pics = transplant(raw,valid,views,experts,donors,matrix)
    ids,report = select(raw,pics,cal,detect)
    return pics[ids],dict(ids=ids,screen=report)


def register(raw,pic):
    """Fit coarse landmark motion to local contrast, never copying raw pixels."""
    if (raw.shape!=(512,512,3) or pic.shape!=raw.shape or
            raw.dtype!=np.uint8 or pic.dtype!=np.uint8):
        raise ValueError('expected aligned 512px BGR8 faces')
    def normalized(y):
        mid = blur(y,3.)-blur(y,16.)
        return mid/np.sqrt(blur(mid**2,14.)+12.)
    y = normalized(gray(raw))
    target = normalized(gray(pic))
    v,u = np.indices(y.shape,dtype='f')
    dx,dy = np.zeros_like(u),np.zeros_like(v)
    def warp(a):
        return cv2.remap(a,u+dx,v+dy,cv2.INTER_CUBIC,borderMode=cv2.BORDER_REFLECT101)
    for width in (19.,14.,10.):
        q = warp(target)
        a,b = [cv2.Sobel(q,-1,k,1-k,scale=.125) for k in (1,0)]
        error = np.clip(y-q,-1.,1.)
        # Small smooth displacements only where both directions are observable.
        def window(z):
            return cv2.resize(blur(cv2.resize(z,(128,128),interpolation=cv2.INTER_AREA),
                                   width/4.),(512,512),interpolation=cv2.INTER_CUBIC)
        aa,ab,bb = window(a*a)+.002,window(a*b),window(b*b)+.002
        ax,bx = window(a*error),window(b*error)
        det = np.maximum(aa*bb-ab*ab,4.e-6)
        dx += np.clip((bb*ax-ab*bx)/det,-2.,2.)
        dy += np.clip((aa*bx-ab*ax)/det,-2.,2.)
    return warp(pic)


def use_transfer(raw,score,cal,available,*,threshold=.75):
    """Avoid changing resolved inputs or faces with unreliable alignment."""
    from portrait_reference_gate_1031 import features,resolved
    if not 0.<=threshold<=1. or not 0.<=score<=1.:
        raise ValueError('invalid alignment confidence')
    return bool(available and score>=threshold and not resolved(features(raw),cal))


def route(raw,score,cal,baseline,transfer,joint):
    """Prefer measured detail for resolved inputs when the joint fit passed."""
    if use_transfer(raw,score,cal,len(transfer)):
        return transfer
    return joint if len(joint) else baseline