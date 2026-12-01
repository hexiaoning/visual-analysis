"""Rank sharp gallery photographs from a single quantized observation."""

import numpy as np

from portrait_thumbnail_registration import shape_descriptors


def observation_views(images):
    """Encode visible structure and color independently in aligned portraits."""
    values = np.asarray(images, dtype=np.float32)
    if (values.ndim != 4 or values.shape[1] != values.shape[2] or values.shape[-1] != 3
            or not values.size or not np.isfinite(values).all() or values.min() < 0 or values.max() > 255):
        raise ValueError('Expected a bank of finite square BGR observations in [0, 255]')
    side = values.shape[1]
    y, x = (np.mgrid[:side, :side].astype(np.float32)+.5) / side
    windows = ((.50, .51, .33, .37), (.50, .42, .27, .105),
               (.50, .55, .135, .155), (.50, .68, .205, .115),
               (.34, .43, .135, .10), (.66, .43, .135, .10))
    weights = np.stack([np.exp(-.5*(((x-u)/w)**2+((y-v)/h)**2)) for u,v,w,h in windows])
    gray = values @ np.array([.114, .587, .299], dtype=np.float32)
    structure = [shape_descriptors(gray, weight) for weight in weights]
    seen = ((values > 4.) & (values < 251.)).mean(axis=-1, dtype=np.float32)
    signals = (values[..., (0, 2)]-values[..., 1:2]) / np.maximum(values.sum(axis=-1, keepdims=True), 1.)
    colors = (signals*(seen*np.sqrt(weights[0]))[..., None]).reshape(len(values), -1)
    colors /= np.maximum(np.linalg.norm(colors, axis=1, keepdims=True), 1.e-5)
    reliability = (seen*weights[0]).sum(axis=(1, 2)) / weights[0].sum()
    return (*structure, colors), reliability


def pair_retrieval_features(query, gallery, reliability):
    """Compare visible parts and let their useful weights depend on clipping."""
    similarities = np.stack([left @ right.T for left,right in zip(query,gallery,strict=True)], axis=-1)
    return pair_features_from_similarities(similarities, reliability)


def pair_features_from_similarities(similarities, reliability):
    """Turn view-wise scores from either device into ranking features."""
    similarities = np.asarray(similarities, dtype=np.float32)
    if similarities.ndim != 3 or similarities.shape[-1] != 7 or not similarities.size:
        raise ValueError('Expected six structural views and one color view')
    certainty = np.asarray(reliability, dtype=np.float32)
    if (certainty.shape != (len(similarities),) or not np.isfinite(certainty).all()
            or certainty.min() < 0 or certainty.max() > 1.+1.e-5):
        raise ValueError('Expected one visibility fraction per query')
    # Local agreement and its minimum are separate evidence. One unusually
    # similar component must not hide disagreement elsewhere in the face.
    eyes = similarities[..., 4:6].min(axis=-1, keepdims=True)
    face = similarities[..., 1:4].min(axis=-1, keepdims=True)
    base = np.concatenate((similarities,eyes,face),axis=2)
    return np.concatenate((base,base*(1.-certainty[:,None,None])),axis=2)


def fit_retrieval_preferences(differences, importance, *, penalty=.01):
    """Fit a regularized logistic preference for higher-appearance matches."""
    differences = np.asarray(differences, dtype=np.float64)
    importance = np.asarray(importance, dtype=np.float64)
    if (differences.ndim != 2 or not all(differences.shape)
            or importance.shape != (len(differences),) or not np.isfinite(differences).all()
            or not np.isfinite(importance).all() or importance.min() < 0 or importance.sum() <= 0
            or not np.isfinite(penalty) or penalty <= 0):
        raise ValueError('Expected finite preference differences and positive importance and penalty')
    importance = importance/importance.sum()
    scale = np.maximum(.02, np.sqrt((np.square(differences)*importance[:,None]).sum(axis=0)))
    design = differences/scale
    ridge = np.eye(design.shape[1])*penalty
    coefficients = np.zeros(design.shape[1])
    for _ in range(20):
        residual = 1./(1.+np.exp(np.clip(design@coefficients,-45,45)))
        gradient = ridge@coefficients-design.T@(importance*residual)
        curvature = (design.T*(importance*residual*(1.-residual)))@design+ridge
        step = np.linalg.solve(curvature,gradient)
        coefficients -= step
        if np.max(np.abs(step)) < 1.e-7:
            break
    return (coefficients/scale).astype(np.float32)


def select_route_candidates(orders, quotas):
    """Take distinct candidates from multiple ranked views at a fixed budget."""
    orders = np.asarray(orders)
    quotas = np.asarray(quotas)
    if (orders.ndim != 2 or orders.dtype.kind not in 'iu' or quotas.shape != (len(orders),)
            or quotas.dtype.kind not in 'iu' or not quotas.size or quotas.min() < 0):
        raise ValueError('Expected one integral quota per ranked gallery route')
    budget = int(quotas.sum())
    if not 0 < budget <= orders.shape[1]:
        raise ValueError('Each route must cover the fixed candidate budget')
    selected = []
    used = set()
    for order, slots in zip(orders, quotas, strict=True):
        if not slots:
            continue
        prefix = order[:budget].tolist()
        if len(set(prefix)) != budget:
            raise ValueError('Ranked candidates within a route must be distinct')
        choices = [x for x in prefix if x not in used][:int(slots)]
        selected.extend(choices)
        used.update(choices)
    return selected
