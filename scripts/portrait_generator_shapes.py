"""Generate alternative facial structures inside the offline GFPGAN decoder."""
from itertools import combinations

import cv2
import numpy as np

import portrait_joint_heads as joint
import portrait_style_feedback as feedback


def steer(model):
    """Insert sampling before the 128px refinement convolution. Leave RGB skip intact."""
    import openvino as ov

    name = '/network/stylegan_decoder/Concat_4'
    nodes = [n for n in model.get_ordered_ops() if n.friendly_name == name]
    if len(nodes) != 1 or list(nodes[0].output(0).shape) != [1, 256, 128, 128]:
        raise ValueError("Expected GFPGAN 1.4 spatial features")
    features = nodes[0].output(0)
    readers = list(features.get_target_inputs())
    grid = ov.opset13.parameter([1, 128, 128, 2], np.float32, name='facial_grid')
    sampler = ov.opset13.grid_sample(nodes[0], grid, dict(
        align_corners=False, mode='bicubic', padding_mode='border'), name='facial_sampling')
    for reader in readers:
        reader.replace_source_output(sampler.output(0))
    model.add_parameters([grid])
    model.validate_nodes_and_infer_types()


def _centers(primary):
    lum = cv2.cvtColor(primary, cv2.COLOR_BGR2GRAY).astype(np.float32)
    shade = cv2.GaussianBlur(lum, (0, 0), 12.)
    ink = np.maximum(0., shade-cv2.GaussianBlur(lum, (0, 0), 2.))
    y, x = np.indices(lum.shape, dtype=np.float32)
    for u, v, w, h in ((194., 241., 25., 13.), (318., 241., 25., 13.),
                       (256., 302., 25., 12.), (256., 365., 35., 16.)):
        weight = (ink+.75)*np.exp(-.5*(((x-u)/w)**2+((y-v)/h)**2))
        yield (float((x*weight).sum()/weight.sum()), float((y*weight).sum()/weight.sum()))


def grid(centers, shape):
    """Integrate a smooth local velocity field in 512px face coordinates."""
    centers = tuple(centers)
    eyes, nose, mouth = shape
    y, x = np.indices((128, 128), dtype=np.float32)*4.+1.5
    u, v = x.copy(), y.copy()
    for _ in range(6):
        du, dv = np.zeros_like(x), np.zeros_like(y)
        for (cx, cy), (width, height, sx, sy) in zip(centers, (
                (37., 17., 0., eyes), (37., 17., 0., eyes),
                (30., 19., nose, 0.), (46., 20., -.35*mouth, mouth))):
            dx, dy = u-cx, v-cy
            radius = (dx/width)**2+(dy/height)**2
            mask = np.maximum(1.-radius/5., 0.)**3
            du += dx*sx*mask
            dv += dy*sy*mask
        u += du/6.
        v += dv/6.
    return (np.stack([u, v], axis=2)[None]+.5)/256.-1.


def _prepare(raw, predict, encode, decode):
    camera = joint.BlockMeanCamera(512//joint._side(raw))

    def preview(x):
        return cv2.resize(next(joint.candidates(x, predict)), (512, 512), interpolation=cv2.INTER_CUBIC)

    identity = grid((), (0., 0., 0.))
    initial = encode(preview(raw))
    pic = decode((*initial, identity))
    low = camera.forward(pic)
    if np.array_equal(raw, low):
        return initial, pic
    repeated = encode(preview(low))[:9]
    sharp = encode(pic)[:9]
    corrected = feedback._correct(initial, repeated, sharp, 1., .6)
    revised = decode((*corrected, identity))

    def error(a):
        return np.mean((np.float32(a)-raw)**2)
    if error(camera.forward(revised)) < error(low):
        return corrected, revised
    return initial, pic


# Combine the signs of each pair of changes in all four ways.
SHAPES = ((.61, -.31, .65), (-.39, .34, .65),
          (.61, .34, -.45), (-.39, -.31, -.45))


def _pack(indices, different, errors):
    # The central prediction can resemble both ends of a visible range.
    # Keep it on ties, but do not let it collapse a pair into one image.
    for size in range(len(indices), 0, -1):
        possible = [g for g in combinations(indices, size)
                    if all(different[i, j] for i, j in combinations(g, 2))]
        if possible:
            return min(possible, key=lambda g: (0 not in g, sum(errors[i] for i in g)))
    return ()


def select(pics, errors, landmarks=None):
    import portrait_opening as opening
    import portrait_shared_appearance as shared

    if (not 1 <= len(pics) <= 5 or len(errors) != len(pics)
            or not all(np.isfinite(e) and e >= 0 for e in errors)):
        raise ValueError("Invalid image or error count")
    eligible = [i for i, e in enumerate(errors) if e**2 <= 2.*errors[0]**2]
    signatures = {i: joint.bands(cv2.resize(pics[i], (128, 128), interpolation=cv2.INTER_AREA))
                  for i in eligible}
    heights = {}
    fine = {}

    def measured(i):
        if i not in heights:
            heights[i] = opening.measure(pics[i], landmarks)
        return heights[i]

    def detail(i):
        if i not in fine:
            fine[i] = shared.band(pics[i], (1.4, 7.))
        return fine[i]

    different = {}
    for i, j in combinations(eligible, 2):
        ok = joint.distinct(signatures[i], signatures[j])
        if not ok and landmarks is not None:
            delta = shared.distance(detail(i), detail(j))
            if max(min(delta['left'], delta['right']), delta['mouth']) >= .15:
                ok = opening.change(measured(i), measured(j), delta) is not None
        different[i, j] = ok
    return _pack(eligible, different, errors)


def generate(raw, predict, encode, decode, *, landmarks=None):
    camera = joint.BlockMeanCamera(512//joint._side(raw))
    features, center = _prepare(raw, predict, encode, decode)
    centers = tuple(_centers(center))
    images, errors = [], []
    for shape in (None, *SHAPES):
        pic = center if shape is None else decode((*features, grid(centers, shape)))
        delta = camera.forward(pic).astype(np.float32)-raw
        errors.append(float(np.sqrt(np.mean(delta**2))))
        projected = camera.project_smooth(raw, pic)
        if not camera.contains(raw, projected):
            raise ArithmeticError("Result failed replay")
        images.append(projected)
    return images, errors, select(images, errors, landmarks)
