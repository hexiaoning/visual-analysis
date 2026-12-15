"""Single-image proposals from an exact 16 or 32px block-average observation."""
from itertools import combinations

import cv2
import numpy as np

from portrait_preimage import BlockMeanCamera


def _side(raw):
    if (not isinstance(raw, np.ndarray) or raw.dtype != np.uint8
            or raw.shape not in ((16, 16, 3), (32, 32, 3))):
        raise ValueError("Expected a square 16px or 32px BGR8 observation")
    return raw.shape[0]


def condition(raw):
    side = _side(raw)
    gray = cv2.cvtColor(raw, cv2.COLOR_BGR2GRAY).astype(np.float32)
    if side == 16:
        gray = cv2.copyMakeBorder(gray, 8, 8, 8, 8, cv2.BORDER_REFLECT_101)
    return ((gray-127.)/56.)[None, None]


def candidates(raw, predict):
    """Return the common estimate followed by four simultaneous predictions."""
    side = _side(raw)
    residuals = np.asarray(predict(condition(raw)), dtype=np.float32)
    if residuals.shape != (1, 4, 16, 32, 32) or not np.isfinite(residuals).all():
        raise ValueError("Expected four finite subpixel predictions")
    residuals = residuals[0]-residuals[0].mean(1, keepdims=True)
    base = cv2.resize(raw.astype(np.float32), (4*side, 4*side), interpolation=cv2.INTER_CUBIC)
    center = residuals.mean(0)
    # Bound extrapolation to avoid amplifying a single outlier without limit.
    variants = center+1.9*np.tanh((residuals-center)*1.25)
    camera = BlockMeanCamera(128//side)
    for offset in (center, *variants):
        plane = offset.reshape(4, 4, 32, 32).transpose(2, 0, 3, 1).reshape(128, 128)
        if side == 16:
            plane = plane[32:96, 32:96]
        pic = base+24.*plane[..., None]
        if side == 16:
            pic = cv2.resize(pic, (128, 128), interpolation=cv2.INTER_CUBIC)
        draft = np.rint(np.clip(pic, 0., 255.)).astype(np.uint8)
        yield camera.project_smooth(raw, draft)


def bands(image):
    if image.shape != (128, 128, 3) or image.dtype != np.uint8:
        raise ValueError("Expected a 128px BGR8 image")
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY).astype(np.float32)

    def field(a, b):
        diff = cv2.GaussianBlur(gray, (0, 0), a)-cv2.GaussianBlur(gray, (0, 0), b)
        return tuple(diff[y-h:y+h, x-w:x+w] for x, y, h, w in (
            (48, 60, 7, 10), (80, 60, 7, 10), (64, 75, 8, 9), (64, 92, 7, 13)))

    return field(.45, 2.), field(.95, 3.)


def _distance(a, b):
    if min(a.std(), b.std()) < 2.:
        return 0.
    corr = cv2.matchTemplate(a, b, cv2.TM_CCOEFF_NORMED)
    return max(0., 1.-float(corr[0, 0]))


def distinct(left, right):
    fine, broad = ([_distance(x, y) for x, y in zip(a, b)]
                   for a, b in zip(left, right))
    # The same feature must move at both scales. Reject pure contrast changes.
    return (max(fine) >= .18 and np.mean(fine) >= .08 and
            any(f >= .15 and g >= .11 for f, g in zip(fine, broad)))


def select(images):
    """Keep the consensus and a largest mutually different subset of the heads."""
    if not 1 <= len(images) <= 5:
        raise ValueError("Expected one to five proposals")
    signatures = list(map(bands, images))
    pairs = {(a, b): distinct(signatures[a], signatures[b])
             for a, b in combinations(range(len(images)), 2)}
    for k in range(len(images)-1, -1, -1):
        for tail in combinations(range(1, len(images)), k):
            group = (0, *tail)
            if all(pairs[p] for p in combinations(group, 2)):
                return group


def reinforce(primary, peer):
    """Strengthen shared contours without replacing the primary's fine texture."""
    def layer(image):
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY).astype(np.float32)
        mid = cv2.GaussianBlur(gray, (0, 0), 1.3)
        broad = cv2.GaussianBlur(gray, (0, 0), 7.3)
        return mid-broad, gray-mid

    edge, grain = layer(primary)
    second, _ = layer(peer)
    # A fading or reversed edge in the other view should not justify a boost.
    evidence = cv2.GaussianBlur(edge*second, (0, 0), 5.)
    power = cv2.GaussianBlur(edge**2+second**2, (0, 0), 5.)
    agree = np.clip(2.*evidence/(power+10.), 0., 1.)
    # Only change the central features, not the backdrop, hair or jaw.
    y, x = np.indices(edge.shape, dtype=np.float32)
    radius = np.hypot((x-256.)/123., (y-296.)/116.)
    window = np.clip((1.28-radius)/.38, 0., 1.)
    contour = (.85*edge+.15*second)*agree*window
    adj = 40.*np.tanh(.72*contour/40.)-.30*window*grain
    image = primary.astype(np.float32)+adj[..., None]
    return np.rint(np.clip(image, 0., 255.)).astype(np.uint8)


def peer_view(raw, predict, restore):
    """Reverse the left-right and crop perturbations before exact reprojection."""
    mirror = cv2.flip(raw, 1)
    center = next(candidates(mirror, predict))
    affine = cv2.getRotationMatrix2D((256., 300.), 0., .86)
    frame = cv2.resize(center, (512, 512), interpolation=cv2.INTER_CUBIC)
    crop = cv2.warpAffine(frame, affine, (512, 512), borderMode=cv2.BORDER_REFLECT_101)
    result = restore(crop)
    if not isinstance(result, np.ndarray) or result.shape != frame.shape or result.dtype != np.uint8:
        raise ValueError("Invalid reflected prediction")
    face = cv2.warpAffine(result, cv2.invertAffineTransform(affine), (512, 512))
    return cv2.flip(face, 1)


def independent_views(raw, rows, mirror):
    """Refine the common estimate and admit a distinct reflected alternative."""
    camera = BlockMeanCamera(512//_side(raw))
    peer = camera.project_smooth(raw, mirror)
    index, primary = rows[0]
    refined = camera.project_smooth(raw, reinforce(primary, peer))
    # A refinement must never suppress an existing alternative.
    def features(image):
        return bands(cv2.resize(image, (128, 128), interpolation=cv2.INTER_AREA))

    first = features(refined)
    if any(not distinct(first, features(pic)) for _, pic in rows[1:]):
        refined = primary
    pool = [(index, refined), *rows[1:], (5, peer)]
    seen = []
    keep = []
    for key, image in pool:
        if not np.array_equal(camera.forward(image), raw):
            raise ArithmeticError("Refined candidate failed replay")
        signature = features(image)
        if all(distinct(signature, prior) for prior in seen):
            keep.append((key, image))
            seen.append(signature)
    return keep


def extend_selection(kept, extra):
    """Retain every prior selection and compare additions on final pixels."""
    if len(kept) > 6 or len(extra) > 5 or not kept:
        raise ValueError("Expected one to six retained images and up to five additions")
    signatures = {}
    for index, pic in [*kept, *extra]:
        if index in signatures:
            raise ValueError("Repeated candidate index")
        signatures[index] = bands(cv2.resize(pic, (128, 128), interpolation=cv2.INTER_AREA))
    fixed = [i for i, _ in kept]
    eligible = [(i, pic) for i, pic in extra
                if all(distinct(signatures[i], signatures[j]) for j in fixed)]
    for size in range(len(eligible), 0, -1):
        for group in combinations(eligible, size):
            if all(distinct(signatures[a], signatures[b])
                   for (a, _), (b, _) in combinations(group, 2)):
                return [*kept, *group]
    return kept


def guided_views(raw, primary, predict):
    """Use one full render and a separate learned contour ensemble."""
    camera = BlockMeanCamera(512//_side(raw))
    if not np.array_equal(camera.forward(primary), raw):
        raise ValueError("Expected a replayable primary image")
    source = cv2.cvtColor(primary, cv2.COLOR_BGR2GRAY).astype(np.float32)
    y, x = np.indices(source.shape, dtype=np.float32)
    radius = np.hypot((x-256.)/122., (y-295.)/117.)
    window = np.clip((1.25-radius)/.34, 0., 1.)

    def layer(gray):
        return cv2.GaussianBlur(gray, (0, 0), 1.3)-cv2.GaussianBlur(gray, (0, 0), 7.3)

    anchor = cv2.resize(source, (128, 128), interpolation=cv2.INTER_AREA)
    for index, guide in enumerate(candidates(raw, predict)):
        gray = cv2.cvtColor(guide, cv2.COLOR_BGR2GRAY).astype(np.float32)
        edge = layer(cv2.resize(gray, (512, 512), interpolation=cv2.INTER_CUBIC))
        proposal = primary
        if index:
            # Sample the render at corresponding positions in the predicted face.
            flow = cv2.calcOpticalFlowFarneback(gray, anchor, None, .5, 2, 11, 4, 5, 1.1, 0)
            flow = cv2.resize(flow, (512, 512), interpolation=cv2.INTER_LINEAR)
            dx, dy = (7.*np.tanh(flow*.75)*window[..., None]).transpose(2, 0, 1)
            proposal = cv2.remap(primary, x+dx, y+dy, cv2.INTER_CUBIC)
        lum = cv2.cvtColor(proposal, cv2.COLOR_BGR2GRAY).astype(np.float32)
        detail = layer(lum)
        cross = cv2.GaussianBlur(edge*detail, (0, 0), 5.)
        energy = cv2.GaussianBlur(edge**2+detail**2, (0, 0), 5.)
        agree = np.clip(2.*cross/(energy+12.), 0., 1.)
        gain = agree*(.90*detail+.10*edge)
        change = 44.*np.tanh(1.05*gain/44.)
        if index:
            change += .47*(edge-detail)
        image = proposal.astype(np.float32)+(window*change)[..., None]
        draft = np.rint(np.clip(image, 0., 255.)).astype(np.uint8)
        pic = camera.project_smooth(raw, draft)
        if not np.array_equal(camera.forward(pic), raw):
            raise ArithmeticError("Guided proposal failed replay")
        yield pic


def guided_selection(raw, rows, predict):
    """Retain the anchor and compare all proposed images against it and each other."""
    extra = list(enumerate(guided_views(raw, rows[0][1], predict), 6))
    return extend_selection(rows, extra)


def high_resolution(raw, predict, restore, *, reflected=False, all_heads=False, edges=None):
    """Compare final images. Optionally revisit proposals pruned at 128px."""
    small = list(candidates(raw, predict))
    camera = BlockMeanCamera(512//_side(raw))

    def generate(i):
        request = cv2.resize(small[i], (512, 512), interpolation=cv2.INTER_CUBIC)
        result = restore(request)
        pic = camera.project_smooth(raw, result)
        if not np.array_equal(camera.forward(pic), raw):
            raise ArithmeticError("Output failed independent replay")
        return i, pic

    # The contour path needs just one full render unless extra views are requested.
    preview = (0,) if edges is not None and not (all_heads or reflected) else select(small)
    full = [generate(i) for i in preview]
    scaled = [cv2.resize(pic, (128, 128), interpolation=cv2.INTER_AREA) for _, pic in full]
    rows = [full[j] for j in select(scaled)]
    if reflected:
        rows = independent_views(raw, rows, peer_view(raw, predict, restore))
    if all_heads:
        # The restoration network can reveal or suppress differences. Do not
        # discard a new full-resolution hypothesis using its preview score.
        full.extend(generate(i) for i in range(len(small)) if i not in preview)
        locked = {k for k, _ in rows}
        rows = extend_selection(rows, sorted((i, p) for i, p in full if i not in locked))
    return guided_selection(raw, rows, edges) if edges is not None else rows


def runner(path):
    """Small residual CNN. Single-thread CPU is faster than the tested iGPU."""
    import onnxruntime as ort
    options = ort.SessionOptions()
    options.intra_op_num_threads = 1
    net = ort.InferenceSession(str(path), options, providers=['CPUExecutionProvider'])
    name = net.get_inputs()[0].name
    return lambda x: net.run(None, {name: x})[0]


def main():
    import argparse
    from pathlib import Path
    from restore_portrait_set import restoration_runner

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('input', type=Path)
    parser.add_argument('--model', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--gfpgan', type=Path, help="Optional local GFPGAN 1.4, output 512px")
    parser.add_argument('--cpu', action='store_true', help="Force CPU for GFPGAN")
    parser.add_argument('--reflected', action='store_true',
                        help="Compare two views of a single observation, requires --gfpgan")
    parser.add_argument('--all-heads', action='store_true',
                        help="Restore all five previews before final comparison")
    parser.add_argument('--edge-model', type=Path,
                        help="Propose extra shapes using a local contour ensemble")
    args = parser.parse_args()
    if args.edge_model and not args.gfpgan:
        parser.error('--edge-model requires --gfpgan')
    if args.all_heads and not args.gfpgan:
        parser.error('--all-heads requires --gfpgan')
    if args.reflected and not args.gfpgan:
        parser.error('--reflected requires --gfpgan')
    raw = cv2.imdecode(np.frombuffer(args.input.read_bytes(), dtype=np.uint8), 1)
    _side(raw)
    predict = runner(args.model)
    if args.gfpgan:
        rows = high_resolution(raw, predict, restoration_runner(args.gfpgan, not args.cpu),
                               reflected=args.reflected, all_heads=args.all_heads,
                               edges=runner(args.edge_model) if args.edge_model else None)
    else:
        pics = list(candidates(raw, predict))
        rows = [(i, pics[i]) for i in select(pics)]
    args.output.mkdir(parents=True, exist_ok=False)
    for index, image in rows:
        ok, data = cv2.imencode('.png', image)
        if not ok:
            raise OSError("PNG encoding failed")
        (args.output/f'candidate-{index}.png').write_bytes(data.tobytes())


if __name__ == '__main__':
    main()