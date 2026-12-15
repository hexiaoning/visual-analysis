"""Move contours only as far as the screen observation still supports them."""
import portrait_contour_feedback as feedback
import portrait_screen_atlas as atlas
import portrait_shape_statistics as stats
import portrait_shared_appearance as shared


def _acceptable(score, baseline):
    return (shared.supported(score) and score['mean'] >= baseline['mean']-.06
            and score['correlation'] >= baseline['correlation']-.08)


def bounded(raw, proxy, center, pts, model, baseline):
    """Try each target at decreasing velocity, always starting from the same pixels."""
    basis = feedback._basis(pts)
    for j, goal in enumerate(feedback.targets(proxy, pts, model, 10)):
        direction = (goal-pts)[33:96]
        for gain in (1., .7, .48, .33, .23):
            image = feedback._warp(center, basis, gain*direction)
            if image is None:
                continue
            score = shared.measure(raw, image)
            if _acceptable(score, baseline):
                yield 410+j, image, dict(score, joint=True)
                break


def expand(raw, proxy, existing, infer, model):
    pictures = {k: image for k, image, _ in existing}
    if infer is None or len(pictures) != len(existing):
        raise ValueError("Expected distinct keys and a landmark model")
    if not pictures:
        return []
    fixed = tuple(pictures)
    center = pictures[fixed[0]]
    pts = stats.locate(center, infer)
    try:
        stats.frame(pts)
    except ValueError:
        return []
    landmarks = {fixed[0]: pts}
    baseline = shared.measure(raw, center)
    options = {}
    candidates = feedback.render(proxy, center, pts, model, infer, exact=False, count=10)
    for image, points, _, info in candidates:
        score = shared.measure(raw, image)
        if not _acceptable(score, baseline):
            continue
        key = 400+info['target']
        if key in pictures:
            raise ValueError("Overlapping contour key")
        pictures[key] = image
        landmarks[key] = points
        options[key] = (key, image, dict(score, joint=True))
    selected = atlas.select(pictures, fixed, options, infer, 4, landmarks)
    if selected:
        return selected
    # Coarse shape estimates can move fine details much too far. Keep the
    # same source agreement, pairwise appearance and two-scale shape gates.
    options = {}
    for k, image, score in bounded(raw, proxy, center, pts, model, baseline):
        if k in pictures:
            raise ValueError("Overlapping contour key")
        pictures[k] = image
        options[k] = (k, image, score)
    return atlas.select(pictures, fixed, options, infer, 4, landmarks)
