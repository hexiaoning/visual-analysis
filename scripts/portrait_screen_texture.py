"""Re-evaluate each texture-guided face on the full input photograph."""
import numpy as np

import portrait_local_texture as texture
import portrait_regional_light as light
import portrait_screen_atlas as atlas
import portrait_shape_atlas as shapes
import portrait_shape_statistics as stats
import portrait_shared_appearance as shared


def expand(raw, proxy, existing, infer, bank, center, error, restore, *, shape_model=None):
    if not existing:
        return []
    pictures = {k: image for k, image, _ in existing}
    if len(pictures) != len(existing) or infer is None or not np.isfinite(error) or error < 0.:
        raise ValueError("Expected unique anchors, landmarks and a nonnegative replay error")
    fixed = tuple(pictures)
    base, _ = shared._guidance(raw)
    options = {}
    for i, (pic, mismatch) in enumerate(texture.generate(proxy, center, bank, restore)):
        if mismatch**2 > 2.*error**2:
            continue
        image = light.present(base, light.register(raw, pic))
        metrics = shared.measure(raw, image)
        if not shared.supported(metrics):
            continue
        key = 200+i
        if key in pictures:
            raise ValueError("Overlapping texture key")
        pictures[key] = image
        options[key] = (key, image, dict(metrics, joint=True))
    if shape_model is None or not options:
        return atlas.select(pictures, fixed, options, infer, 4, {})
    # Different textures can share very similar geometry. Explore the
    # learned variation around the most strongly supported new faces.
    def score(key):
        m = options[key][2]
        return m['min']+m['correlation']

    landmarks = {}
    for j, key in enumerate(sorted(options, key=score, reverse=True)[:2]):
        _, seed, quality = options[key]
        pts = stats.locate(seed, infer)
        try:
            stats.frame(pts)
        except ValueError:
            continue
        landmarks[key] = pts
        variants = shapes.variants(proxy, seed, pts, shape_model, count=4, exact=False)
        for i, (image, _, _) in enumerate(variants):
            metrics = shared.measure(raw, image)
            if (not shared.supported(metrics) or metrics['mean'] < quality['mean']-.06
                    or metrics['correlation'] < quality['correlation']-.08):
                continue
            k = 210+j*10+i
            if k in pictures:
                raise ValueError("Overlapping texture and shape key")
            pictures[k] = image
            options[k] = (k, image, dict(metrics, joint=True))
    return atlas.select(pictures, fixed, options, infer, 4, landmarks)
