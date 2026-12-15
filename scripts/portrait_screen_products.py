"""Apply region products to full-resolution hypotheses of the same photograph."""
import portrait_region_products as products
import portrait_screen_atlas as atlas
import portrait_shape_statistics as stats
import portrait_shared_appearance as shared


def expand(raw, existing, infer):
    pictures = {k: image for k, image, _ in existing}
    if infer is None or len(pictures) != len(existing):
        raise ValueError("Expected distinct keys and an active landmark model")
    if not pictures:
        return []
    fixed = tuple(pictures)
    # Bound the product, but keep every previous output in the duplicate test.
    sources = fixed[:6]
    landmarks = {k: stats.locate(pictures[k], infer) for k in sources}
    photos = [pictures[k] for k in sources]
    metrics = shared.measure(raw, photos[0])
    options = {}
    for j, (_, image, _) in enumerate(products.render(photos, list(landmarks.values()))):
        score = shared.measure(raw, image)
        if (not shared.supported(score) or score['mean'] < metrics['mean']-.06
                or score['correlation'] < metrics['correlation']-.08):
            continue
        key = 300+j
        if key in pictures:
            raise ValueError("Overlapping product key")
        pictures[key] = image
        options[key] = (key, image, dict(score, joint=True))
    return atlas.select(pictures, fixed, options, infer, 4, landmarks)
