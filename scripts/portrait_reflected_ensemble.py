"""Independent original and reflected interpretations of one 16/32px observation."""
import cv2
import numpy as np

import portrait_generator_shapes as shapes
import portrait_joint_heads as joint


def render(raw, predict, encode, decode):
    """Generate the center, its four shape variants, and one independent peer."""
    camera = joint.BlockMeanCamera(512//joint._side(raw))
    features, center = shapes._prepare(raw, predict, encode, decode)
    centers = tuple(shapes._centers(center))
    images, errors = [], []

    def append(pic):
        errors.append(float(np.sqrt(np.mean((np.float32(camera.forward(pic))-raw)**2))))
        projected = camera.project_smooth(raw, pic)
        if not camera.contains(raw, projected):
            raise ArithmeticError("Failed to reproduce the observation")
        images.append(projected)

    append(center)
    for pattern in shapes.SHAPES:
        append(decode((*features, shapes.grid(centers, pattern))))
    del features
    # Recompute the preview and the feedback in the other orientation. Flipping
    # the original output alone cannot introduce a new interpretation.
    _, peer = shapes._prepare(cv2.flip(raw, 1), predict, encode, decode)
    append(cv2.flip(peer, 1))
    return images, errors
