"""Vary lower-face geometry and details while keeping the measured eye region fixed."""

import cv2
import numpy as np

from portrait_cascade_guide import cascade_regions, mix_regional_replay
from portrait_mouth_hypotheses import mouth_expression
from portrait_part_composition import apply_layered_texture
from portrait_part_transplant import feathered_part_transfer, part_similarity
from portrait_shape_warp import warp_portrait_landmarks


LOWER_POINTS = np.r_[5:28, 55:60, 76:96]


def _eye_centers(marks):
    return np.stack((marks[..., 60:68, :].mean(axis=-2),
                     marks[..., 68:76, :].mean(axis=-2)), axis=-2)


def lower_face_profile(landmarks):
    """Describe lip opening and the mouth's height relative to the eye axis."""
    marks = np.asarray(landmarks, dtype=np.float64)
    opening = mouth_expression(marks)[..., 0]
    eyes = _eye_centers(marks)
    axis = eyes[..., 1, :] - eyes[..., 0, :]
    span = np.linalg.norm(axis, axis=-1)
    if np.any(span < 1.):
        raise ValueError("The two eyes must define a face axis")
    vertical = np.stack((-axis[..., 1], axis[..., 0]), axis=-1)
    mouth = marks[..., 76:88, :].mean(axis=-2)
    height = np.sum((mouth - eyes.mean(axis=-2)) * vertical, axis=-1) / span**2
    return np.stack((opening, height), axis=-1)


def lower_face_support(landmarks, shape):
    """Return an edit mask with a soft transition below the protected eye region."""
    regions = cascade_regions(landmarks, shape)
    eyes = _eye_centers(np.asarray(landmarks))
    span = np.linalg.norm(eyes[1] - eyes[0])
    outside = (regions["eyes"] == 0.).astype(np.uint8)
    distance = cv2.distanceTransform(outside, cv2.DIST_L2, cv2.DIST_MASK_PRECISE)
    ramp = np.minimum(1., distance / (.12 * span))
    return regions["lower"] * ramp**2 * (3. - 2. * ramp)


def lower_face_registration(source, target, strength=.72):
    """Align only the eyes, then interpolate the supported lower facial landmarks."""
    donor, anchor = np.asarray(source, dtype=np.float64), np.asarray(target, dtype=np.float64)
    if (donor.shape != (98, 2) or anchor.shape != donor.shape or not np.isfinite(donor).all()
            or not np.isfinite(anchor).all() or not 0. <= strength <= 1.):
        raise ValueError("Expected two finite 98-point shapes and a strength in [0, 1]")
    transform = part_similarity(_eye_centers(donor), _eye_centers(anchor))
    aligned = donor @ transform[:, :2].T + transform[:, 2]
    proposed = anchor.copy()
    proposed[LOWER_POINTS] += strength * (aligned[LOWER_POINTS] - anchor[LOWER_POINTS])
    return transform, aligned, proposed


def _retargeted_donor(donor, transform, aligned, target, shape):
    h, w = shape
    bounds = np.array([w - 1., h - 1.])
    aligned_donor = cv2.warpAffine(donor, transform, (w, h), flags=cv2.INTER_CUBIC,
                                  borderMode=cv2.BORDER_REPLICATE)
    visible = np.all((aligned >= 0.) & (aligned <= bounds), axis=1)
    destination = aligned.copy()
    destination[LOWER_POINTS] = target[LOWER_POINTS]
    retargeted, _ = warp_portrait_landmarks(aligned_donor, aligned[visible], destination[visible],
                                            max_motion=24.)
    return retargeted


def protected_lower_face(camera, observation, base, donor, base_points, donor_points, support):
    """Generate matched geometry, geometry and texture, and unwarped controls."""
    transform, aligned, proposed = lower_face_registration(donor_points, base_points)
    h, w = base.shape[:2]
    bounds = np.array([w - 1., h - 1.])
    base_points = np.clip(base_points, 0., bounds)
    proposed = np.clip(proposed, 0., bounds)
    shift = proposed - base_points
    magnitude = np.linalg.norm(shift, axis=1, keepdims=True)
    proposed = base_points + shift * np.minimum(1., 20. / np.maximum(magnitude, 1.e-9))
    drafted, fraction = warp_portrait_landmarks(base, base_points, proposed, max_motion=20.)
    geometry = mix_regional_replay(camera, observation, base, drafted, support)

    target = base_points + (proposed - base_points) * fraction
    retargeted = _retargeted_donor(donor, transform, aligned, target, (h, w))
    identity = np.eye(2, 3)
    joint = feathered_part_transfer(geometry, retargeted, .60 * support, identity, detail_only=True)
    control = feathered_part_transfer(base, donor, support, transform)
    fixed = support == 0.
    return {"geometry": geometry,
            "joint": camera.project_smooth(observation, joint, preserve=fixed),
            "unwarped": camera.project_smooth(observation, control, preserve=fixed)}


def limited_lower_face_detail(camera, geometry, donor, geometry_points, donor_points, support):
    """Carry fine aligned texture while protecting every block sum and limiting pixel changes."""
    transform, aligned, _ = lower_face_registration(donor_points, geometry_points, strength=0.)
    registered = _retargeted_donor(donor, transform, aligned, geometry_points, geometry.shape[:2])
    return apply_layered_texture(camera, geometry, ((registered, .60 * support),),
                                 sigma=2.4, maximum_change=16)
