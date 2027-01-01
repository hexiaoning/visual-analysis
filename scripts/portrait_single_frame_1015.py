"""Single-frame research inference. All learned dependencies are supplied locally."""
import cv2
import numpy as np

from portrait_boundary_988 import generate as boundary
from portrait_camera_979 import condition, screen_route
from portrait_echo_1008 import candidates
from portrait_paired_ridge_1014 import generate as refine, with_padding
from restore_portrait_set import restored_pixels


def wflw(image, infer):
    scale = .8
    m = np.float32([[scale, 0, 127.5-256*scale], [0, scale, 127.5-306*scale]])
    tile = cv2.warpAffine(image, m, (256, 256), borderMode=cv2.BORDER_REPLICATE)
    output = infer(cv2.dnn.blobFromImage(tile, 1/127.5, (256, 256), (127.5,)*3))
    pts = cv2.transform((output+1)*127.5, cv2.invertAffineTransform(m))[0]
    if pts.shape != (98, 2) or not np.isfinite(pts).all():
        raise ValueError("Invalid estimated landmarks")
    return pts


def decode(image, predict):
    x = cv2.dnn.blobFromImage(condition(image, False), 1/127.5, mean=(127.5,)*3, swapRB=True)
    return restored_pixels(predict(x))


def jpeg96(image):
    # Only for parity with the earlier intermediate images inside review reports.
    ok, data = cv2.imencode('.jpg', image, [cv2.IMWRITE_JPEG_QUALITY, 96])
    if not ok:
        raise RuntimeError("Intermediate encoding failed")
    return cv2.imdecode(data, cv2.IMREAD_COLOR)


def finish(raw, bank, landmark_net, detect, detector_net):
    clean = screen_route(raw)[0]
    points = np.stack([wflw(image, landmark_net) for image in bank])
    target = .5*(points[0]+points[1])
    previous, _ = candidates(clean, bank[1], bank, points, target, detect)
    pics, record = refine(raw, bank, points, previous['ids'], with_padding(detect, detector_net))
    selected = record['groups'][0]
    return pics[:2], dict(ids=selected['ids'], slots=record['slots'], screen=record['screen'],
                          selection=selected, original=previous['ids'])


def infer_crop(raw, models, predict, landmark_net, detect, detector_net, *, parity=False):
    """Produce the bank and explicit selection. Empty selection is an abstention."""
    if raw.shape != (512, 512, 3) or raw.dtype != np.uint8:
        raise ValueError("Expected a single aligned BGR8 crop")
    clean = screen_route(raw)[0]
    anchor = boundary(clean, models)[0][0]
    direct = decode(clean, predict)
    x = cv2.dnn.blobFromImage(cv2.flip(condition(anchor, False), 1), 1/127.5,
                             mean=(127.5,)*3, swapRB=True)
    mirror = cv2.flip(restored_pixels(predict(x)), 1)
    bank = [raw, anchor, direct, mirror]
    if parity:
        bank = [jpeg96(im) for im in bank]
    return finish(raw, bank, landmark_net, detect, detector_net)