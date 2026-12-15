"""Check that fine differences reflect a stable eye or mouth opening."""
import cv2
import numpy as np

from portrait_screen_alternatives import distance
from portrait_screen_hypotheses import _check


def measure(image, infer):
    """Return three opening heights in aligned pixels at two crop scales.

    The HR-noSA WFLW model returns 98 points on a normalized [-1, 1] grid.
    Divide contour area by corner distance, so a tilted eye is not wider.
    """
    _check(image)
    views = []
    for scale in (.80, .74):
        transform = np.float32([[scale, 0, 127.5-256*scale],
                                [0, scale, 127.5-306*scale]])
        frame = cv2.warpAffine(image, transform, (256, 256), borderMode=cv2.BORDER_REPLICATE)
        blob = cv2.dnn.blobFromImage(frame, 1/127.5, (256, 256), (127.5,)*3)
        output = np.asarray(infer(blob), dtype=np.float32)
        if output.shape != (1, 98, 2) or not np.isfinite(output).all():
            raise ValueError('Expected 98 finite WFLW landmarks')
        points = cv2.transform((output+1)*127.5, cv2.invertAffineTransform(transform))[0]
        values = []
        for start, x, y in ((60, 193, 240), (68, 319, 240), (88, 256, 373)):
            loop = points[start:start+8]
            width = float(np.linalg.norm(loop[0]-loop[4]))
            if not 20. <= width <= 152. or np.linalg.norm(loop.mean(0)-[x, y]) > 50.:
                return None
            values.append(cv2.contourArea(loop)/width)
        views.append(values)
    return np.array(views)


def change(first, second, fine):
    """Require a visible local change and the same direction at both scales."""
    if first is None or second is None:
        return None
    difference = first-second
    eyes = difference[:, :2]
    mouth = difference[:, 2]
    if (min(fine['left'], fine['right']) >= .15 and
            (eyes.min() >= 3.5 or eyes.max() <= -3.5)):
        return 'eyes'
    if fine['mouth'] >= .15 and (mouth.min() >= 6. or mouth.max() <= -6.):
        return 'mouth'
    return None


def extend(pictures, signatures, records, distinct, keep, infer):
    """Preserve every existing selection, and never add a duplicate for colour."""
    from portrait_shared_appearance import select

    cache = {}

    def heights(index):
        if index not in cache:
            cache[index] = measure(pictures[index], infer)
        return cache[index]

    extra = dict(distinct)
    evidence = {}
    for (i, j), already in distinct.items():
        if already:
            continue
        fine = distance(signatures[i][0], signatures[j][0])
        if max(min(fine['left'], fine['right']), fine['mouth']) < .15:
            continue
        region = change(heights(i), heights(j), fine)
        if region:
            extra[i, j] = True
            evidence[i, j] = region
    chosen = select(records, extra, required=keep)
    added = [i for i in chosen if i not in keep]
    for i in added:
        records[i] = dict(records[i], opening=[
            dict(other=int(a if b == i else b), region=region)
            for (a, b), region in evidence.items()
            if i in (a, b) and a in chosen and b in chosen])
    return (*keep, *added)


def runner(path, prefer_gpu=True):
    """Prefer OpenVINO GPU, falling back to local ONNX Runtime on CPU."""
    import onnxruntime as ort
    if not path.is_file():
        raise FileNotFoundError(path)
    request = None
    if prefer_gpu:
        try:
            import openvino as ov
            compiled = ov.Core().compile_model(str(path), 'GPU', {
                'PERFORMANCE_HINT': 'LATENCY', 'INFERENCE_PRECISION_HINT': 'f32'})
            request = compiled.create_infer_request()
        except (ImportError, RuntimeError):
            pass
    cpu = None

    def infer(blob):
        nonlocal request, cpu
        if request is not None:
            try:
                return request.infer([blob])[compiled.output(0)]
            except RuntimeError:
                request = None
        if cpu is None:
            options = ort.SessionOptions()
            options.intra_op_num_threads = 2
            options.inter_op_num_threads = 1
            cpu = ort.InferenceSession(str(path), sess_options=options,
                                       providers=['CPUExecutionProvider'])
        return cpu.run(['landmarks'], {'pixels': blob})[0]

    return infer
