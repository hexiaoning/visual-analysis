"""Use stochastic details as additional proposals for a real screen photograph."""
import cv2
import numpy as np

import portrait_joint_heads as joint
import portrait_regional_light as light
import portrait_screen_atlas as atlas
import portrait_shared_appearance as shared
import portrait_subpixel as model


class Predictor:
    def __init__(self, path, *, cpu=False):
        self.cpu = joint.runner(path)
        self.gpu = None
        self.devices = set()
        if not cpu:
            try:
                import openvino as ov
                core = ov.Core()
                net = core.read_model(str(path))
                net.reshape({0: [16, 8, 32, 32]})
                self.gpu = core.compile_model(net, 'GPU', {'INFERENCE_PRECISION_HINT': 'f32'})
            except (RuntimeError, ImportError):
                pass

    def __call__(self, fields):
        if self.gpu is not None and fields.shape == (16, 8, 32, 32):
            try:
                output = self.gpu(fields)[0]
                if np.isfinite(output).all():
                    self.devices.update(self.gpu.get_property('EXECUTION_DEVICES'))
                    return output
            except RuntimeError:
                pass
            self.gpu = None
        self.devices.add('CPU')
        return self.cpu(fields)


def guard(candidate, anchor, *, keep_contours=False):
    """Replace bursts of unsupported fine texture with a registered prior view."""
    a = cv2.cvtColor(candidate, cv2.COLOR_BGR2GRAY)
    b = cv2.cvtColor(anchor, cv2.COLOR_BGR2GRAY)
    if np.array_equal(a, b):
        return candidate
    # Estimate movement without the fine texture being checked.
    def coarse(gray):
        return cv2.resize(cv2.GaussianBlur(gray, (0, 0), 2.5), (256, 256), interpolation=cv2.INTER_AREA)

    flow = cv2.calcOpticalFlowFarneback(coarse(a), coarse(b), None, .5, 3, 23, 4, 7, 1.5, 0)
    delta = np.clip(cv2.resize(flow, (512, 512))*2., -12., 12.)
    y, x = np.indices(a.shape, dtype=np.float32)
    registered = cv2.remap(anchor, x+delta[..., 0], y+delta[..., 1], cv2.INTER_CUBIC,
                           borderMode=cv2.BORDER_REFLECT_101)

    def energy(gray):
        v = gray.astype(np.float32)
        fine = v-cv2.GaussianBlur(v, (0, 0), 2.)
        return np.sqrt(cv2.GaussianBlur(fine*fine, (0, 0), 5.))

    actual = energy(a)
    limit = 1.55*energy(cv2.cvtColor(registered, cv2.COLOR_BGR2GRAY))
    if keep_contours:
        # The anchor may have closed eyes. Use its energy, never its eyelid pixels.
        gain = np.minimum(1., (limit+1.5)/np.maximum(actual, .01))
        own = candidate.astype(np.float32)
        soft = cv2.GaussianBlur(own, (0, 0), 2.)
        return np.uint8(np.rint(np.clip(soft+gain[..., None]*(own-soft), 0., 255.)))
    excess = actual-limit
    mask = np.clip((excess-1.5)/3., 0., 1.)
    mask = cv2.GaussianBlur(cv2.dilate(mask, np.ones((11, 11), np.uint8)), (0, 0), 4.)
    # Keep the hypothesis's low-frequency structure and color.
    diff = registered.astype(np.float32)-candidate
    out = candidate + mask[..., None]*(diff-cv2.GaussianBlur(diff, (0, 0), 10.))
    return np.uint8(np.rint(np.clip(out, 0., 255.)))


def expand(raw, proxy, existing, infer, predict, restore):
    faces = (pic for _, _, pic, _ in model.render(proxy, predict, restore))
    return screen_candidates(raw, existing, infer, faces, 600)


def screen_candidates(raw, existing, infer, faces, start):
    """Validate against the actual screen crop, not just its coarse proxy."""
    pictures = {key: pic for key, pic, _ in existing}
    fixed = tuple(pictures)
    if len(fixed) != len(existing) or infer is None:
        raise ValueError("Expected unique anchors and a landmark model")
    if not fixed:
        return []
    baseline = shared.measure(raw, pictures[fixed[0]])
    base, _ = shared._guidance(raw)

    def supported(record):
        return (shared.supported(record) and record['mean'] >= baseline['mean']-.06
                and record['correlation'] >= baseline['correlation']-.08)

    options = {}
    for key, face in enumerate(faces, start):
        if key in pictures:
            raise ValueError("Overlapping subpixel key")
        aligned = light.present(base, light.register(raw, face))
        for candidate in (aligned, face):
            candidate = guard(candidate, pictures[fixed[0]])
            score = shared.measure(raw, candidate)
            if supported(score):
                pictures[key] = candidate
                options[key] = (key, candidate, dict(score, joint=True))
                break
    return atlas.select(pictures, fixed, options, infer, 3, {})
