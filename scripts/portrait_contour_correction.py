"""Optional offline ONNX prediction for the 96x96 contour research solver."""
from hashlib import sha256
from pathlib import Path

import cv2
import numpy as np

if __package__:
    from .portrait_contour_inverse import convolve
else:
    from portrait_contour_inverse import convolve


MODEL_SHA256 = 'ae63b320312de830224e8dd070748eb1e8a273134ee72d6380e21b0cf57e02b0'


def features(raw, anchor, k):
    """Use the colour order and derivative scales of the paired-crop training run."""
    low = cv2.GaussianBlur(anchor, (7, 7), 1.35)
    high = anchor - cv2.GaussianBlur(anchor, (5, 5), .76)
    local = np.sqrt(cv2.GaussianBlur(np.mean(high**2, axis=2), (7, 7), 1.35)+9.)[..., None]
    slope = anchor - low
    detail = high - high.mean(axis=2, keepdims=True)
    residual = raw - convolve(anchor, k)
    row, col = np.indices(k.shape, dtype=np.float32) - len(k)//2
    context = np.zeros((*raw.shape[:2], 3), np.float32)
    context[:] = [np.sum(k*col*col)/7., np.sum(k*row*row)/7., np.sum(k*col*row)/5.]
    channels = [high/local, slope/15., detail/1.8, (anchor-raw)/20.,
                (low-128.)/128., residual*2.5, np.log(local/6.), context]
    return np.clip(np.concatenate(channels, axis=2), -5., 5.)


class Correction:
    """Reuse one compiled graph. Fall back only after initialization or inference failure."""

    def __init__(self, file, cpu=False):
        self.model = Path(file).read_bytes()
        if sha256(self.model).hexdigest() != MODEL_SHA256:
            raise ValueError("Unexpected contour model, check its SHA-256")
        self.devices = iter(('CPU', 'OpenCV') if cpu else ('GPU', 'CPU', 'OpenCV'))
        self.device = None
        self.run = None
        self.failures = []

    def _compile(self, device):
        if device == 'OpenCV':
            net = cv2.dnn.readNetFromONNX(np.frombuffer(self.model, dtype=np.uint8))
            net.setPreferableTarget(cv2.dnn.DNN_TARGET_CPU)

            def apply(data):
                net.setInput(data)
                return net.forward()

            return apply, 'OpenCV CPU'
        import openvino as ov
        core = ov.Core()
        model = core.read_model(self.model, b'')
        compiled = core.compile_model(model, device, {
            'INFERENCE_PRECISION_HINT': 'f32', 'PERFORMANCE_HINT': 'LATENCY'
        })
        request = compiled.create_infer_request()
        return lambda data: request.infer({0: data})[0], ','.join(
            compiled.get_property('EXECUTION_DEVICES'))

    def __call__(self, raw, anchor, k):
        data = np.ascontiguousarray(features(raw, anchor, k).transpose(2, 0, 1)[None])
        while True:
            device = self.device
            if self.run is None:
                device = next(self.devices, None)
                if device is None:
                    raise RuntimeError('All contour backends failed. ' + ' / '.join(self.failures))
            try:
                if self.run is None:
                    self.run, self.device = self._compile(device)
                prediction = self.run(data)
                if prediction.shape != (1, 6, 96, 96) or not np.isfinite(prediction).all():
                    raise ValueError("Invalid contour prediction")
                offsets = 5. * prediction[0].transpose(1, 2, 0)
                return offsets[:, :, :3], offsets[:, :, 3:]
            except (RuntimeError, ValueError, ImportError, OSError, cv2.error) as exc:
                self.failures.append(f'{device} {exc}')
                self.run = self.device = None


def consensus(anchor, first, second):
    """Clamp each channel's displacement to the signed evidence shared by both heads."""
    if (not all(x.shape == anchor.shape and np.isfinite(x).all()
                for x in (anchor, first, second)) or anchor.shape != (96, 96, 3)):
        raise ValueError("Expected three finite aligned 96x96 colour tensors")
    return np.median(np.stack([np.zeros_like(anchor), first, second]), axis=0)


def weak_component(delta, kernel, ridge=.002):
    """Attenuate correction modes resolved by the camera, accounting for image borders."""
    if __package__:
        from .portrait_contour_inverse import adjoint, pcg, preconditioner
    else:
        from portrait_contour_inverse import adjoint, pcg, preconditioner

    if not np.isfinite(ridge) or ridge <= 0:
        raise ValueError("Expected positive ridge")

    def normal(x):
        return adjoint(convolve(x, kernel), kernel) + ridge*x

    rhs = adjoint(convolve(delta, kernel), kernel)
    pre = preconditioner(delta.shape[:2], kernel, 0., ridge)
    return delta - pcg(np.zeros_like(delta), rhs, normal, pre, 30)
