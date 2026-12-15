"""Offline execution of the conditional flow for the 32px screen proxy."""
import numpy as np

import portrait_conditional_flow as flow


class Velocity:
    def __init__(self, cpu, gpu=None):
        self.cpu = cpu
        self.gpu = gpu
        self.devices = set()

    def __call__(self, x):
        if self.gpu is not None and x.shape == (16, 23, 32, 32):
            try:
                result = self.gpu(x)[0]
                if np.isfinite(result).all():
                    self.devices.update(self.gpu.get_property('EXECUTION_DEVICES'))
                    return result
            except RuntimeError:
                pass
            self.gpu = None
        self.devices.add('CPU')
        return self.cpu(x)


def load_screen(path, *, cpu=False):
    predict, scales = flow.load(path)
    compiled = None
    if not cpu:
        try:
            import openvino as ov
            core = ov.Core()
            net = core.read_model(path)
            net.reshape({0: [16, 23, 32, 32]})
            compiled = core.compile_model(net, 'GPU', {'INFERENCE_PRECISION_HINT': 'f32'})
        except (ImportError, RuntimeError):
            pass
    return Velocity(predict, compiled), scales
