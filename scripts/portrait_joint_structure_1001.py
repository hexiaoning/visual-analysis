"""Native-grid inference via OpenVINO, with no training runtime required."""
import cv2
import numpy as np


def compile_net(params, side, device='CPU'):
    import openvino as ov
    from openvino import opset13 as op
    p = op.parameter([1, 1, side, side], dtype=np.float32)
    y = p
    for i, d in enumerate((1, 2, 4, 2, 1)):
        w = op.constant(params[f'{2*i}.weight'])
        b = op.constant(params[f'{2*i}.bias'].reshape(1, -1, 1, 1))
        y = op.add(op.convolution(y, w, [1, 1], [d, d], [d, d], [d, d]), b)
        if i < 4:
            y = op.prelu(y, op.constant(np.float32(.1)))
    config = {'INFERENCE_PRECISION_HINT': 'f32'}
    if device == 'CPU':
        config['INFERENCE_NUM_THREADS'] = 2
    return ov.Core().compile_model(ov.Model([y], [p]), device, config)


def predict(gray, net):
    if gray.ndim != 2 or gray.dtype != np.uint8 or gray.shape[0] != gray.shape[1]:
        raise ValueError("Expected a square grayscale crop")
    f = gray.astype('f')
    x = (f-cv2.blur(f, (13, 13)))/16.
    pad = 12
    padded = cv2.copyMakeBorder(x, pad, pad, pad, pad, cv2.BORDER_REFLECT_101)
    y = net([padded[None, None]])[0][0, :, pad:-pad, pad:-pad]
    if y.shape != (4, *gray.shape) or not np.isfinite(y).all():
        raise ValueError("Invalid joint prediction")
    return 42.*np.tanh(y.transpose(1, 2, 0))