"""Vary spatial conditions while holding the single observation's style fixed."""
import numpy as np

from portrait_style_rim import style


def spatial_decoder(model):
    """Replace all style reads by a supplied single-image code."""
    import openvino as ov
    from openvino import opset13 as op
    original = style(model)
    uses = list(original.get_target_inputs())
    if len(uses) != 16:
        raise ValueError("Expected sixteen style slots")
    fixed = op.parameter([1, 16, 512], np.float32, name='observed_style')
    for port in uses:
        port.replace_source_output(fixed.output(0))
    return ov.Model(model.outputs, [*model.get_parameters(), fixed])


def decode(raw, proposals, encode, generate):
    """The encoder sees only the original; all proposals share its code."""
    inputs = [raw, *proposals]
    if len(inputs) != 5 or any(p.shape != (512, 512, 3) or p.dtype != np.uint8 for p in inputs):
        raise ValueError("Expected the observation and four BGR8 conditions")
    code = encode(raw)
    if code.shape != (1, 16, 512) or not np.isfinite(code).all():
        raise ValueError("Invalid style")
    result = []
    for p in inputs:
        output = generate(p, code)
        if output.shape != (1, 3, 512, 512) or not np.isfinite(output).all():
            raise ValueError("Invalid decoder output")
        bgr = output[0].transpose(1, 2, 0)[:, :, ::-1]
        result.append(np.rint(np.clip((bgr+1.)*127.5, 0., 255.)).astype('uint8'))
    return result


def registered(raw, condition, sharp):
    """Undo the predicted pose change without estimating flow from generated detail."""
    import cv2
    if any(p.shape != (512, 512, 3) or p.dtype != np.uint8
           for p in (raw, condition, sharp)):
        raise ValueError("Expected three BGR8 crops")
    def plane(p):
        g = cv2.cvtColor(p, cv2.COLOR_BGR2GRAY)
        return cv2.GaussianBlur(g, (0, 0), 1.5)
    a, b = plane(raw), plane(condition)
    dis = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
    dis.setFinestScale(1)
    flow = dis.calc(a, b, None)
    flow = cv2.GaussianBlur(flow, (0, 0), 9.)
    y, x = np.indices(a.shape, dtype='f')
    return cv2.remap(sharp, x+flow[..., 0], y+flow[..., 1],
                     cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)


def average_exposure(frames):
    if len(frames) != 4 or any(p.shape != (512, 512, 3) or p.dtype != np.uint8
                               for p in frames):
        raise ValueError("Expected four exposure samples")
    a, b, c, d = (p.astype('i') for p in frames)
    return ((a+2*b+2*c+d+3)//6).astype('uint8')
