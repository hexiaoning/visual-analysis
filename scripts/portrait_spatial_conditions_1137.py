"""Offline GFPGAN spatial condition experiments. No reference at inference."""
import cv2
import numpy as np


class SpatialDecoder:
    """Cache the encoder once. Preserve global styles for every local hypothesis."""
    def __init__(self, path, device='CPU'):
        import openvino as ov
        core = ov.Core()
        graph = core.read_model(str(path))
        styles = []
        conditions = {}
        for op in graph.get_ordered_ops():
            if op.get_type_name() == 'MatMul' and list(op.output(0).shape) == [1, 8192]:
                styles.append(op.output(0))
            if not op.friendly_name.startswith('/network/stylegan_decoder/'):
                continue
            for edge in op.inputs():
                source = edge.get_source_output()
                name = source.get_node().friendly_name
                for kind in ('scale', 'shift'):
                    if name.startswith('/network/condition_'+kind+'.'):
                        conditions[(int(source.shape[2]), kind)] = source
        sizes = (8, 16, 32, 64, 128, 256, 512)
        if len(styles) != 1 or sorted(conditions) != [(s, k) for s in sizes for k in ('scale', 'shift')]:
            raise ValueError('unsupported generator graph')
        outputs = styles + [conditions[k] for k in sorted(conditions)]
        consumers = [list(x.get_target_inputs()) for x in outputs]
        encoder = ov.Model(outputs, graph.get_parameters())
        params = []
        for x, ports in zip(outputs, consumers):
            p = ov.opset13.parameter(list(x.shape), np.float32)
            for port in ports:
                port.replace_source_output(p.output(0))
            params.append(p)
        decoder = ov.Model(graph.get_results(), params)
        cfg = {'INFERENCE_PRECISION_HINT': 'f32', 'PERFORMANCE_HINT': 'LATENCY'}
        if device == 'CPU':
            cfg['INFERENCE_NUM_THREADS'] = 4
        self.encoder = core.compile_model(encoder, device, cfg)
        self.decoder = core.compile_model(decoder, device, cfg)

    def encode(self, image):
        if image.dtype != np.uint8 or image.shape != (512, 512, 3):
            raise ValueError('expected a 512px BGR image')
        blob = cv2.dnn.blobFromImage(image, 1/127.5, mean=(127.5,)*3, swapRB=True)
        result = self.encoder([blob])
        return [result[i].copy() for i in range(15)]

    def decode(self, codes):
        from restore_portrait_set import restored_pixels
        return restored_pixels(self.decoder(codes)[0])


def field(n, amount, eyes, mouth):
    """Displace eyelid and lip boundaries with separate smooth envelopes."""
    if n not in (16, 32, 64, 128, 256) or not -16 <= amount <= 16:
        raise ValueError('invalid spatial scale')
    if not (190 <= eyes <= 265 and 325 <= mouth <= 405):
        raise ValueError('invalid center')
    v, u = np.indices((n, n), dtype='f')
    x, y = (u+.5)*512/n, (v+.5)*512/n
    eye = np.exp(-.5*((np.abs(x-256)-63)/42.)**4)
    lip = np.exp(-.5*((x-256)/68.)**4)
    def ramp(center, radius):
        d = (y-center)/radius
        return np.tanh(d*2.)*np.exp(-.5*d*d)
    dy = amount*(eye*ramp(eyes, 23.)-lip*ramp(mouth, 26.))
    return u, v+dy*(n/512.)


def vary(codes, image, amount):
    if len(codes) != 15 or image.shape != (512, 512, 3) or image.dtype != np.uint8:
        raise ValueError('invalid spatial inputs')
    y = cv2.GaussianBlur(cv2.cvtColor(image, cv2.COLOR_BGR2GRAY), (0, 0), 4.)
    band = np.minimum(y[:, 164:220].mean(1), y[:, 292:348].mean(1))
    eyes = 218+int(band[218:250].argmin())
    mouth = 352+int(y[352:385, 218:294].mean(1).argmin())
    out = list(codes)
    for i in range(3, 13):
        a = codes[i]
        n = a.shape[-1]
        u, v = field(n, amount, eyes, mouth)
        # Remap small channel groups because OpenCV interpolation limits channels.
        b = np.empty_like(a)
        for c in range(0, a.shape[1], 4):
            chunk = a[0, c:c+4].transpose(1, 2, 0)
            b[0, c:c+4] = cv2.remap(chunk, u, v, cv2.INTER_LINEAR,
                                     borderMode=cv2.BORDER_REFLECT_101).transpose(2, 0, 1)
        out[i] = b
    return out


def combinations_for(obs, bank):
    """Decouple eyelid and mouth controls, preserving the neutral nose region."""
    from portrait_feature_fidelity_1051 import camera_for
    cam = camera_for(obs)
    if (bank.shape != (3, 512, 512, 3) or bank.dtype != np.uint8
            or not all(cam.contains(obs, q) for q in bank)):
        raise ValueError('expected three consistent proposals')
    # Cut only on cell boundaries. At 32px and 64px the transition covers
    # the same 64px around the bridge of the nose.
    h = cam.scale
    t = np.clip(((np.arange(len(obs))+.5)*h-272.)/64., 0., 1.)
    w = np.broadcast_to(np.rint(255.*t*t*(3.-2.*t)).astype('uint8')[:, None],
                        obs.shape[:2]).copy()
    for a in range(3):
        for b in range(3):
            if a != b:
                yield (a, b), cam.mix_preimage_regions(obs, bank[a], [(bank[b], w)])