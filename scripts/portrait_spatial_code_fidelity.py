"""Sample coherent codebook changes in an offline CodeFormer decoder."""
import cv2
import numpy as np

from portrait_phase_correction import project_face
from portrait_preimage import BlockMeanCamera

LABELS = ('cf-center', 'cf-a+', 'cf-a-', 'cf-b+', 'cf-b-')
SCALES = (32, 64, 128, 256)


def _spatial():
    y, x = np.indices((16, 16), dtype='f')
    return np.clip((1.1-np.hypot((x-7.5)/4.25, (y-8.15)/4.65))/.42, 0., 1.)


def plans(probabilities, embeddings):
    """Compute modes from conditional covariance, ignoring between-patch variation."""
    p = np.asarray(probabilities, float)
    book = np.asarray(embeddings, float)
    if (p.shape != (1, 256, 1024) or not np.isfinite(p).all() or p.min() < 0
            or not np.allclose(p.sum(-1), 1., atol=1.e-4)
            or book.shape != (1024, 256) or not np.isfinite(book).all()):
        raise ValueError('Invalid CodeFormer probabilities or embeddings')
    p = p[0]
    center = p.argmax(1)
    yield center, np.zeros((16, 16), np.float32)
    spatial = _spatial().ravel()
    possible = p*12. >= p.max(1, keepdims=True)
    q = p*possible
    q /= q.sum(1, keepdims=True)
    # Remove per-site means, or PCA would just rediscover the difference
    # between a typical skin code and an eyebrow code.
    book = book-book.mean(0)
    mu = q@book
    cov = (book.T*(spatial@q))@book-(mu.T*spatial)@mu
    axes = np.linalg.eigh((cov+cov.T)*.5)[1][:, -2:][:, ::-1]
    projected = book@axes
    uncertain = np.minimum(1., (1.-q.max(1))*1.7)
    for column in projected.T:
        delta = column[None, :]-(q@column)[:, None]
        scale = np.sqrt((q*delta**2).sum(1))
        z = delta/np.maximum(scale[:, None], max(1.e-8, .25*column.std()))
        for sign in (1., -1.):
            shift = sign*1.55*np.clip(z, -2., 2.)*(spatial*uncertain)[:, None]
            codes = np.where(possible, np.log(p.clip(1.e-30))+shift, -np.inf).argmax(1)
            relax = spatial*uncertain*(.55+.45*(codes != center))
            yield codes, relax.reshape(16, 16).astype('f')


def coupling(relax):
    if (relax.shape != (16, 16) or not np.isfinite(relax).all()
            or relax.min() < 0 or relax.max() > 1):
        raise ValueError('Expected a bounded uncertainty map')
    return [(.85-weight*cv2.resize(relax, (side, side)))[None, None]
            for side, weight in zip(SCALES, (.77, .65, .44, .19))]


def graphs(model):
    import openvino as ov
    from portrait_token_contrast import _split
    enc, dec = _split(model)
    nodes = {n.friendly_name: n for n in dec.get_ordered_ops()}
    fields = []
    for side in SCALES:
        node = nodes.get(f'/fuse_convs_dict.{side}/Mul_1')
        if (node is None or node.get_type_name() != 'Multiply'
                or list(node.input_value(0).shape)[-2:] != [side, side]
                or node.input_value(1).get_node().get_type_name() != 'Constant'
                or not np.isclose(node.input_value(1).get_node().get_data(), .85)):
            raise ValueError('Incompatible CodeFormer fusion graph')
        param = ov.opset13.parameter([1, 1, side, side], np.float32, name=f'fidelity_{side}')
        node.input(1).replace_source_output(param.output(0))
        fields.append(param)
    return enc, ov.Model([dec.output(0)], dec.get_parameters()+fields, 'spatial_decoder')


def runner(path, device):
    import openvino as ov
    from restore_portrait_set import restored_pixels
    if device not in ('CPU', 'GPU'):
        raise ValueError('Unknown device')
    core = ov.Core()
    cfg = dict(PERFORMANCE_HINT='LATENCY', INFERENCE_PRECISION_HINT='f32', PERF_COUNT='YES')
    if device == 'CPU':
        cfg['INFERENCE_NUM_THREADS'] = 3
    enc, dec = [core.compile_model(m, device, cfg) for m in graphs(core.read_model(str(path)))]
    a, b = enc.create_infer_request(), dec.create_infer_request()
    dtype = dec.input(0).get_element_type().to_dtype()

    def encode(pic):
        if pic.shape != (512, 512, 3) or pic.dtype != np.uint8:
            raise ValueError('Expected an aligned BGR8 portrait')
        blob = cv2.dnn.blobFromImage(pic, 1/127.5, mean=(127.5,)*3, swapRB=True)
        out = a.infer([blob], share_inputs=True, share_outputs=False)
        return tuple(out[k] for k in enc.outputs)

    def decode(plan, features):
        indices, relax = plan
        codes = np.asarray(indices, dtype=dtype).reshape(1, 256, 1)
        out = b.infer([codes, *features, *coupling(relax)], share_inputs=True, share_outputs=True)
        return restored_pixels(out[dec.output(0)])

    def profile():
        return [dict(device=m.get_property('EXECUTION_DEVICES'),
                     conv=sum('conv' in p.node_type.lower() and str(p.status).endswith('EXECUTED')
                              for p in req.get_profiling_info()))
                for m, req in ((enc, a), (dec, b))]

    return encode, decode, profile


def variants(guide, book, encode, decode):
    probs, *features = encode(guide)
    for codes, relax in plans(probs, book):
        yield decode((codes, relax), features), codes


def predict(raw, anchor, upsample, book, encode, decode):
    from portrait_detail_branches import restore
    if not BlockMeanCamera(16).contains(raw, anchor):
        raise ValueError('Inconsistent anchor')
    guide = restore(raw, upsample)
    for pic, codes in variants(guide, book, encode, decode):
        yield project_face(raw, anchor, pic), codes
