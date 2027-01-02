"""Single-frame inversion with an explicit sparse seven-sample camera."""
import cv2
import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.linalg import cg, LinearOperator

from portrait_relative_motion_1069 import field
from portrait_edge_spread_1072 import lengths, depth


def camera(offsets):
    """Each vector maps an output exposure pixel to a latent image sample."""
    if (offsets.ndim != 4 or offsets.shape[0] != 7 or offsets.shape[-1] != 2
            or not np.isfinite(offsets).all()):
        raise ValueError("expected seven finite H x W x 2 offsets")
    h, w = offsets.shape[1:3]
    v, u = np.indices((h, w), dtype='f')
    x = np.clip(u+offsets[..., 0], 0, w-1)
    y = np.clip(v+offsets[..., 1], 0, h-1)
    a, b = x.astype('i'), y.astype('i')
    dx, dy = x-a, y-b
    indices, weights = [], []
    for j, wy in enumerate((1-dy, dy)):
        for i, wx in enumerate((1-dx, dx)):
            indices.append(np.minimum(b+j, h-1)*w+np.minimum(a+i, w-1))
            weights.append(wx*wy/7)

    def pack(arr):
        return np.concatenate(arr).reshape(28, -1).T.copy().ravel()

    op = csr_matrix((pack(weights).astype('f'), pack(indices),
                     np.arange(h*w+1, dtype='i')*28), shape=(h*w, h*w))
    op.sum_duplicates()
    op.eliminate_zeros()
    return op


def solve(y, op, penalty):
    """Regularize the latent gradient with a symmetric finite difference."""
    if not np.isfinite(penalty) or penalty <= 0:
        raise ValueError("positive penalty required")
    def normal(z):
        roughness = -cv2.Laplacian(z.reshape(y.shape), -1, borderType=cv2.BORDER_REPLICATE)
        return op.T@(op@z)+penalty*roughness.ravel()+.001*z
    a = LinearOperator(op.shape, matvec=normal, dtype='f')
    b = y.astype('f').ravel()
    x, status = cg(a, op.T@b+.001*b, x0=b, maxiter=14, rtol=1.e-6)
    if status < 0 or not np.isfinite(x).all():
        raise ValueError("inversion failed")
    return x.reshape(y.shape)


def estimate(raw, valid):
    motion = field(raw)
    vector = np.median(motion[205:389, 155:357], axis=(0, 1))
    size = np.linalg.norm(vector)
    if size < .1:
        return np.zeros((7, 512, 512, 2), 'f')
    _, inner = lengths(raw, valid, vector)
    core = np.clip(inner if inner is not None else size, 5., 40.)
    # Keep local orientation while rescaling to interior edge spread.
    local = .6*motion+.4*vector
    unit = local/np.maximum(.1, np.linalg.norm(local, axis=-1, keepdims=True))
    span = core*(.25+.75*depth())
    times = np.linspace(-.5, .5, 7, dtype='f')
    return times[:, None, None, None]*unit*span[None, :, :, None]


def reconstruct(raw, valid, offsets):
    op = camera(offsets)
    y = cv2.cvtColor(raw, cv2.COLOR_BGR2GRAY).astype('f')
    out = []
    errors = []
    for penalty in (.05, .012):
        x = solve(y, op, penalty)
        delta = np.clip(x-y, -48., 48.)
        delta[valid < 1] = 0
        pic = np.rint(raw+delta[..., None]).clip(0, 255).astype('uint8')
        out.append(pic)
        replay = (op@cv2.cvtColor(pic, cv2.COLOR_BGR2GRAY).astype('f').ravel()).reshape(y.shape)
        errors.append(float(np.mean(abs(replay-y)[180:400, 128:384])))
    return np.stack(out), errors