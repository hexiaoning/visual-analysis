"""Reference-free pair coverage for three independently decodable portrait regions."""
import numpy as np
from portrait_contour_library_1159 import compose
from portrait_patch_posterior_1142 import patches, disagreement


def cover(n):
    """A Latin square with the original diagonal for n != 2.

    Pair coverage suffices for a median of three independent regional losses:
    any two best regions occur together somewhere. It does not preserve a
    maximum loss, a whole-face metric or validity after arbitrary filtering.
    """
    if type(n) is not int or n < 1:
        raise ValueError("positive integer required")
    if n == 2:
        return [(0,0,0), (1,1,0), (1,0,1), (0,1,1)]
    m = n if n % 2 else n-1
    rows = [(j,j,j) for j in range(n)]
    for offset in range(1,m):
        for a in range(m):
            b = (a+offset)%m
            c = (a-offset)%m
            if n != m and offset == 1:
                # Extend the odd square along one off-diagonal transversal.
                rows.extend([(a,b,m), (a,m,c), (m,b,c)])
            else:
                rows.append((a,b,c))
    return rows


def regional_losses(codes, reference):
    """Evaluation only. Keep the same bidirectional translation search as patches."""
    def repeat(x):
        return np.stack([x]*3)
    target = [repeat(x) for x in patches(reference)]
    return np.array([[disagreement(repeat(x), y) for x,y in zip(code,target)]
                     for code in codes])


def decode(obs, pool, address):
    if len(address) != 3 or any(not isinstance(j,(int,np.integer)) or
                                not 0 <= j < len(pool) for j in address):
        raise ValueError("invalid regional indices")
    return compose(obs,pool[0],[pool[j] for j in address])