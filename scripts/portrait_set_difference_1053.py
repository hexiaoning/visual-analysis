"""Reference-side comparison of pair differences. Never used for generation."""
from itertools import combinations
import numpy as np
import cv2


def descriptor(pic):
    if pic.shape!=(512,512,3) or pic.dtype!=np.uint8:
        raise ValueError('expected an aligned 512px BGR image')
    y=cv2.cvtColor(pic,cv2.COLOR_BGR2GRAY).astype('f')
    z=cv2.GaussianBlur(y,(0,0),2.)-cv2.GaussianBlur(y,(0,0),9.)
    return np.stack([z[v-30:v+30,u-50:u+50] for u,v in
                     ((193,240),(319,240),(256,315),(256,371))])


def differences(refs, bank, pairs):
    """Concordance between difference images. Absolute value permits either order."""
    a = [descriptor(x)for x in refs]
    b = [descriptor(x)for x in bank]
    out = []
    for i,j in pairs:
        x=a[i]-a[j]
        energy=float(np.sum(x*x))
        if energy<=1.e-6:
            raise ValueError('target pair has no measurable difference')
        group=[]
        for u,v in combinations(range(len(b)),2):
            y=b[u]-b[v]
            score=2.*abs(float(np.sum(x*y)))/(energy+float(np.sum(y*y)))
            group.append(dict(pair=[u,v],score=score,ratio=float(np.sqrt(np.sum(y*y)/energy))))
        out.append(dict(ref=[i,j],rows=group))
    return out