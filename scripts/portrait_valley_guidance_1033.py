"""Single-image contrast guidance for narrow facial valleys before decoding."""
import cv2
import numpy as np


def luma(pic):
    if pic.shape != (512, 512, 3) or pic.dtype != np.uint8:
        raise ValueError('Expected 512px BGR8')
    return cv2.cvtColor(pic, cv2.COLOR_BGR2GRAY).astype('f')


def blur(x, sigma):
    return cv2.GaussianBlur(x, (0, 0), sigma)


def pixels(x):
    return np.clip(np.rint(x), 0, 255).astype('uint8')


def guide(raw):
    """Boost signed troughs visible on both sides at one of three widths."""
    y = luma(raw)
    v, u = np.indices(y.shape, dtype='f')
    mask = np.maximum.reduce([np.exp(-.5*(((u-x)/w)**2+((v-z)/h)**2))
                              for x, z, w, h in ((192, 236, 50, 29), (320, 236, 50, 29),
                                                  (256, 310, 43, 25), (256, 372, 58, 27))])
    signed = []
    for radius in (5, 10, 16):
        base = blur(y, radius*.29)
        pad = cv2.copyMakeBorder(base, radius, radius, radius, radius, cv2.BORDER_REFLECT_101)
        def sample(dx, dy):
            return pad[radius+dy:radius+dy+512, radius+dx:radius+dx+512]
        changes = []
        d = round(.707*radius)
        for dx, dy in ((0, radius), (d, d), (-d, d), (radius, 0)):
            a, b = base-sample(dx, dy), base-sample(-dx, -dy)
            changes.append(np.where(a*b > 0, np.sign(a)*np.minimum(abs(a), abs(b)), 0.))
        stack = np.stack(changes)
        signed.append(.5*(stack.max(0)+stack.min(0)))
    change = np.clip(sum(signed)*.7, -35., 35.)*mask
    return pixels(raw.astype('f')+change[..., None])


def tone(raw, prediction):
    luma(raw)
    luma(prediction)
    delta = raw.astype('f')-prediction
    return pixels(prediction.astype('f')+blur(delta, 13.))


def propose(raw, prior, decode):
    return [prior, tone(raw, prior), tone(raw, decode(guide(raw)))]

def bounded_tone(raw, prediction):
    """Limit shading transfer by available shadow and highlight headroom."""
    luma(raw)
    luma(prediction)
    x = prediction.astype('f')
    delta = blur(raw.astype('f')-x, 13.)
    room = np.where(delta < 0, x, 255.-x)
    limit = np.minimum(24., .3*room)
    return pixels(x+limit*np.tanh(delta/np.maximum(limit, 1.e-5)))

def prepare(raw):
    """Lift dark inputs before decoding, tapering contrast gain near black."""
    y = luma(raw)
    level = float(np.percentile(y[190:396, 144:368], 60))
    if level >= 100:
        return guide(raw)
    gamma = float(np.clip(np.log(100./255.)/np.log(max(1., level)/255.), .5, 1.))
    lifted = pixels(255.*(raw.astype('f')/255.)**gamma)
    contrast = guide(lifted).astype('f')-lifted
    return pixels(lifted.astype('f')+np.clip(contrast, -.15*lifted, 24.))