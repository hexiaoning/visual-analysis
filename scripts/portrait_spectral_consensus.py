"""Transport measured inverse detail through overlapping local frequency windows."""

import numpy as np


def _proposal(owned, consensus, mode):
    if mode == "complex":
        return consensus
    if mode.startswith("phase"):
        target, amplitude = consensus, np.abs(owned)
    else:
        target, amplitude = owned, np.abs(consensus)
    magnitude = np.abs(target)
    scale = np.divide(amplitude, magnitude, out=np.ones_like(magnitude), where=magnitude > 1e-12)
    return np.where(magnitude > 1e-12, scale*target, owned)


def _phase_direction(size):
    y, x = np.indices((size, size))
    conjugate = ((-y) % size)*size + (-x) % size
    return np.sign(conjugate - (y*size+x))


def spectral_consensus(anchors, owner, transfer, mode, size=32):
    """Combine local inverse spectra using camera responses to the same observation.

    Transfer receives a native window center and returns real, nonnegative local
    response magnitudes, one square array per inverse. Low frequencies stay with
    the owner. The returned floating-point image remains a proposal until its
    native sensor residual has been checked.
    """
    frames = np.asarray(anchors, dtype=np.float32)
    modes = ("complex", "phase", "amplitude", "phase-advanced", "phase-delayed")
    if (frames.ndim != 4 or frames.shape[-1] != 3 or min(frames.shape[1:3]) < 2
            or not 0 <= owner < len(frames) or mode not in modes
            or size < 4 or size % 2 or not np.isfinite(frames).all()):
        raise ValueError("Expected finite three-channel inverses, a valid owner, and an even window size")
    half = size//2
    padded = np.pad(frames, ((0, 0), (half, half), (half, half), (0, 0)), mode="reflect")
    h, w = frames.shape[1:3]
    positions = (list(range(0, h, half)) + [h-1], list(range(0, w, half)) + [w-1])
    taper = np.sqrt(np.hanning(size+2)[1:-1]).astype(np.float32)
    analysis = taper[:, None] * taper[None, :]
    frequency = np.fft.fftfreq(size)
    radius = np.hypot(frequency[:, None], frequency[None, :])
    high = np.clip((radius-0.035)/0.115, 0, 1)
    phase_tilt = {"phase-advanced": 2.5, "phase-delayed": -2.5}.get(mode, 0.)
    side = _phase_direction(size)
    correction = np.zeros_like(padded[owner])
    support = np.zeros(correction.shape[:2], dtype=np.float32)
    for y in dict.fromkeys(positions[0]):
        for x in dict.fromkeys(positions[1]):
            block = np.s_[y:y+size, x:x+size]
            response = np.asarray(transfer(y, x), dtype=np.float64)
            if response.shape != (len(frames), size, size) or not np.isfinite(response).all() or np.any(response < 0):
                raise ValueError("Camera transfer must provide a nonnegative local magnitude for each inverse")
            weights = 0.035 + response**2
            spectra = np.fft.fft2(padded[:, block[0], block[1]]*analysis[None, :, :, None], axes=(1, 2))
            chosen = spectra[owner]
            weights = weights[..., None]
            if phase_tilt:
                cross = spectra*np.conj(chosen)
                relative = np.divide(cross.imag, np.maximum(1e-12, np.abs(cross)))
                weights = weights*np.exp(phase_tilt*side[None, :, :, None]*relative)
            average = np.sum(spectra*weights, axis=0)/weights.sum(axis=0)
            target = _proposal(chosen, average, mode)
            influence = high*(0.30 + 0.70/(1+(response[owner]/0.28)**2))
            delta = np.fft.ifft2((target-chosen)*influence[..., None], axes=(0, 1)).real
            correction[block] += np.float32(delta)*analysis[..., None]
            support[block] += analysis**2
    base = np.s_[half:half+h, half:half+w]
    return frames[owner] + correction[base]/support[base][..., None]
