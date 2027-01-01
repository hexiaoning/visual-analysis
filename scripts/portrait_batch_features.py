"""Batched FP32 evaluation of aligned test faces with a supplied SFace model."""
import cv2
import numpy as np


class BatchFeatures:
    def __init__(self, core, path, device, batch=8):
        if not isinstance(batch, int) or batch < 1:
            raise ValueError("Expected a positive integer batch size")
        model = core.read_model(str(path))
        model.reshape([batch, 3, 112, 112])
        cfg = dict(PERFORMANCE_HINT='LATENCY', INFERENCE_PRECISION_HINT='f32')
        if device == 'CPU':
            cfg['INFERENCE_NUM_THREADS'] = 1
        self.network = core.compile_model(model, device, cfg)
        self.batch = batch

    def vectors(self, pics, affine):
        crops = [cv2.warpAffine(pic, affine, (112, 112), borderMode=cv2.BORDER_REPLICATE)
                 for pic in pics]
        if not crops:
            raise ValueError("No faces to score")
        raw = np.stack(crops)
        if raw.shape[1:] != (112, 112, 3) or raw.dtype != np.uint8:
            raise ValueError("Expected BGR byte images")
        inputs = np.ascontiguousarray(raw[..., ::-1].transpose(0, 3, 1, 2), dtype='f')
        results = []
        for i in range(0, len(inputs), self.batch):
            chunk = inputs[i:i+self.batch]
            size = len(chunk)
            if size < self.batch:
                chunk = np.pad(chunk, ((0, self.batch-size), (0, 0), (0, 0), (0, 0)),
                               mode="edge")
            y = self.network([chunk])[0].reshape(self.batch, -1)
            results.append(y[:size].copy())
        vectors = np.concatenate(results)
        lengths = np.linalg.norm(vectors, axis=1, keepdims=True)
        if not np.isfinite(lengths).all() or np.any(lengths == 0):
            raise ValueError("Invalid embedding")
        return vectors/lengths
