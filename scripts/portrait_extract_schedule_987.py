"""Extract single-image features without loading any ground truth or candidate."""
import hashlib
import json
from pathlib import Path
import sys

import cv2
import numpy as np

from portrait_schedule_987 import signature
from portrait_supported_crop import supported_crop


def extract(folder, raw):
    cv2.setNumThreads(1)
    cv2.ipp.setUseIPP(False)
    keys = json.loads((folder/'allkeys.json').read_text())
    output = []
    for i, key in enumerate(keys, 1):
        row = json.loads((folder/f'in{i}.json').read_text())
        name = row['raw']
        if row['key'] != key or name != key[3:8]+'/blur/'+key[9:]+'.png':
            raise ValueError("Unexpected input path")
        source = cv2.imdecode(np.frombuffer((raw/name).read_bytes(), np.uint8), 1)
        geo = row['geo']
        m = np.asarray(geo['source_to_face'])
        if geo['score']:
            crop = supported_crop(source, m)[0]
        else:
            crop = cv2.warpAffine(source, m, (512, 512), borderMode=cv2.BORDER_REFLECT_101)
        ok, buf = cv2.imencode('.png', crop)
        if not ok or hashlib.sha256(buf).hexdigest() != row['sha']:
            raise ValueError(f"Changed crop {key}")
        output.append(dict(key=key, sha=row['sha'], signature=signature(crop).tolist()))
    return output


if __name__ == "__main__":
    rows = extract(Path(sys.argv[1]), Path(sys.argv[2]))
    Path("signals.json").write_text(json.dumps(rows, allow_nan=False))
    print(len(rows), "verified crops")