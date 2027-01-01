"""Export subpixel inference graphs for offline OpenVINO use."""
import argparse
import hashlib
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from portrait_subpixel_943 import Subpixel


class CameraModel(nn.Module):
    def __init__(self, model, side):
        super().__init__()
        if side not in (16, 32):
            raise ValueError("Only 16 and 32 camera codes are supported")
        self.coarse = side == 16
        self.model = model

    def forward(self, codes):
        x = codes.float()
        if self.coarse:
            x = F.interpolate(x*8.+3.5, scale_factor=2)
        x = (x-127.5)/64.
        p = self.model(torch.cat((x, x.flip(3))), self.coarse)
        alt = p[1].flip(2)
        return torch.cat([.5*(p[0, :1]+alt[:1]), p[0, 1:], alt[1:]])*64.+127.5


def export(weights, directory):
    model = Subpixel()
    with np.load(weights, allow_pickle=False) as data:
        model.load_state_dict({k: torch.from_numpy(v) for k, v in data.items()})
    directory.mkdir(parents=True, exist_ok=True)
    for side in (16, 32):
        target = directory/f'subpixel{side}.onnx'
        with torch.inference_mode():
            torch.onnx.export(CameraModel(model, side).eval(),
                              torch.zeros((1, 1, side, side), dtype=torch.uint8),
                              str(target), input_names=['codes'], output_names=['guides'],
                              opset_version=17, dynamo=False)
        print(target.name, hashlib.sha256(target.read_bytes()).hexdigest())


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('weights', type=Path)
    parser.add_argument('directory', type=Path)
    args = parser.parse_args()
    export(args.weights, args.directory)
