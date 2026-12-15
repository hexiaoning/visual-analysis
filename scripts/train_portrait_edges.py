"""Fine-tune the four subpixel predictions on signed facial edges, offline."""
import argparse
import json
from pathlib import Path
import zipfile

import cv2
import numpy as np
import onnx
import torch
from torch.nn import functional as F

from train_portrait_joint_heads import Net


def samples(archive, members):
    """Match the deployed camera, including positive half ties in BGR."""
    gray, low = [], []
    with zipfile.ZipFile(archive) as package:
        for name in members:
            image = cv2.imdecode(np.frombuffer(package.read(name), np.uint8), 1)
            if image is None or image.shape != (512, 512, 3):
                raise ValueError(f'Expected a 512px colour training photo: {name}')
            sums = image.reshape(32, 16, 32, 16, 3).sum((1, 3), dtype=np.int32)
            observation = ((sums+128)//256).astype(np.uint8)
            low.append(cv2.cvtColor(observation, cv2.COLOR_BGR2GRAY))
            high = cv2.resize(image, (128, 128), interpolation=cv2.INTER_AREA)
            gray.append(cv2.cvtColor(high, cv2.COLOR_BGR2GRAY))
    return tuple(torch.from_numpy(np.stack(a)).float()[:, None] for a in (low, gray))


def regional_loss(pixels, target):
    """Fit the locations, signs and local energy of two scales of edges."""
    # Pool gradients over each anatomical region, so a weak part has a vote.
    def features(y):
        crop = y[:, :, 36:112, 20:108]
        blur = F.avg_pool2d(crop, 5, 1, 2, count_include_pad=False)
        delta = crop-blur
        return torch.stack((delta[:, :, :-1, :-1], blur[:, :, 1:, :-1]-blur[:, :, :-1, :-1],
                            blur[:, :, :-1, 1:]-blur[:, :, :-1, :-1]), 2)

    pred = features(pixels)
    ref = features(target)
    parts = []
    # Coordinates are relative to the central crop above.
    for y, x in ((24, 28), (24, 60), (38, 44), (56, 44)):
        a = pred[..., y-10:y+10, x-14:x+14]
        b = ref[..., y-10:y+10, x-14:x+14]
        power = (a*a).mean((-1, -2, -3))+2.
        true_power = (b*b).mean((-1, -2, -3))+2.
        signed = (a*b).mean((-1, -2, -3))+2.
        correlation = signed/torch.sqrt(power*true_power)
        strength = torch.abs(torch.log(power/true_power))
        parts.append(1.-correlation+.23*strength)
    per_part = torch.stack(parts, dim=-1)
    return (.40*per_part.mean()+.40*per_part.min(1).values.mean()
            +.20*per_part.mean(-1).min(1).values.mean())


def train(archive, split, weights, output, steps=900):
    if steps < 10:
        raise ValueError("Expected at least ten updates")
    torch.manual_seed(628)
    torch.set_num_threads(2)
    cv2.setNumThreads(1)
    cv2.ipp.setUseIPP(False)
    model = Net().to(memory_format=torch.channels_last)
    state = {item.name: torch.from_numpy(onnx.numpy_helper.to_array(item).copy())
             for item in onnx.load(weights).graph.initializer}
    model.load_state_dict(state)
    members = json.loads(split.read_text(encoding='utf-8'))
    if not members['train'] or set(members['train']).intersection(members['test']):
        raise ValueError("Expected separate training and test files")
    output.mkdir(parents=True, exist_ok=False)
    low, truth = samples(archive, members['train'])
    base = F.interpolate(low, scale_factor=4, mode='bicubic', align_corners=False)
    optimizer = torch.optim.AdamW(model.parameters(), lr=.00024)
    schedule = torch.optim.lr_scheduler.OneCycleLR(optimizer, .00032, steps, pct_start=.10)
    print('loaded', len(low), flush=True)
    for step in range(steps):
        ids = torch.randint(len(low), (6,))
        x, guide, goal = low[ids], base[ids], truth[ids]
        if step % 2:
            x, guide, goal = [a.flip(-1) for a in (x, guide, goal)]
        features = model((x-127.)/56.)
        features = features-features.mean(2, keepdim=True)
        faces = guide+24.*F.pixel_shuffle(features.flatten(1, 2), 4)
        photometric = (faces-goal).abs().mean()/24.
        loss = regional_loss(faces, goal)+.24*photometric
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
        optimizer.step()
        schedule.step()
        if step % 100 == 0 or step == steps-1:
            print(step, float(loss.detach()), flush=True)
    torch.onnx.export(model.eval(), torch.zeros(1, 1, 32, 32),
                      str(output/'edges.onnx'), opset_version=17)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ('archive', 'split', 'weights', 'output'):
        parser.add_argument(field, type=Path)
    args = parser.parse_args()
    train(args.archive, args.split, args.weights, args.output)