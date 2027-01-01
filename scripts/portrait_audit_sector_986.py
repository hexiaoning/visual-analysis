"""Measure directional specificity after freezing all single-image predictions."""
from pathlib import Path

import numpy as np

from portrait_audit_bottleneck_985 import read, audit


def contrast(paths, scores, minimum=2.):
    """Compare opposing directions on the same measured patch at the same time.

    Choose the dominant displacement axis from the reference metadata only for
    evaluation. A separate time-reversed assignment is an internal control.
    """
    paths, scores = np.asarray(paths, float), np.asarray(scores, float)
    if (paths.ndim != 3 or paths.shape[1:] != (4, 2)
            or scores.shape != (len(paths), 4, 4) or not np.isfinite(paths).all()
            or not np.isfinite(scores).all() or not np.isfinite(minimum) or minimum <= 0):
        raise ValueError("Expected paths and four sector scores for four frames")
    disp = paths-paths.mean(1, keepdims=True)
    idx = np.concatenate([disp, -disp], axis=2).argmax(2)
    row = np.arange(len(paths))[:, None]
    col = np.arange(4)
    delta = scores[row, idx, col]-scores[row, (idx+2) % 4, col]
    return delta, np.linalg.norm(disp, axis=-1) >= minimum


def report(folder):
    audit(folder)
    inputs = read(folder/"allkeys.json")
    rows = read(folder/"results.json")
    paths = [read(folder/f"truth{i}.json")["path"] for i in range(1, len(rows)+1)]
    scores = np.array([r["score"] for r in rows])[:, :2, 2:, :].mean(1)
    delta, valid = contrast(paths, scores)
    groups = np.array([k[:8] for k in inputs])
    for group in np.unique(groups):
        d = delta[(groups == group)[:, None] & valid]
        print(group, "wins eligible mean", int((d > 0).sum()), len(d),
              round(float(d.mean()), 5) if len(d) else None)
    old = read(folder.parent/"portrait-routing-984"/"route.json")
    recent = read(folder.parent/"portrait-bottleneck-985"/"results.json")
    for table in (rows, recent):
        if [r["i"] for r in table] != list(range(1, 123)):
            raise ValueError("Invalid input order")
    before = np.array([r["local"] for r in old]) | np.array(
        [r["hits"][1:] for r in recent]).any(1)
    new = np.array([r["hits"][1:] for r in rows]).any(1)
    print("additional over 985", (np.argwhere(new & ~before)+1).tolist())
    print("rescued over 985", (np.flatnonzero(new.any(1) & ~before.any(1))+1).tolist())


if __name__ == "__main__":
    report(Path.cwd())