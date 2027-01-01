"""Compare bottleneck predictions to the previous decoder pool on identical inputs."""
import json
from pathlib import Path

import numpy as np


def read(p):
    return json.loads(p.read_text(encoding="utf-8-sig"))


def audit(folder):
    previous = folder.parent/"portrait-polyphase-976"
    baseline = read(folder.parent/"portrait-routing-984"/"route.json")
    keys = read(folder/"allkeys.json")
    rows = read(folder/"results.json")
    bank = read(folder/"frozen.json")
    if not (len(keys) == len(set(keys)) == len(rows) == len(bank) == len(baseline) == 122):
        raise ValueError("Incomplete experiment")
    train = read(folder/"trainkeys.json")
    if len(set(train)) != 98 or {s[:8] for s in train} & {s[:8] for s in keys}:
        raise ValueError("Training overlap")
    for i, key in enumerate(keys, 1):
        for stem in ("in", "truth"):
            name = f"{stem}{i}.json"
            if read(folder/name)["sha"] != read(previous/name)["sha"]:
                raise ValueError(("Mismatched pixels", name))
        row, meta = rows[i-1], bank[i-1]
        if (row["i"] != i or meta["i"] != i or baseline[i-1]["key"] != key
                or read(folder/f"in{i}.json")["key"] != key):
            raise ValueError("Misaligned records")
        if not np.array_equal(np.asarray(row["hits"])[meta["ids"]].any(0), row["picked"]):
            raise ValueError("Selection mismatch")

    def field(table, name):
        data = np.array([r[name] for r in table])
        if data.dtype != np.bool_ or data.shape != (122, 4):
            raise ValueError("Expected four binary matches")
        return data

    anchor = field(baseline, "anchor")
    pool = field(baseline, "local")
    chosen = field(rows, "picked")
    hits = np.array([r["hits"] for r in rows])[:, 1:]
    all_new = hits.any(1)
    for name, s in (("history", slice(0, 112)), ("development", slice(112, 122))):
        print(name, "per output", hits[s].sum((0, 2)).tolist())
        for label, mask in (("anchor", anchor), ("selected", chosen), ("all five", all_new),
                            ("old pool", pool), ("union", pool | all_new)):
            z = mask[s]
            print(label, int(z.sum()), int(z.any(1).sum()), int(z.all(1).sum()))
        print("selected gain/loss", int((chosen[s] & ~anchor[s]).sum()),
              int((anchor[s] & ~chosen[s]).sum()))
    print("multi", [m["i"] for m in bank if len(m["ids"]) > 1])
    print("dual", sum(r["dual"] for r in rows), "of", sum(len(r["pairs"]) for r in rows))
    print("new pairs (input, frame)", (np.argwhere(all_new & ~pool)+1).tolist())
    print("rescued inputs", (np.flatnonzero(all_new.any(1) & ~pool.any(1))+1).tolist())


if __name__ == "__main__":
    audit(Path.cwd())