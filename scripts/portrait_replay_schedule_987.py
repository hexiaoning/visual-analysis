"""Replay leave-video-out predictor schedules against archived measurements."""
from pathlib import Path
import json
import sys

import numpy as np

from portrait_schedule_987 import neighbors, prioritize
from portrait_detail_gate import joint_hits

CORE = (972, 973, 974, 975, 976, 978, 985, 986)
EXTRA = (970, 971, 955, 956, 957, 959, 960, 961, 962, 963, 964, 967, 968, 969)


def read(p):
    return json.loads(p.read_text(encoding="utf-8-sig"))


def collect(base, signals):
    reference = base/"portrait-sector-986"
    truth = [read(reference/f"truth{i}.json")['sha'] for i in range(1, 123)]
    common = read(reference/"results.json")
    tables = {}
    for version in CORE+EXTRA:
        folder, = base.glob(f"portrait-*-{version}")
        rows = read(folder/"results.json")
        if len(rows) != (122 if version >= 970 else 112):
            raise ValueError(folder)
        for i, row in enumerate(rows, 1):
            meta = read(folder/f"in{i}.json")
            if (row["i"] != i or signals[i-1]["key"] != meta["key"]
                    or signals[i-1]["sha"] != meta["sha"]
                    or truth[i-1] != read(folder/f"truth{i}.json")["sha"]
                    or row["hits"][0] != common[i-1]["hits"][0]
                    or not np.array_equal(row["hits"], joint_hits(
                        row["appearance"], row["score"], row["energy"]))):
                raise ValueError((folder, i))
        hits = np.asarray([row["hits"] for row in rows])
        ids = list(range(1, hits.shape[1]))
        if version == 972:
            ids = [2, 1, 3, 4, 5]
        elif version in (973, 974, 975, 976, 978):
            if not np.array_equal(hits[:, 1], tables[972][1][:, 0]):
                raise ValueError("Anchor mismatch")
            ids = ids[1:]
        tables[version] = ([f"{version}.{i}" for i in ids], hits[:, ids])
    return tables


def schedule(signals, tables, versions, n, banks):
    names, columns = [], []
    for v in versions:
        ids, h = tables[v]
        names.extend([str(v)] if banks else ids)
        columns.append(h[:n].any(1, keepdims=True) if banks else h[:n])
    h = np.concatenate(columns, axis=1)
    x = np.asarray([r["signature"] for r in signals[:n]])
    groups = np.asarray([r["key"][:8] for r in signals[:n]])
    rows = []
    for i, item in enumerate(signals[:n]):
        train = (groups != groups[i]) & (np.arange(n) < 112)
        weights = neighbors(x[i], x[train])
        row = dict(key=item["key"], train=sorted(set(groups[train].tolist())),
                   pool=h[i].any(0).tolist(), base=h[i, 0].tolist())
        for rule, w, fixed in (("local", weights, False), ("global", np.ones_like(weights), False),
                               ("protected", weights, True), ("static", np.ones_like(weights), True)):
            order = prioritize(h[train], w, 5, anchor=fixed)
            row[rule] = dict(order=[names[j] for j in order], hits=h[i, order].tolist())
        rows.append(row)
    return rows


def report(rows):
    def count(z):
        return [int(z.sum()), int(z.any(1).sum()), int(z.all(1).sum())]
    for field in ("base", "pool"):
        print(field, count(np.array([r[field] for r in rows])))
    for rule in ("local", "global", "protected", "static"):
        hits = np.array([r[rule]["hits"] for r in rows])
        print(rule, *[count(hits[:, :k].any(1)) for k in (1, 2, 3, 5)])


if __name__ == "__main__":
    signals = read(Path("signals.json"))
    if len(signals) != 122 or len({q["key"] for q in signals}) != 122:
        raise ValueError("Expected 122 unique crops")
    data = collect(Path(sys.argv[1]), signals)
    result = {}
    for name, versions, n in (("core", CORE, 122), ("extended", CORE+EXTRA, 112)):
        for banks in (False, True):
            key = name+("_banks" if banks else "_heads")
            rows = schedule(signals, data, versions, n, banks)
            result[key] = rows
            print(key, "history")
            report(rows[:112])
            if n > 112:
                print(key, "development")
                report(rows[112:])
    Path("schedule.json").write_text(json.dumps(result))