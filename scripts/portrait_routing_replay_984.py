"""Video-held-out evaluation on previously frozen single-image predictions."""
import json
from pathlib import Path
import sys

import numpy as np

from portrait_routing_984 import calibrate, choose, describe, route_local, signature, train_local


def read(file):
    return json.loads(file.read_text(encoding="utf-8-sig"))


def replay(base):
    main = base/"portrait-polyphase-976"
    keys = read(main/"allkeys.json")
    subsets = base/"portrait-consensus-983"
    subset = read(subsets/"allkeys.json")
    if len(keys) != 122 or len(set(keys)) != len(keys) or len(subset) != 25 or len(set(subset).intersection(keys)) != 25:
        raise ValueError("Incomplete or duplicate keys")
    groups = np.array([k[:8] for k in keys])
    tables = []
    for name in ("patch-972", "shutter-973", "coherent-974", "context-975",
                 "polyphase-976", "displace-978"):
        folder = base/("portrait-"+name)
        if read(folder/"allkeys.json") != keys:
            raise ValueError(name)
        meta = read(folder/"frozen.json")
        hits = np.array([v["hits"] for v in read(folder/"results.json")])
        tables.append((folder, meta, hits))
    extra = []
    for name in ("phase-transfer-980", "drift-981"):
        folder = base/("portrait-"+name)
        if read(folder/"allkeys.json") != subset:
            raise ValueError(name)
        extra.append((folder, read(folder/"frozen.json"),
                      np.array([v["hits"] for v in read(folder/"results.json")])))
    plans = read(subsets/"fallback.json")
    selection = {}
    for stem, file in (("guard", "safe"), ("control", "independent")):
        selection[stem] = (read(subsets/(stem+".json")),
                           np.array([v["hits"] for v in read(subsets/(file+".json"))]))
    signals = []
    features, scores, data = [], [], []
    for i, key in enumerate(keys):
        source = read(main/f"in{i+1}.json")
        truth = read(main/f"truth{i+1}.json")
        geo = source["geo"]
        anchor = tables[0][2][i, 2]
        measurements = []

        def append(folder, row, h, index, ids):
            if (row["i"] != index+1 or read(folder/f"in{index+1}.json")["sha"] != source["sha"]
                    or read(folder/f"truth{index+1}.json")["sha"] != truth["sha"]
                    or not np.array_equal(h[0], tables[0][2][i, 0])):
                raise ValueError((folder, key))
            for j in ids:
                measurements.append((row["edge"][j], row["fit"][j], h[j]))

        for n, (folder, meta, hits) in enumerate(tables):
            if n and not np.array_equal(anchor, hits[i, 1]):
                raise ValueError(("Anchor mismatch", folder, key))
            append(folder, meta[i], hits[i], i, [0, 2, 1, 3, 4, 5] if not n else range(2, 6))
        edge, fit, hit = zip(*measurements)
        signals.append(signature(edge, fit, geo))
        eligible = list(range(25))
        features.append(describe(edge, fit, geo))
        scores.append(hit[1:])
        protected = []
        if key in subset:
            pos = subset.index(key)
            for n, (folder, meta, hits) in enumerate(extra):
                start = 2 if not n else 1
                eligible.extend(len(measurements)-1+j-start for j in meta[pos]["ids"] if j >= start)
                append(folder, meta[pos], hits[pos], pos, range(2 if not n else 1, len(hits[pos])))
            plan = plans[pos]
            meta, hits = selection[plan["stem"]]
            if plan["ids"] != meta[pos]["ids"]:
                raise ValueError("Unverified set")
            offset = len(measurements)-1
            append(subsets, meta[pos], hits[pos], pos, range(1, 5))
            eligible.extend(offset+j-1 for j in plan["ids"])
            if len(plan["ids"]) > 1:
                protected = [offset+j-1 for j in plan["ids"]]
        edge, fit, hit = zip(*measurements)
        data.append((describe(edge, fit, geo), np.array(hit[1:]), edge[1:], fit[1:], protected, eligible))

    signals = np.stack(signals)
    features, scores = np.stack(features), np.stack(scores)
    result = []
    for group in np.unique(groups):
        train = (groups != group) & (np.arange(len(keys)) < 112)
        model = train_local(signals[train], scores[train])
        weights = calibrate(features[train], scores[train])
        for i in np.flatnonzero(groups == group):
            x, hits, edge, fit, protected, eligible = data[i]
            routed = route_local(signals[i], model, edge, fit, protected)
            mask = np.isin(np.arange(len(x)), eligible)
            index = choose(x, weights, edge, np.where(mask, fit, -1.), protected)
            basic = choose(x[:25], weights, edge[:25], fit[:25])
            row = dict(i=int(i), key=keys[i], ids=index, basic=hits[basic].any(0).tolist(),
                       routed_ids=routed, routed=hits[routed].any(0).tolist(),
                       alternatives=[np.flatnonzero(col).tolist() for col in hits[:25].T],
                       anchor=hits[0].tolist(), selected=hits[index].any(0).tolist(),
                       local=hits[:25].any(0).tolist(), union=hits.any(0).tolist(),
                       trained_on=sorted(set(groups[train].tolist())))
            result.append(row)
    return sorted(result, key=lambda r: r["i"]), subset


if __name__ == "__main__":
    rows, subset = replay(Path(sys.argv[1]))
    for name, table in (("history", rows[:112]), ("dev", rows[112:]),
                        ("overlap", [r for r in rows if r["key"] in subset])):
        base = np.array([r["anchor"] for r in table])
        for field in ("anchor", "basic", "selected", "routed", "local", "union"):
            z = np.array([r[field] for r in table])
            print(name, field, z.sum(), z.any(1).sum(), z.all(1).sum(),
                  "gain loss", (z & ~base).sum(), (base & ~z).sum())
    print("multi", [r["key"] for r in rows if len(r["ids"]) > 1])
    Path("route.json").write_text(json.dumps(rows), encoding="utf8")