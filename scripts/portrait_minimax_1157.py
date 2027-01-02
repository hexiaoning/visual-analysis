"""Finite-pool minimax selection for mutually separated single-image proposals."""
from itertools import combinations
import numpy as np
from portrait_flow_lattice_1154 import Family, code, estimate
from portrait_patch_posterior_1142 import patches, disagreement


def pool(obs, grid, pc):
    if (grid.shape!=(15,512,512,3) or pc.shape!=(2,512,512,3)
            or grid.dtype!=np.uint8 or pc.dtype!=np.uint8):
        raise ValueError('expected 15 eye/mouth priors and two PCFlow crops')
    root = Family(obs,grid[0])
    fixed = [root.base]+[root.camera.project_smooth(obs,x) for x in grid[1:]]
    others = [Family(obs,x) for x in pc]
    fixed.extend(f.base for f in others)
    for src,dst in [(root,f) for f in others]+[(f,root) for f in others]:
        field = estimate(src.base,dst.base)
        field[:,:,2] *= .35
        fixed.append(src.render(code(field,2),lock_background=True))
    return np.stack(fixed)


def distances(bank):
    """Keep the three regions separate until evaluating a pair."""
    parts = [[np.stack([r]*3) for r in patches(x)] for x in bank]
    table = np.zeros((len(bank),len(bank),3))
    for j,k in combinations(range(len(bank)),2):
        table[j,k] = table[k,j] = [disagreement(a,b) for a,b in zip(parts[j],parts[k])]
    return table


def minimize(table, valid, limit, anchor=None):
    """Enumerate feasible sets. Order by worst uncovered region, mean, then size."""
    valid = tuple(sorted(valid))
    n = len(table)
    if (table.shape!=(n,n,3) or not np.isfinite(table).all() or (table<0).any()
            or not np.array_equal(table,table.transpose(1,0,2)) or table[np.arange(n),np.arange(n)].any()
            or not 1<=limit<=6 or len(set(valid))!=len(valid)
            or any(i<0 or i>=n for i in valid) or (anchor is not None and anchor not in valid)):
        raise ValueError('invalid pool, limit or anchor')
    if not valid:
        return []
    apart = np.median(table,axis=2)>.30
    worst = table.max(2)[:,list(valid)]
    best = None
    # One candidate must explain all regions of a proposal simultaneously.
    def search(ids, options, cost):
        nonlocal best
        if ids:
            key = (float(cost.max()),float(cost.mean()),len(ids),ids)
            if best is None or key<best:
                best = key
        if len(ids)==limit:
            return
        for pos,i in enumerate(options):
            rest = [j for j in options[pos+1:] if apart[i,j]]
            search(ids+(i,),rest,np.minimum(cost,worst[i]))
    if anchor is None:
        search((),valid,np.full(len(valid),np.inf))
    else:
        search((anchor,),[j for j in valid if apart[anchor,j]],worst[anchor])
    return list(best[-1])


def compare_selection(obs, bank, quality, similarity):
    from portrait_preimage import BlockMeanCamera
    cam = BlockMeanCamera(16)
    if (len(quality)!=len(bank) or len(similarity)!=len(bank)
            or not np.isfinite([quality,similarity]).all()
            or not all(cam.contains(obs,x) for x in bank)):
        raise ValueError("invalid scores or observation")
    valid = [i for i in range(len(bank)) if quality[i]>0 and similarity[i]>=.78]
    if not valid:
        return dict(valid=[],greedy=[],selected=[])
    table = distances(bank)
    apart = np.median(table,axis=2)>.30
    greedy = []
    for i in sorted(valid,key=lambda j:(j!=0,-similarity[j],-quality[j],j)):
        if all(apart[i,j] for j in greedy):
            greedy.append(i)
        if len(greedy)==5:
            break
    selected = minimize(table,valid,len(greedy),anchor=greedy[0])
    def radius(ids):
        return float(table[ids][:,valid].max(2).min(0).max())
    return dict(valid=valid,greedy=greedy,selected=selected,
                before=radius(greedy),after=radius(selected))


def groups(table, valid, representatives):
    """Assign every eligible alternative to one nearest displayed representative."""
    reps = tuple(representatives)
    if (len(set(reps))!=len(reps) or len(set(valid))!=len(valid)
            or not set(reps)<=set(valid) or bool(valid)!=bool(reps)
            or table.shape!=(len(table),len(table),3)
            or any(not 0<=j<len(table) for j in valid)
            or not np.isfinite(table).all() or (table<0).any()):
        raise ValueError("invalid coverage assignment")
    result = {j:[] for j in reps}
    for i in valid:
        if i not in result:
            j = min(reps,key=lambda k:(table[i,k].max(),table[i,k].mean(),k))
            result[j].append(i)
    for j in reps:
        result[j].sort(key=lambda i:(-table[i,j].max(),i))
    return result