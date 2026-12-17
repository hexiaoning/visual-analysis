"""Offline research CLI for appearance variants from one screen photograph."""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np

import portrait_appearance_controls as controls
import portrait_generator_shapes as generator
import portrait_joint_heads as joint
import portrait_opening as opening
import portrait_regional_light as light
import portrait_screen_atlas as atlas
import portrait_screen_subpixel as adapter
import portrait_shared_appearance as shared
import portrait_style_feedback as style
import restore_portrait_set as restore


def _visible_subset(selected):
    """Suppress near-duplicates at viewing scale, after all rendering and eye adjustments."""
    kept, previews = [], []
    for result in sorted(selected, key=lambda row: row[0]):
        gray = cv2.cvtColor(result[1], cv2.COLOR_BGR2GRAY)
        small = cv2.resize(gray[120:432, 100:412], (78, 78), interpolation=cv2.INTER_AREA)
        patch = small[11:69, 9:69].astype(np.float32)
        # Earlier modes win a tie. A small displacement can move a landmark
        # substantially even when the visible appearance hardly changes.
        if all(np.mean((patch-other)**2) >= 4.**2 for other in previews):
            kept.append(result)
            previews.append(patch)
    return kept


def _recall(proxy, head, options, selected, infer):
    """Retain screen support and pairwise checks after any eye correction."""
    import portrait_pool_recall as recall

    if not selected:
        return []
    initial = {j: (j, p, s) for j, p, s in selected}
    # Do not lower the minimum structural or replay support to fill a slot.
    floors = {k: min(s[k] for _, _, s in selected) for k in ('mean', 'correlation')}
    pool = {j: row for j, row in options.items()
            if all(row[2][k] >= floor for k, floor in floors.items())}
    pool.update(initial)
    if len(pool) == len(selected):
        return selected
    rows = list(pool.values())
    pictures = [p for _, p, _ in rows]
    distinct = atlas.difference_test(pictures, infer, {})

    def different(i, j):
        return len(_visible_subset([rows[i], rows[j]])) == 2 and distinct(i, j)

    start = [i for i, (j, _, _) in enumerate(rows) if j in initial]
    table, penalty = recall.costs(proxy, head, pictures, screen=True)
    penalty += np.array([2.-s['correlation']-s['min'] for _, _, s in rows])
    picked = recall.exchange(table, penalty, start, different)
    return [rows[i] for i in picked]


def _add_innovations(raw, proxy, anchor, first, cost, selected, proposals, infer, register, *, compete=False):
    """Judge new faces on the full crop, after registration and display rendering."""
    from itertools import combinations

    camera = joint.BlockMeanCamera(16)
    if not np.isfinite(cost) or cost < 0:
        raise ValueError("Invalid reference error")
    fixed = () if compete else tuple(j for j, _, _ in selected)
    if any(j >= 40 for j, _, _ in selected) or len({j for j, _, _ in selected}) != len(selected):
        raise ValueError("Overlapping hypothesis numbers")
    pictures = {j: image for j, image, _ in selected}
    if len(fixed) >= 4:
        return selected
    options = {j: (j, image, score) for j, image, score in selected} if compete else {}
    for j, (pic, err) in enumerate(proposals, 40):
        if j >= 49 or not camera.contains(proxy, pic) or not np.isfinite(err) or err < 0.:
            raise ValueError("Invalid conditional proposal")
        if err**2 > 2.*cost**2:
            continue
        view = adapter.guard(register(pic), anchor, keep_contours=True)
        score = shared.measure(raw, view)
        if (shared.supported(score) and score['mean'] >= first['mean']-.06
                and score['correlation'] >= first['correlation']-.08):
            pictures[j] = view
            options[j] = (j, view, score)
    # Test display-size differences before choosing the largest group. A near
    # duplicate must not take a slot that a visible alternative could occupy.
    different = atlas.difference_test(pictures, infer, {})

    def passes(a, b):
        return (len(_visible_subset([(j, pictures[j], None) for j in (a, b)])) == 2
                and different(a, b))

    keys = [j for j in options if all(passes(j, k) for k in fixed)]
    conflicts = {pair for pair in combinations(keys, 2) if not passes(*pair)}

    def support(group):
        return sum(options[j][2]['correlation']+options[j][2]['min'] for j in group)

    prior = [] if compete else list(selected)
    for count in range(min(len(keys), 4-len(fixed)), 0, -1):
        groups = (g for g in combinations(keys, count)
                  if not any(pair in conflicts for pair in combinations(g, 2)))
        best = max(groups, key=support, default=None)
        if best is not None:
            return prior+[options[j] for j in best]
    return prior


def select(raw, faces, errors, infer, *, balance_eyes=False, complete_features=False,
           patch_selection=None, expressions=None, learned=None, joint_screen=False, layered=None,
           recall_head=None, innovations=None):
    """Screen the whole set against the full crop before comparing any pair."""
    if recall_head is not None and layered is None:
        raise ValueError("Recall selection requires layered proposals")
    if layered is not None and not joint_screen:
        raise ValueError("Layered proposals require joint screening")
    if joint_screen and learned is None:
        raise ValueError("Joint screening requires learned features")
    if learned is not None and (not complete_features or expressions is None or patch_selection is not None):
        raise ValueError("Learned modes require expression completion without patch ranking")
    if patch_selection is not None and not complete_features:
        raise ValueError("Patch selection requires completion")
    shared._check(raw)
    proxy = style.screen_input(raw)
    camera = joint.BlockMeanCamera(16)
    if (not 1 <= len(faces) <= 9 or len(errors) != len(faces) or infer is None
            or any(not np.isfinite(e) or e < 0. for e in errors)
            or any(p.shape != raw.shape or p.dtype != np.uint8
                   or not camera.contains(proxy, p) for p in faces)):
        raise ValueError("Expected valid predictions of the same observation")
    base, _ = shared._guidance(raw)

    def register(p):
        return light.present(base, light.register(raw, p))

    anchor = register(faces[0])
    first = shared.measure(raw, anchor)
    pictures, options = {}, {}

    def consider(j, pic, err):
        if err**2 > 2.*errors[0]**2:
            return
        if j >= 20:
            view = adapter.guard(register(pic), anchor, keep_contours=True)
        else:
            view = adapter.guard(register(pic), anchor) if j else anchor
        score = shared.measure(raw, view) if j else first
        if (shared.supported(score) and score['mean'] >= first['mean']-.06
                and score['correlation'] >= first['correlation']-.08):
            pictures[j] = view
            options[j] = (j, view, score)

    for j, (pic, err) in enumerate(zip(faces, errors)):
        consider(j, pic, err)
    if innovations is not None and not complete_features and not balance_eyes:
        return _add_innovations(raw, proxy, anchor, first, errors[0], list(options.values()),
                                innovations, infer, register, compete=True)
    selected = [] if joint_screen else atlas.select(pictures, (), options, infer, 4, {})
    ids = list(range(len(faces)))
    all_options = options.copy()
    if complete_features and (len(selected) < 4 or patch_selection is not None):
        import portrait_feature_completion as completion
        fixed = tuple(j for j, _, _ in selected)
        options.clear()
        extra = list(completion.proposals(proxy, faces, errors) if expressions is None else expressions)
        for j, (pic, err, _) in enumerate(extra, 10):
            ids.append(j)
            consider(j, pic, err)
        if joint_screen:
            all_options.update(options)
        elif len(fixed) < 4:
            selected.extend(atlas.select(pictures, fixed, options, infer, 4-len(fixed), {}))
        if patch_selection is not None and selected:
            import portrait_patch_selection as patches
            head, model = patch_selection
            all_options.update(options)
            threshold = {k: min(s[k] for _, _, s in selected)-.01 for k in ('mean', 'correlation')}
            eligible = [i for i, j in enumerate(ids) if j in all_options and
                        all(all_options[j][2][k] >= v for k, v in threshold.items())]
            distinct = atlas.difference_test(pictures, infer, {})
            picked = patches.select(
                proxy, head, [*faces, *(p for p, _, _ in extra)], [*errors, *(e for _, e, _ in extra)],
                [ids.index(j) for j, _, _ in selected], lambda a, b: distinct(ids[a], ids[b]),
                infer, model, eligible=eligible)
            selected = [all_options[ids[i]] for i in picked]
    if learned is not None and len(selected) < 4:
        fixed = tuple(j for j, _, _ in selected)
        options.clear()
        import portrait_feature_modes as modes
        parents = [*faces, *(p for p, _, _ in extra)]
        costs = [*errors, *(e for _, e, _ in extra)]
        for j, (pic, err, _) in enumerate(modes.expand(proxy, parents, costs, learned), 20):
            consider(j, pic, err)
        if joint_screen:
            all_options.update(options)
            if layered is not None:
                options.clear()
                for j, (pic, err, _) in enumerate(layered, 30):
                    consider(j, pic, err)
                all_options.update(options)
            selected = atlas.select(pictures, (), all_options, infer, 4, {}, prefer_families=False)
        else:
            selected.extend(atlas.select(pictures, fixed, options, infer, 4-len(fixed), {}))
    if balance_eyes:
        import portrait_eye_balance
        selected = portrait_eye_balance.alternative(raw, selected, infer)
    if layered is not None:
        selected = _visible_subset(selected)
        if recall_head is not None:
            selected = _recall(proxy, recall_head, all_options, selected, infer)
    if innovations is not None:
        selected = _visible_subset(selected)
        selected = _add_innovations(raw, proxy, anchor, first, errors[0], selected, innovations, infer, register)
    return selected


def predict(raw, head, model, directions, infer, *, cpu=False, anatomy=False, balance_eyes=False,
            complete_features=False, patch_model=None, resynthesize=False, feature_modes=None,
            joint_screen=False, layered=False, recall=False, innovation=None):
    if innovation is not None and not anatomy:
        raise ValueError("Innovations require anatomy")
    if recall and not layered:
        raise ValueError('Recall selection requires layered proposals')
    if layered and not joint_screen:
        raise ValueError("Layered proposals require joint screening")
    if joint_screen and feature_modes is None:
        raise ValueError("Joint screening requires learned features")
    if feature_modes is not None and not resynthesize:
        raise ValueError("Feature modes require expression resynthesis")
    if resynthesize and (not complete_features or patch_model is not None):
        raise ValueError("Expression resynthesis requires completion without patch ranking")
    if complete_features and not anatomy:
        raise ValueError('Completion requires anatomical renders')
    proxy = style.screen_input(raw)
    camera = joint.BlockMeanCamera(16)
    for device in (['CPU'] if cpu else ['GPU', 'CPU']):
        try:
            encode, decode, devices = style.split_runner(model, device, transform=generator.steer)
            features, initial = generator._prepare(proxy, head, encode, decode)
            err = float(np.mean((np.float32(camera.forward(initial))-proxy)**2)**.5)
            center = camera.project_smooth(proxy, initial)
            if anatomy:
                import portrait_anatomical_grid as grid
                proposals = grid.render(proxy, center, features, infer, decode)
            else:
                proposals = controls.render(proxy, center, features, directions, decode)
            rows = [(center, err), *proposals]
            faces, errors = zip(*rows)
            extra = None
            if resynthesize:
                import portrait_expression_resynthesis as expressions
                extra = expressions.proposals(proxy, center, err, infer, encode, decode)
            learned = None
            if feature_modes is not None:
                import portrait_feature_modes as modes
                learned = modes.proposals(proxy, center, err, infer, encode, decode, feature_modes)
            additions = None
            if layered:
                import portrait_layered_features as layers
                additions = layers.proposals(proxy, center, err, infer)
            innovations = None
            if innovation is not None:
                from portrait_innovation import render
                innovations = render(proxy, head, innovation, encode, decode)
            return select(raw, faces, errors, infer, innovations=innovations,
                          balance_eyes=balance_eyes, expressions=extra,
                          learned=learned, joint_screen=joint_screen, layered=additions,
                          recall_head=head if recall else None,
                          complete_features=complete_features,
                          patch_selection=None if patch_model is None else (head, patch_model)), devices
        except RuntimeError:
            if device == 'CPU':
                raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source', type=Path)
    parser.add_argument('output', type=Path, help='New directory')
    parser.add_argument('--models', type=Path, required=True)
    parser.add_argument('--landmarks', type=Path, required=True)
    parser.add_argument('--joint-heads', type=Path, required=True)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--directions', type=Path, help='Pretrained appearance directions')
    mode.add_argument('--anatomy', action='store_true', help='Change contours based on the measured face')
    parser.add_argument('--balance-eyes', action='store_true',
                        help='Try an alternative with less eye aperture imbalance. May change expression.')
    parser.add_argument('--cpu', action='store_true')
    parser.add_argument('--complete-features', action='store_true',
                        help='Try extra feature combinations after screening the anatomical renders.')
    parser.add_argument('--patch-selection', type=Path,
                        help='Calibrated shape and texture model for fixed-size feature selection.')
    parser.add_argument('--resynthesize', action='store_true',
                        help='Use re-encoded expressions for the eight completion slots.')
    parser.add_argument('--feature-modes', type=Path, help='Pooled appearance basis for additional eye and lip modes.')
    parser.add_argument('--innovation', type=Path, help='Add coherent residual proposals from a local trained model.')
    parser.add_argument('--recall', action='store_true', help='Reconsider competing faces at the same display count.')
    parser.add_argument('--layered', action='store_true', help='Try eyelid and mouth occlusion variants.')
    parser.add_argument('--joint-screen', action='store_true',
                        help='Compare registered modes together before fixing any candidate.')
    args = parser.parse_args()
    if args.innovation and not args.anatomy:
        parser.error('--innovation requires --anatomy')
    if args.recall and not args.layered:
        parser.error('--recall requires --layered')
    if args.layered and not args.joint_screen:
        parser.error('--layered requires --joint-screen')
    if args.joint_screen and not args.feature_modes:
        parser.error('--joint-screen requires --feature-modes')
    if args.feature_modes and not args.resynthesize:
        parser.error('--feature-modes requires --resynthesize')
    if args.resynthesize and (not args.complete_features or args.patch_selection):
        parser.error('--resynthesize requires --complete-features without --patch-selection')
    if args.patch_selection and not args.complete_features:
        parser.error('--patch-selection requires --complete-features')
    if args.complete_features and not args.anatomy:
        parser.error('--complete-features requires --anatomy')
    if args.output.exists():
        parser.error("Output already exists")
    cv2.setNumThreads(1)
    cv2.ipp.setUseIPP(False)
    photo = cv2.imdecode(np.frombuffer(args.source.read_bytes(), np.uint8), 1)
    if photo is None:
        raise ValueError("Cannot decode input photo")

    def align(image):
        return restore.align(image, args.models)

    raw, _ = shared.align_screen(photo, align, allow_closeup=True)
    if not shared.face_confirmed(raw, align):
        raise ValueError("Unconfirmed face")
    innovation = None
    if args.innovation:
        import portrait_innovation
        innovation = portrait_innovation.load(args.innovation)
    feature_modes = None
    if args.feature_modes:
        import portrait_feature_modes
        feature_modes = portrait_feature_modes.load(args.feature_modes)
    patch_model = None
    if args.patch_selection:
        import portrait_patch_selection as patches
        patch_model = patches.load(args.patch_selection, 32, args.joint_heads, args.landmarks)
    results, devices = predict(raw, joint.runner(args.joint_heads), args.models/'gfpgan-v1.4-fp32.onnx',
                               None if args.anatomy else controls.load(args.directions),
                               opening.runner(args.landmarks, not args.cpu), cpu=args.cpu, anatomy=args.anatomy,
                               balance_eyes=args.balance_eyes, complete_features=args.complete_features,
                               patch_model=patch_model, resynthesize=args.resynthesize,
                               feature_modes=feature_modes, joint_screen=args.joint_screen, layered=args.layered,
                               recall=args.recall, innovation=innovation)
    args.output.mkdir()

    def write(name, pic):
        ok, data = cv2.imencode('.png', pic)
        if not ok:
            raise OSError("Cannot encode output")
        with (args.output/name).open('xb') as f:
            f.write(data.tobytes())

    write('input.png', raw)
    records = []
    for j, image, scores in results:
        write(f'candidate-{j}.png', image)
        write(f'replay-{j}.png', shared.replay(raw, image)[0])
        records.append(dict(index=j, eye_adjusted=scores.get("eye_adjusted", False),
                            structural_agreement=scores['mean'], detail=scores['detail'],
                            replay_correlation=scores['correlation']))
    with (args.output/'results.json').open('x', encoding='utf8') as f:
        json.dump(dict(generator_devices=devices, hypotheses=records, anatomy=args.anatomy,
                       complete_features=args.complete_features, patch_selection=patch_model is not None,
                       resynthesize=args.resynthesize, feature_modes=feature_modes is not None,
                       joint_screen=args.joint_screen, layered=args.layered, recall=args.recall,
                       innovation=innovation is not None,
                       warning="Generated hypotheses only. Scores do not indicate identity or probability."),
                  f, indent=2, allow_nan=False)


if __name__ == '__main__':
    main()
