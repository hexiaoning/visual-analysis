"""Offline research runner for a single aligned 16/32-pixel block-mean observation."""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np

import portrait_crossed_motion as cross
import portrait_feature_patterns as patterns
import portrait_generator_shapes as generator
import portrait_joint_heads as joint
import portrait_paired_motion as paired
import portrait_registered_detail as detail
import portrait_repeatable_motion as motion
import portrait_set_selection as selection
import portrait_style_feedback as style
import portrait_texture_consensus as texture
import portrait_texture_polish as polish
import portrait_view_inversion as views


def _select(center, cost, variants, *, replace_center=False):
    """Keep the baseline by default. No clear reference participates in selection."""
    if not np.isfinite(cost) or cost < 0.:
        raise ValueError("Invalid baseline replay loss")
    images, errors = [center], [cost]
    for image, error in variants:
        images.append(image)
        errors.append(error)
    eligible = [j for j in range(1, len(images)) if errors[j]**2 <= 2*cost**2]
    distinct = patterns.supplement(images, motion.signatures(images))
    chosen = [0, *motion.extend((0,), eligible, distinct, errors)]
    if replace_center:
        chosen = selection.select(images, errors, distinct, len(chosen))
    return [(j, images[j], errors[j]) for j in chosen]


def _endpoints(center, cost, variants):
    """Let two distinct extremes replace a conflicting central prediction."""
    pool = [(center, cost), *variants]
    if len(pool) > 9 or any(not np.isfinite(e) or e < 0 for _, e in pool):
        raise ValueError("Expected up to nine finite, nonnegative prediction errors")
    pics, errors = zip(*pool)
    eligible = [j for j, e in enumerate(errors) if e**2 <= 2*cost**2]
    different = patterns.supplement(pics, motion.signatures(pics))
    edges = {(a, b): different(a, b) for a in eligible for b in eligible if a < b}
    ids = generator._pack(eligible, edges, errors)
    return [(i, *pool[i]) for i in ids]


def propose(raw, center, cost, bank, *, replace_center=False):
    return _select(center, cost, paired.render(raw, center, bank), replace_center=replace_center)


def _generate(raw, center, cost, bank, encode, decode, mode, replace_center):
    if mode == 'motion':
        return propose(raw, center, cost, bank, replace_center=replace_center)
    if mode in ('expression', 'medoid'):
        from portrait_expression_modes import render
        identity = generator.grid((), (0., 0., 0.))

        def decode_expression(features):
            return decode((*features, identity))

        rows = list(render(raw, center, bank, encode, decode_expression))
        drafts = [(a, first) for a, first, _, _ in rows]
        refined = [(b, final) for _, _, b, final in rows]
        if mode == 'medoid':
            import portrait_region_medoid as regions
            pool = [(center, cost)]
            pool.extend((pic, err) for pic, err, _ in regions.alternatives(raw, center, cost, refined))
            ids = regions.select(pool, keep_center=not replace_center)
            return [(i, *pool[i]) for i in ids]
        return _select(center, cost, drafts+refined, replace_center=replace_center)
    if mode not in ('texture', 'refined', 'expanded', 'crossed'):
        raise ValueError("Unknown hypothesis mode")
    variants = list(texture.render(raw, center, bank))
    if mode != 'texture':
        identity = generator.grid((), (0., 0., 0.))

        def restore(features):
            return decode((*features, identity))

        drafts = [pic for pic, _ in variants]
        indices = [i for i, pic in enumerate(drafts) if not np.array_equal(pic, center)]
        variants = [(center, cost)]*len(drafts)
        if indices:
            refined = polish.refine(raw, center, (drafts[i] for i in indices), encode, restore)
            for i, result in zip(indices, refined):
                variants[i] = result
    if mode in ('expanded', 'crossed'):
        variants = list(paired.render(raw, center, bank)) + variants
    selected = _select(center, cost, variants, replace_center=replace_center)
    if mode != 'crossed':
        return selected
    # Do not trade an existing view for an unverified combination.
    extras = list(cross.render(raw, center, cost, variants, bank))
    if extras:
        pool = [(center, cost), *variants]
        start = len(pool)
        pool.extend((pic, error) for pic, error, _ in extras)
        pictures, errors = zip(*pool)
        different = patterns.supplement(pictures, motion.signatures(pictures))
        fixed = [i for i, _, _ in selected]
        added = motion.extend(fixed, range(start, len(pool)), different, errors)
        selected.extend((i, *pool[i]) for i in added)
    return selected


def _opening_difference(faces, infer):
    """Allow a substantial mouth opening only with visible corroboration at two scales."""
    from functools import lru_cache
    import portrait_shape_statistics as geometry

    @lru_cache(None)
    def state(i):
        scale = cv2.getRotationMatrix2D((256., 306.), 0., .925)
        reduced = cv2.warpAffine(faces[i], scale, (512, 512), borderMode=cv2.BORDER_REPLICATE)
        points = [geometry.locate(img, infer) for img in (faces[i], reduced)]
        try:
            return np.stack([geometry.measurements(p) for p in points])
        except ValueError:
            return None

    @lru_cache(None)
    def preview(i):
        gray = cv2.cvtColor(faces[i][120:432, 100:412], cv2.COLOR_BGR2GRAY)
        return cv2.resize(gray, (78, 78), interpolation=cv2.INTER_AREA)[11:69, 9:69].astype(np.float32)

    @lru_cache(None)
    def patches(i):
        return patterns.patches(faces[i])

    def different(i, j):
        if np.mean((preview(i)-preview(j))**2) < 6.**2:
            return False
        first, second = state(i), state(j)
        if first is None or second is None:
            return False
        delta = first-second
        stable = np.where(delta[0]*delta[1] > 0., np.abs(delta).min(axis=0), 0.)
        if stable[4] < 7.:
            return False
        fine, coarse = patterns.gaps(patches(i), patches(j))[:, 2]
        return (fine >= .40 and coarse >= .15) or (stable[4] >= 14. and stable[1] >= 6.)

    return different


def extend_layers(faces, errors, fixed, start, infer):
    visible = patterns.supplement(faces, motion.signatures(faces))
    aperture = _opening_difference(faces, infer)

    def different(i, j):
        return visible(i, j) or aperture(i, j)

    return tuple(motion.extend(fixed, range(start, len(faces)), different, errors))


def choose_recall(raw, head, faces, errors, ids, start, infer):
    import portrait_pool_recall as recall

    visible = patterns.supplement(faces, motion.signatures(faces))
    aperture = _opening_difference(faces, infer)

    def different(i, j):
        return visible(i, j) or (max(i, j) >= start and aperture(i, j))

    return recall.select(raw, head, faces, errors, ids, different)


def add_innovations(raw, result, cost, proposals):
    """Keep prior selections. Screen each newly decoded image before comparison."""
    camera = joint.BlockMeanCamera(512//joint._side(raw))
    if not np.isfinite(cost) or cost < 0.:
        raise ValueError("Invalid reference error")
    fixed = [i for i, _, _ in result]
    if len(fixed) != len(set(fixed)) or any(i >= 40 for i in fixed):
        raise ValueError("Overlapping hypothesis numbers")
    pics = {i: p for i, p, _ in result}
    errors = {}
    for i, (pic, err) in enumerate(proposals, 40):
        if i >= 49 or not camera.contains(raw, pic) or not np.isfinite(err) or err < 0.:
            raise ValueError("Invalid conditional proposal")
        if err**2 <= 2.*cost**2:
            pics[i], errors[i] = pic, err
    different = patterns.supplement(pics, motion.signatures(pics))
    extra = motion.extend(fixed, errors, different, errors)
    return [*result, *((i, pics[i], errors[i]) for i in extra)]


def predict(raw, head, bank, model, *, cpu=False, replace_center=False, mode='motion', calibration=None,
            complete_features=False, patch_model=None, resynthesize=False, feature_modes=None, layered=False,
            recall=False, innovation=None):
    if innovation is not None and mode != "anatomy":
        raise ValueError("Innovations require anatomy")
    if recall and not layered:
        raise ValueError("Recall selection requires layered proposals")
    if layered and feature_modes is None:
        raise ValueError('Layered proposals require feature modes')
    if feature_modes is not None and not resynthesize:
        raise ValueError("Feature modes require expression resynthesis")
    if resynthesize and (not complete_features or patch_model is not None):
        raise ValueError("Expression resynthesis requires completion without patch ranking")
    if patch_model is not None and not complete_features:
        raise ValueError("Patch selection requires completion")
    if complete_features and (mode != 'anatomy' or (replace_center and patch_model is None)
                              or calibration is not None):
        raise ValueError("Completion needs anatomy and replacement needs patch selection")
    camera = joint.BlockMeanCamera(512//joint._side(raw))
    for device in (['CPU'] if cpu else ['GPU', 'CPU']):
        try:
            encode, decode, devices = style.split_runner(model, device, transform=generator.steer)
            features, primary = generator._prepare(raw, head, encode, decode)
            cost = float(np.mean((np.float32(camera.forward(primary))-raw)**2)**.5)
            center = camera.project_smooth(raw, primary)
            if mode in ('semantic', 'appearance', 'anatomy'):
                if mode == 'anatomy':
                    import portrait_anatomical_grid as controls
                elif mode == 'appearance':
                    import portrait_appearance_controls as controls
                else:
                    import portrait_semantic_decoder as controls
                variants = controls.render(raw, center, features, bank, decode)
                if complete_features:
                    import portrait_feature_completion as completion
                    pool = [(center, cost), *variants]
                    result = _select(center, cost, pool[1:])
                    fixed = tuple(j for j, _, _ in result)
                    n = len(pool)
                    if resynthesize:
                        import portrait_expression_resynthesis as expressions
                        proposals = expressions.proposals(raw, center, cost, bank, encode, decode)
                    else:
                        proposals = completion.proposals(raw, *zip(*pool))
                    pool.extend((pic, err) for pic, err, _ in proposals)
                    faces, errors = zip(*pool)
                    different = patterns.supplement(faces, motion.signatures(faces))
                    extra = motion.extend(fixed, range(n, len(pool)), different, errors)
                    ids = fixed+tuple(extra)
                    if feature_modes is not None:
                        import portrait_feature_modes as modes
                        next_id = len(pool)
                        learned = modes.proposals(raw, center, cost, bank, encode, decode, feature_modes)
                        expanded = modes.expand(raw, faces, errors, learned)
                        pool.extend((pic, err) for pic, err, _ in expanded)
                        faces, errors = zip(*pool)
                        different = patterns.supplement(faces, motion.signatures(faces))
                        ids += tuple(motion.extend(ids, range(next_id, len(pool)), different, errors))
                    if layered:
                        import portrait_layered_features as layers
                        next_id = len(pool)
                        additions = layers.proposals(raw, center, cost, bank)
                        pool.extend((pic, err) for pic, err, _ in additions)
                        faces, errors = zip(*pool)
                        ids += extend_layers(faces, errors, ids, next_id, bank)
                        if recall:
                            ids = choose_recall(raw, head, faces, errors, ids, next_id, bank)
                    if patch_model is not None:
                        import portrait_patch_selection as patches
                        ids = patches.select(raw, head, faces, errors, ids, different, bank, patch_model,
                                             keep_center=not replace_center)
                    result = [(i, *pool[i]) for i in ids]
                elif calibration is None:
                    result = (_endpoints if replace_center else _select)(center, cost, variants)
                else:
                    from portrait_conditional_rerank import select
                    pool = [(center, cost), *variants]
                    pics, errors = zip(*pool)
                    ids = select(raw, head, pics, errors, *calibration)
                    result = [(i, *pool[i]) for i in ids]
            elif mode in ('views', 'binocular'):
                identity = generator.grid((), (0., 0., 0.))

                def restore(pic):
                    return decode((*encode(pic), identity))

                proposals = views.render(raw, center, head, restore)
                if mode == 'binocular':
                    if replace_center:
                        raise ValueError("Binocular selection preserves the center")
                    from portrait_view_selection import select
                    result = select(raw, center, cost, proposals)
                else:
                    result = _select(center, cost, proposals, replace_center=replace_center)
            else:
                result = _generate(raw, center, cost, bank, encode, decode, mode, replace_center)
            if innovation is not None:
                from portrait_innovation import render
                result = add_innovations(raw, result, cost, render(raw, head, innovation, encode, decode))
            return result, devices
        except RuntimeError:
            if device == 'CPU':
                raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('input', type=Path)
    parser.add_argument('output', type=Path, help='New directory for results')
    parser.add_argument('--joint-heads', type=Path, required=True)
    parser.add_argument('--gfpgan', type=Path, required=True)
    parser.add_argument('--bank', type=Path, help='From portrait_registered_train.py, unused by views, binocular, anatomy, semantic and appearance')
    parser.add_argument('--directions', type=Path, help='Fitted semantic or appearance controls')
    parser.add_argument('--calibration', type=Path, help='Optional semantic reranking model from portrait_rerank_train')
    parser.add_argument('--landmarks', type=Path, help='Local HR-noSA model for anatomy or reranking')
    parser.add_argument('--strength', type=float, help='Semantic or appearance mode only, 0 to 2.25 (default 1)')
    parser.add_argument('--cpu', action='store_true')
    parser.add_argument('--replace-center', action='store_true',
                        help='In anatomy, semantic or appearance mode, keep the largest distinct set, preferring the center on ties.')
    parser.add_argument('--mode', choices=('motion', 'texture', 'refined', 'expanded', 'crossed', 'views', 'binocular',
                                          'expression', 'medoid', 'semantic', 'appearance', 'anatomy'),
                        default='motion',
                        help='Anatomy changes feature positions based on the current facial landmarks.')
    parser.add_argument('--complete-features', action='store_true',
                        help='Try additional combinations of the anatomical renders.')
    parser.add_argument('--patch-selection', type=Path,
                        help='Calibrated shape and texture model for fixed-size feature selection.')
    parser.add_argument('--resynthesize', action='store_true',
                        help='Use re-encoded expressions for the eight completion slots.')
    parser.add_argument('--innovation', type=Path, help='Add coherent residual proposals from a local trained model.')
    parser.add_argument('--recall', action='store_true', help='Allow joint replacement at the same candidate count.')
    parser.add_argument('--layered', action='store_true', help='Try eyelid and mouth occlusion variants.')
    parser.add_argument('--feature-modes', type=Path, help='Pooled appearance basis for additional eye and lip modes.')
    args = parser.parse_args()
    if args.innovation and args.mode != 'anatomy':
        parser.error('--innovation requires --mode anatomy')
    if args.recall and not args.layered:
        parser.error('--recall requires --layered')
    if args.layered and not args.feature_modes:
        parser.error('--layered requires --feature-modes')
    if args.feature_modes and not args.resynthesize:
        parser.error('--feature-modes requires --resynthesize')
    if args.resynthesize and (not args.complete_features or args.patch_selection):
        parser.error('--resynthesize requires --complete-features without --patch-selection')
    if args.patch_selection and not args.complete_features:
        parser.error('--patch-selection requires --complete-features')
    if args.complete_features and (args.mode != 'anatomy' or (args.replace_center and not args.patch_selection)):
        parser.error('Completion needs anatomy and replacement needs patch selection')
    cv2.setNumThreads(1)
    cv2.ipp.setUseIPP(False)
    raw = cv2.imdecode(np.frombuffer(args.input.read_bytes(), np.uint8), cv2.IMREAD_COLOR)
    camera = joint.BlockMeanCamera(512//joint._side(raw))
    bank = calibration = None
    if args.mode == 'anatomy':
        if (args.landmarks is None or args.calibration is not None or args.directions is not None
                or args.strength is not None or args.bank is not None):
            parser.error('Anatomy requires --landmarks and no bank, calibration, strength or directions')
        import portrait_opening as opening
        bank = opening.runner(args.landmarks, not args.cpu)
    elif args.calibration is not None or args.landmarks is not None:
        if (args.mode != 'semantic' or not args.replace_center
                or args.calibration is None or args.landmarks is None):
            parser.error('Reranking requires --mode semantic --replace-center --calibration and --landmarks')
        import portrait_conditional_rerank as rank
        import portrait_opening as opening
        params = rank.load(args.calibration, len(raw), args.joint_heads, args.landmarks)
        calibration = opening.runner(args.landmarks, not args.cpu), params
    if args.mode == 'binocular' and args.replace_center:
        parser.error('--mode binocular requires the center')
    if args.strength is not None and (args.mode not in ('semantic', 'appearance') or not 0. <= args.strength <= 2.25):
        parser.error('--strength requires semantic or appearance mode and a value between 0 and 2.25')
    if args.mode in ('semantic', 'appearance'):
        if args.mode == 'appearance':
            import portrait_appearance_controls as controls
        else:
            import portrait_semantic_decoder as controls
        if args.directions is None:
            parser.error(f'--mode {args.mode} requires --directions')
        bank = controls.load(args.directions)
        if args.strength is not None:
            bank = tuple(a*np.float32(args.strength) for a in bank)
    elif args.mode not in ('views', 'binocular', 'anatomy'):
        if args.bank is None:
            parser.error('--bank is required except for views, binocular, anatomy, semantic and appearance')
        bank = detail.Bank(np.load(args.bank, allow_pickle=False, mmap_mode='r'))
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
        patch_model = patches.load(args.patch_selection, len(raw), args.joint_heads, args.landmarks)
    results, devices = predict(raw, joint.runner(args.joint_heads), bank, args.gfpgan,
                               cpu=args.cpu, replace_center=args.replace_center, mode=args.mode,
                               calibration=calibration, complete_features=args.complete_features,
                               patch_model=patch_model, resynthesize=args.resynthesize,
                               feature_modes=feature_modes, layered=args.layered,
                               recall=args.recall, innovation=innovation)
    args.output.mkdir()
    records = []
    for j, pic, error in results:
        if not camera.contains(raw, pic):
            raise ArithmeticError("Invalid replay")
        name = f'candidate-{j}.png'
        success, data = cv2.imencode('.png', pic)
        if not success:
            raise OSError("Failed to encode candidate")
        with (args.output/name).open('xb') as f:
            f.write(data.tobytes())
        records.append(dict(file=name, pre_projection_rmse=error))
    with (args.output/'results.json').open('x', encoding='utf8') as f:
        json.dump(dict(gfpgan_devices=devices, mode=args.mode, complete_features=args.complete_features,
                       calibrated=calibration is not None, patch_selection=patch_model is not None,
                       resynthesize=args.resynthesize, feature_modes=feature_modes is not None, layered=args.layered,
                       innovation=innovation is not None, recall=args.recall,
                       center_fixed=not args.replace_center if patch_model is not None else None,
                       hypotheses=records), f, indent=2, allow_nan=False)


if __name__ == '__main__':
    main()
