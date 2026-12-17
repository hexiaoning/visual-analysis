"""Run full-crop and internal shape predictions together on one offline photo."""
import argparse
from itertools import combinations
from pathlib import Path

import cv2
import numpy as np

import portrait_feature_patterns as patterns
import portrait_residual_modes as modes
import portrait_reflected_ensemble as ensemble
import portrait_repeatable_motion as motion
import portrait_generator_shapes as shapes
import portrait_joint_heads as joint
import portrait_opening as opening
import portrait_regional_light as light
import portrait_shared_appearance as shared
import portrait_style_feedback as feedback


def augment(raw, fixed, images, errors, landmarks, *, both=False, coverage=False):
    """Compare after registration. A valid full-size alternative can be lost at 32px."""
    count = 10 if coverage and len(images) == 10 else 6 if coverage else 5
    if len(images) != count or len(errors) != count or not all(np.isfinite(e) and e >= 0 for e in errors):
        raise ValueError(f"Expected {count} shape proposals with finite replay errors")
    base, _ = shared._guidance(raw)
    pictures = {key: pic for key, pic, _ in fixed}
    extra = {}
    for i, (face, error) in enumerate(zip(images, errors)):
        if error**2 > 2.*errors[0]**2:
            continue
        pic = light.present(base, light.register(raw, face))
        stats = shared.measure(raw, pic)
        if shared.supported(stats):
            pictures[i+3] = pic
            extra[i] = (i+3, pic, dict(stats, joint=True))

    detail = {k: (shared.band(p, (1.4, 7.)), shared.band(p, (3.5, 11.)))
              for k, p in pictures.items()}
    heights = {}

    def height(k):
        if k not in heights:
            heights[k] = opening.measure(pictures[k], landmarks)
        return heights[k]

    def distinct(a, b):
        if shared.separated(detail[a], detail[b]):
            return True
        if landmarks is None:
            return False
        fine = shared.distance(detail[a][0], detail[b][0])
        if max(min(fine['left'], fine['right']), fine['mouth']) < .15:
            return False
        return opening.change(height(a), height(b), fine) is not None

    eligible = [i for i in extra if i < 5 and all(distinct(i+3, key) for key, _, _ in fixed)]
    different = {(i, j): distinct(i+3, j+3) for i, j in combinations(eligible, 2)}
    wide = shapes._pack(eligible, different, errors)
    kept = wide
    if 0 in eligible and 0 not in wide:
        distinct_from_center = [i for i in eligible if i and different[0, i]]
        kept = (0, *shapes._pack(distinct_from_center, different, errors))
    result = [*fixed, *(extra[i] for i in kept)]
    if coverage:
        # Keep the default view exactly as presented. Test each addition against
        # that entire view after registration, including full-resolution routes.
        chosen = [key for key, _, _ in result]
        options = [i+3 for i in extra if i < 6 and i+3 not in chosen]
        different = motion.signatures(pictures, landmarks)
        cost = {i+3: e for i, e in enumerate(errors)}
        more = motion.extend(chosen, options, different, cost)
        learned = [i+3 for i in extra if i >= 6]
        if learned:
            # Teeth and the iris can appear or disappear, leaving no matching
            # points. Require repeatable contour changes in at least two regions.
            compare = patterns.supplement(pictures, different)
            more += motion.extend([*chosen, *more], learned, compare, cost)
        return result, [extra[key-3] for key in more]
    if both:
        return result, [extra[i] for i in wide] if kept != wide else []
    return result


def coverage_views(raw, result, images, errors, landmarks, preview, residuals, limit):
    """Choose at most limit additions on the photos the user will actually see."""
    import portrait_posterior_cover as cover

    if not isinstance(limit, int) or not 1 <= limit <= 12:
        raise ValueError("Expected a positive limit up to twelve")
    base, _ = shared._guidance(raw)
    fixed = {key: pic for key, pic, _ in result}
    proposals = {}
    for i, (image, error) in enumerate(zip(images, errors)):
        if i+3 in fixed or error**2 > 2.*errors[0]**2:
            continue
        pic = light.present(base, light.register(raw, image))
        stats = shared.measure(raw, pic)
        if shared.supported(stats):
            proposals[i+3] = (i+3, pic, dict(stats, joint=True))
    pictures = {**fixed, **{k: row[1] for k, row in proposals.items()}}
    different = patterns.supplement(pictures, motion.signatures(pictures, landmarks))
    pool = [k for k in proposals if all(different(k, old) for old in fixed)]
    if not pool:
        return []
    scores = cover.estimate(preview, [pictures[k] for k in pool], residuals, 32)
    if fixed:
        # The same residual draws are shared across both calls. A default
        # picture can already be the closest match to an entire drawn face.
        present = cover.estimate(preview, list(fixed.values()), residuals, 32)
        scores = np.maximum(scores, present.max(axis=1, keepdims=True))

    def distinct(i, j):
        return different(pool[i], pool[j])

    indices = cover.choose(scores, limit, distinct, required=())
    return [proposals[pool[i]] for i in indices]


def analyze(raw, head, encode, decode, landmarks=None, *, coverage=False, residuals=None, extra_limit=None,
            flow_model=None, transfer_flow=False, shape_model=None, texture_bank=None, region_products=False,
            contour_model=None, registered_bank=None, subpixel=None, internal_profiles=False, view_inversion=False):
    if view_inversion and landmarks is None:
        raise ValueError('View inversion requires landmarks')
    if internal_profiles and landmarks is None:
        raise ValueError('Internal profiles require landmarks')
    if subpixel is not None and landmarks is None:
        raise ValueError("Subpixel proposals require landmarks")
    if registered_bank is not None and landmarks is None:
        raise ValueError("Registered detail requires landmarks")
    if contour_model is not None and landmarks is None:
        raise ValueError("Contour regression requires landmarks")
    if region_products and landmarks is None:
        raise ValueError("Region products require landmarks")
    if texture_bank is not None and landmarks is None:
        raise ValueError('Texture sampling requires landmarks')
    if shape_model is not None and (landmarks is None or residuals is not None):
        raise ValueError("Shape atlas requires landmarks and excludes residual modes")
    if transfer_flow and flow_model is None:
        raise ValueError("Flow transfer requires a conditional model")
    if flow_model is not None and residuals is not None:
        raise ValueError("Choose either conditional flow or residual modes")
    if extra_limit is not None and residuals is None:
        raise ValueError("The extra view limit requires residual statistics")
    identity = shapes.grid((), (0., 0., 0.))
    tested = 0

    def restore(pic):
        nonlocal tested
        tested += 1
        return decode((*encode(pic), identity))

    faces = list(light.predictions(raw, restore))
    fixed = light.choose(raw, faces, predict=restore, landmarks=landmarks)
    proxy = feedback.screen_input(raw)
    coverage = (coverage or view_inversion or internal_profiles or subpixel is not None or registered_bank is not None
                or contour_model is not None or region_products
                or texture_bank is not None or shape_model is not None or residuals is not None or flow_model is not None)
    if coverage:
        images, errors = ensemble.render(proxy, head, encode, decode)
        if residuals is not None or flow_model is not None:
            def decode_draft(pic):
                return decode((*encode(pic), identity))
            if flow_model is not None:
                import portrait_conditional_flow as flow
                additional, residual_errors, _ = flow.render(proxy, flow_model, decode_draft)
                if transfer_flow:
                    from portrait_flow_transfer import transfer
                    # Keep the original proposals' errors: exact projection must
                    # not turn a poor match into a free pass.
                    additional = [transfer(proxy, images[0], p) for p in additional]
            else:
                additional, residual_errors = modes.render(proxy, head, residuals, decode_draft)
            images += additional
            errors += residual_errors
        if extra_limit is None:
            result, alternatives = augment(raw, fixed, images, errors, landmarks, coverage=True)
        else:
            import portrait_joint_recipes as regions
            result = augment(raw, fixed, images[:5], errors[:5], landmarks)
            preview = next(joint.candidates(proxy, head))
            for recipe, image in regions.propose(proxy, preview, images, errors, residuals):
                images.append(image)
                errors.append(max(errors[j] for j in recipe))
            alternatives = coverage_views(raw, result, images, errors, landmarks, preview,
                                          residuals, extra_limit)
    else:
        images, errors, _ = shapes.generate(proxy, head, encode, decode)
        result, alternatives = augment(raw, fixed, images, errors, landmarks, both=True)
    if shape_model is not None:
        from portrait_screen_atlas import explore
        alternatives += explore(raw, proxy, [*result, *alternatives], landmarks, shape_model)
    if texture_bank is not None and result:
        from portrait_screen_texture import expand
        alternatives += expand(raw, proxy, [*result, *alternatives], landmarks, texture_bank,
                               images[0], errors[0], restore, shape_model=shape_model)
    if region_products and result:
        from portrait_screen_products import expand
        alternatives += expand(raw, [*result, *alternatives], landmarks)
    if contour_model is not None and result:
        from portrait_screen_contours import expand
        alternatives += expand(raw, proxy, [*result, *alternatives], landmarks, contour_model)
    if registered_bank is not None and result:
        from portrait_registered_refiner import expand
        alternatives += expand(raw, [*result, *alternatives], registered_bank, landmarks, restore)
    if subpixel is not None and result:
        from portrait_screen_subpixel import expand
        alternatives += expand(raw, proxy, [*result, *alternatives], landmarks, subpixel, restore)
    if internal_profiles and result:
        from portrait_internal_profiles import render
        from portrait_screen_subpixel import screen_candidates
        faces = (pic for _, pic, _ in render(proxy, restore))
        alternatives += screen_candidates(raw, [*result, *alternatives], landmarks, faces, 700)
    if view_inversion and result:
        from portrait_view_inversion import render
        from portrait_screen_subpixel import screen_candidates
        faces = (pic for pic, error in render(proxy, images[0], head, restore)
                 if error**2 <= 2*errors[0]**2)
        alternatives += screen_candidates(raw, [*result, *alternatives], landmarks, faces, 1200)
    # Regional compositions use previous outputs and require no further decoder call.
    study = light.format_rows(raw, result, tested+min(10, len(images)))
    if coverage:
        study['coverage'] = True
    if alternatives:
        study['alternatives'] = light.format_rows(raw, alternatives, len(images))['rows']
    return study


def runner(model, head, *, cpu=False, landmarks=None, coverage=False, residuals=None, extra_limit=None,
            flow_model=None, transfer_flow=False, shape_model=None, texture_bank=None, region_products=False,
            contour_model=None, registered_bank=None, subpixel=None, internal_profiles=False, view_inversion=False):
    functions = None
    device = 'CPU' if cpu else 'GPU'

    def run(raw):
        nonlocal functions, device
        while True:
            try:
                if functions is None:
                    functions = feedback.split_runner(model, device, transform=shapes.steer)
                if device == 'CPU' and flow_model is not None and hasattr(flow_model[0], 'gpu'):
                    flow_model[0].gpu = None
                if device == 'CPU' and subpixel is not None:
                    subpixel.gpu = None
                study = analyze(raw, head, *functions[:2], landmarks, coverage=coverage,
                                residuals=residuals, extra_limit=extra_limit, flow_model=flow_model,
                                transfer_flow=transfer_flow, shape_model=shape_model,
                                texture_bank=texture_bank, region_products=region_products,
                                contour_model=contour_model, registered_bank=registered_bank, subpixel=subpixel,
                                internal_profiles=internal_profiles, view_inversion=view_inversion)
                if flow_model is not None and hasattr(flow_model[0], 'devices'):
                    study['flow_devices'] = sorted(flow_model[0].devices)
                if subpixel is not None:
                    study['subpixel_devices'] = sorted(subpixel.devices)
                return dict(study, devices=functions[2])
            except RuntimeError:
                if device == 'CPU':
                    raise
                functions = None
                device = 'CPU'
    return run


def main():
    import restore_portrait_set as restore
    from portrait_screen_sets import report

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('sources', type=Path, nargs='+')
    parser.add_argument('--models', type=Path, required=True, help='Folder with local GFPGAN and SCRFD')
    parser.add_argument('--joint-heads', type=Path, required=True)
    parser.add_argument('--landmarks', type=Path, help='Local HR-noSA WFLW ONNX')
    parser.add_argument('--aligned', action='store_true', help='Inputs are already 512px aligned crops')
    parser.add_argument('--coverage', action='store_true',
                        help='Keep default views and explore distinct additional shapes and a reflected pass')
    parser.add_argument('--shape-atlas', type=Path,
                        help='32px calibrated shape statistics, requires --landmarks and implies --coverage')
    parser.add_argument('--registered-detail', type=Path,
                        help='Local training bank, requires --landmarks and implies --coverage')
    parser.add_argument('--contour-model', type=Path,
                        help='32px contour regression model, requires --landmarks and implies --coverage')
    parser.add_argument('--view-inversion', action='store_true',
                        help='Correct restorations in four frames, requires --landmarks and implies --coverage')
    parser.add_argument('--internal-profiles', action='store_true',
                        help='Sample edges from this image alone, requires --landmarks and implies --coverage')
    parser.add_argument('--subpixel', type=Path,
                        help='Stochastic detail ONNX model, requires --landmarks and implies --coverage')
    parser.add_argument('--region-products', action='store_true',
                        help='Combine local face hypotheses. Requires --landmarks and implies --coverage')
    parser.add_argument('--local-textures', type=Path,
                        help='Grayscale training crops for texture hypotheses, requires --landmarks')
    learned = parser.add_mutually_exclusive_group()
    learned.add_argument('--conditional-flow', type=Path,
                         help='Offline velocity model for four flow proposals, implies --coverage')
    learned.add_argument('--residual-modes', type=Path,
                        help='32px learned statistics for four extra proposals, implies --coverage')
    parser.add_argument('--transfer-flow', action='store_true',
                        help='Transfer only coherent motion onto the center, requires --conditional-flow')
    parser.add_argument('--extra-limit', type=int, choices=range(1, 13),
                        help='Select up to this many extra views by contour coverage, requires --residual-modes')
    parser.add_argument('--cpu', action='store_true')
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if args.view_inversion and not args.landmarks:
        parser.error('--view-inversion requires --landmarks')
    if args.internal_profiles and not args.landmarks:
        parser.error('--internal-profiles requires --landmarks')
    if args.subpixel and not args.landmarks:
        parser.error('--subpixel requires --landmarks')
    if args.registered_detail and not args.landmarks:
        parser.error('--registered-detail requires --landmarks')
    if args.contour_model and not args.landmarks:
        parser.error('--contour-model requires --landmarks')
    if args.region_products and not args.landmarks:
        parser.error('--region-products requires --landmarks')
    if args.local_textures and not args.landmarks:
        parser.error('--local-textures requires --landmarks')
    if args.shape_atlas and (not args.landmarks or args.residual_modes):
        parser.error('--shape-atlas requires --landmarks and excludes --residual-modes')
    if args.transfer_flow and args.conditional_flow is None:
        parser.error('--transfer-flow requires --conditional-flow')
    if args.extra_limit is not None and args.residual_modes is None:
        parser.error('--extra-limit requires --residual-modes')
    cv2.setNumThreads(1)
    cv2.ipp.setUseIPP(False)
    landmarks = opening.runner(args.landmarks, not args.cpu) if args.landmarks else None
    residuals = flow_model = shape_model = None
    subpixel = None
    if args.subpixel:
        from portrait_screen_subpixel import Predictor
        subpixel = Predictor(args.subpixel, cpu=args.cpu)
    registered_bank = None
    if args.registered_detail:
        from portrait_registered_detail import Bank
        registered_bank = Bank(np.load(args.registered_detail, mmap_mode='r', allow_pickle=False))
    texture_bank = contour_model = None
    if args.contour_model:
        from portrait_contour_model import load
        contour_model = load(args.contour_model, 32, args.landmarks)
    if args.local_textures:
        from portrait_local_texture import TextureBank
        texture_bank = TextureBank(np.load(args.local_textures, mmap_mode='r', allow_pickle=False))
    if args.shape_atlas:
        from portrait_shape_statistics import load
        shape_model = load(args.shape_atlas, 32, args.landmarks)
    if args.conditional_flow:
        from portrait_flow_device import load_screen
        flow_model = load_screen(args.conditional_flow, cpu=args.cpu)
    if args.residual_modes:
        from portrait_residual_training import load_checked
        residuals = load_checked(args.residual_modes, 32, args.joint_heads)
    run = runner(args.models/'gfpgan-v1.4-fp32.onnx', joint.runner(args.joint_heads),
                 cpu=args.cpu, landmarks=landmarks, coverage=args.coverage, residuals=residuals,
                 extra_limit=args.extra_limit, flow_model=flow_model, transfer_flow=args.transfer_flow,
                 shape_model=shape_model, texture_bank=texture_bank, region_products=args.region_products,
                 contour_model=contour_model, registered_bank=registered_bank, subpixel=subpixel,
                 internal_profiles=args.internal_profiles, view_inversion=args.view_inversion)
    studies = []
    for path in args.sources:
        pic = cv2.imdecode(np.frombuffer(path.read_bytes(), np.uint8), 1)
        if pic is None:
            raise ValueError(f"Cannot decode {path}")
        if not args.aligned:
            def align(image):
                return restore.align(image, args.models)
            pic, _ = shared.align_screen(pic, align, allow_closeup=True)
            if not shared.face_confirmed(pic, align):
                raise ValueError(f"Cannot confirm face in {path}")
        studies.append(run(pic))
    report(studies, args.output)


if __name__ == '__main__':
    main()
