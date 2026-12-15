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


def analyze(raw, head, encode, decode, landmarks=None, *, coverage=False, residuals=None):
    identity = shapes.grid((), (0., 0., 0.))
    tested = 0

    def restore(pic):
        nonlocal tested
        tested += 1
        return decode((*encode(pic), identity))

    faces = list(light.predictions(raw, restore))
    fixed = light.choose(raw, faces, predict=restore, landmarks=landmarks)
    proxy = feedback.screen_input(raw)
    coverage = coverage or residuals is not None
    if coverage:
        images, errors = ensemble.render(proxy, head, encode, decode)
        if residuals is not None:
            def decode_draft(pic):
                return decode((*encode(pic), identity))
            additional, residual_errors = modes.render(proxy, head, residuals, decode_draft)
            images += additional
            errors += residual_errors
        result, alternatives = augment(raw, fixed, images, errors, landmarks, coverage=True)
    else:
        images, errors, _ = shapes.generate(proxy, head, encode, decode)
        result, alternatives = augment(raw, fixed, images, errors, landmarks, both=True)
    study = light.format_rows(raw, result, tested+len(images))
    if coverage:
        study['coverage'] = True
    if alternatives:
        study['alternatives'] = light.format_rows(raw, alternatives, len(images))['rows']
    return study


def runner(model, head, *, cpu=False, landmarks=None, coverage=False, residuals=None):
    functions = None
    device = 'CPU' if cpu else 'GPU'

    def run(raw):
        nonlocal functions, device
        while True:
            try:
                if functions is None:
                    functions = feedback.split_runner(model, device, transform=shapes.steer)
                study = analyze(raw, head, *functions[:2], landmarks, coverage=coverage, residuals=residuals)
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
    parser.add_argument('--residual-modes', type=Path,
                        help='32px learned statistics for four extra proposals, implies --coverage')
    parser.add_argument('--cpu', action='store_true')
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    cv2.setNumThreads(1)
    cv2.ipp.setUseIPP(False)
    landmarks = opening.runner(args.landmarks, not args.cpu) if args.landmarks else None
    residuals = None
    if args.residual_modes:
        from portrait_residual_training import load_checked
        residuals = load_checked(args.residual_modes, 32, args.joint_heads)
    run = runner(args.models/'gfpgan-v1.4-fp32.onnx', joint.runner(args.joint_heads),
                 cpu=args.cpu, landmarks=landmarks, coverage=args.coverage, residuals=residuals)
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