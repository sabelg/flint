"""File I/O and offline review packaging. All camera and landmark fitting runs in Mojo."""
import argparse
import base64
import json
import math
import re
import subprocess
import sys
from pathlib import Path


def export_review(out, solution, text, images):
    out.mkdir(exist_ok=True, parents=True)
    media = {}
    extensions = {'.png': 'png', '.jpg': 'jpeg', '.jpeg': 'jpeg', '.webp': 'webp'}
    if images:
        if not images.is_dir():
            raise ValueError(f"missing image directory {images}")
        for f in images.iterdir():
            ext = f.suffix.lower()
            if ext in extensions and f.stem in solution['cameras'] and f.is_file():
                if f.stem in media:
                    raise ValueError(f"ambiguous image name {f.stem}")
                media[f.stem] = 'data:image/' + extensions[ext] + ';base64,' + base64.b64encode(f.read_bytes()).decode('ascii')
    template = Path(__file__).with_name('multiview.html').read_text(encoding='utf8')
    payload = json.dumps(dict(source=text, fit=solution, images=media), allow_nan=False)
    # Never interpolate a user-provided name into HTML or a script element.
    package = base64.b64encode(payload.encode('ascii')).decode('ascii')
    (out/'Review.html').write_text(template.replace('<!--PROJECT-->', package), encoding='utf8')
    (out/'solution.json').write_text(json.dumps(solution, indent=2, allow_nan=False)+'\n', encoding='ascii')
    vertices = [(key, m['xyz']) for key, m in solution['landmarks'].items() if 'xyz' in m]
    with (out/'landmarks.ply').open('w', encoding='ascii') as f:
        f.write('ply\nformat ascii 1.0\ncomment Y up, metres\n')
        for j, (name, _) in enumerate(vertices):
            f.write(f'comment {j} {name}\n')
        f.write(f'element vertex {len(vertices)}\nproperty float x\nproperty float y\nproperty float z\nend_header\n')
        for _, xyz in vertices:
            f.write(' '.join(map(str, xyz))+'\n')


def run(argv, root, resolve, compile_mojo, newest):
    parser = argparse.ArgumentParser(prog="flint unrender multiview", description=__doc__)
    parser.add_argument('survey', type=Path, help="ASCII .views file with cameras, optional anchors, marks and checks")
    parser.add_argument('--images', type=Path, help="Reference images named for their cameras, for the offline review")
    parser.add_argument('--out', type=Path, help="Directory for solution.json, landmarks.ply and Review.html")
    parser.add_argument('--panels', type=Path, help='Ordered quads for a view-textured surface GLB, requires --images and --out')
    parser.add_argument('--inlier-px', type=float, default=3)
    parser.add_argument('--max-check-px', type=float, help="Fail if independent checks are absent or exceed this limit")
    parser.add_argument('--json', action='store_true')
    parser.add_argument('--dry-run', action='store_true')
    args = parser.parse_args(argv)
    if args.images and not args.out:
        parser.error('--images requires --out')
    if not 0 < args.inlier_px < 1e6 or (args.max_check_px is not None and not 0 <= args.max_check_px < 1e6):
        parser.error("invalid pixel tolerance")
    src, exe = root/'tools/multiview.mojo', root/'build/flint-multiview'
    command = [str(exe), str(args.survey.resolve()), str(args.inlier_px)]
    if args.panels:
        if not args.out or not args.images:
            parser.error("--panels requires --images and --out")
        command.extend([str(args.panels.resolve()), str(args.images.resolve()), str((args.out/'surfaces.glb').resolve())])
    if args.dry_run:
        print(json.dumps(dict(action="multiview", tool_src=str(src), run_cmd=command)))
        return 0
    mojo, env = resolve(root)
    ok, _, error, _ = compile_mojo(mojo_bin=mojo, src=src, out=exe, opt='-O3', env=env,
                                  src_tree_mtime=newest(root/'src'), tests_tree_mtime=newest(root/'tests'),
                                  root=root, cwd=root, force_build=False, werror=True, deterministic_fp=True)
    if not ok:
        print(error, file=sys.stderr)
        return 1
    try:
        if args.out:
            args.out.mkdir(parents=True, exist_ok=True)
        text = args.survey.read_text(encoding='ascii')
        for line in text.splitlines():
            row = line.split()
            if row and not row[0].startswith('#') and len(row)>1 and not re.fullmatch(r'[a-zA-Z0-9_.-]+', row[1]):
                raise ValueError('Use letters, numbers, dots, dashes or underscores in survey IDs')
        result = subprocess.run(command, env=env, capture_output=True, text=True)
        if result.returncode:
            print(result.stderr or result.stdout, file=sys.stderr)
            return 1
        solution = json.loads(result.stdout)
        marks = list(solution['landmarks'].values())
        good = [m for m in marks if 'xyz' in m]
        checks = [v for m in good for v in m['held_out_px'].values()]
        errors = [v['error_px'] for m in good for v in m['views'].values() if v['inlier']]
        def rms(values):
            return math.sqrt(sum(v*v for v in values)/len(values)) if values else None
        summary = dict(accepted=len(good), rejected=len(marks)-len(good), inliers=len(errors),
                       rms_px=rms(errors), checks=len(checks), check_rms_px=rms(checks),
                       check_max_px=max(checks) if checks else None)
        solution['summary'] = summary
        if args.out:
            export_review(args.out, solution, text, args.images)
        print(json.dumps(solution if args.json or not args.out else summary, indent=2, allow_nan=False))
        if args.max_check_px is not None and (not checks or max(checks)>args.max_check_px):
            print('Independent check failed or missing', file=sys.stderr)
            return 1
        return 0 if len(good) == len(marks) else 1
    except (OSError, ValueError) as error:
        print(error, file=sys.stderr)
        return 1
