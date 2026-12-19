"""Stage gallery modules used by an individually rebuilt sketch."""
import argparse
from pathlib import Path
from shutil import copy2

GALLERY = Path(__file__).resolve().parent
ROOT = GALLERY.parents[1]
SHELF = ('scan/asset-shelf.mjs', 'scan/shelf-preview-worker.mjs')
DECODER = ('tools/vendor/meshopt_reference.js', 'tools/sketch_glb.js')


def runtime_files(scene):
    if scene == 'asset_studio':
        return [*SHELF, 'scan/asset-studio.mjs']
    if scene == 'sunset_farm':
        return list(SHELF)
    if scene == 'maroon_glade':
        return ['scanner.html', 'acting.html', 'deepsong-assets/Base.glb',
                *(str(p.relative_to(GALLERY)) for p in sorted((GALLERY/'scan').rglob('*'))
                  if p.is_file() and p.suffix in {'.mjs', '.css', '.webp'} and p.name != 'glb-reader.mjs')]
    return []


def stage(scene, output):
    for name in runtime_files(scene):
        target = output / name
        target.parent.mkdir(exist_ok=True, parents=True)
        copy2(GALLERY / name, target)
    write_decoder(output)


def write_decoder(output):
    path = output / 'scan' / 'glb-reader.mjs'
    path.parent.mkdir(exist_ok=True, parents=True)
    parts = [(ROOT / name).read_text() for name in DECODER]
    path.write_text('\n'.join([*parts, 'export {parseFlintGLB,flintModelGraph};\n']))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('scene', choices=['asset_studio', 'sunset_farm', 'maroon_glade', 'decoder'])
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    if args.scene == 'decoder':
        write_decoder(args.output)
    else:
        stage(args.scene, args.output)
