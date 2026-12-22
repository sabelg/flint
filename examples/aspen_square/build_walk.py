"""Compile the portable camera controller through Flint's pinned Wasm toolchain."""
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

here = Path(__file__).resolve().parent
root = here.parents[1]
sys.path.insert(0, str(root/'tools'))
import sketch_wasm as wasm

mojo = shutil.which('mojo') or str(root/'.pixi/envs/default/bin/mojo')
backend = wasm.create_wasm_backend(mojo=mojo, simd128=False, atomics=False)
with tempfile.TemporaryDirectory(prefix='aspen-walk-') as folder:
    work = Path(folder)
    obj = wasm._runtime_object(mojo, backend, work, here/'walk.mojo', 'walk', ('flint_walk',))
    pack = wasm._runtime_object(mojo, backend, work, root/'src/flint/wasm/frame_delivery.mojo',
                                'frame_delivery', ('flint_pack_instances','flint_view_ranges','flint_motion_ranges','flint_visibility_ahead'))
    candidates = wasm._runtime_object(mojo, backend, work, here/'candidates.mojo',
                                      'candidates', ('aspen_candidates',))
    allow = work/'math'
    allow.write_text('sin\ncos\nsinf\ncosf\nfmaxf\nfminf\n')
    subprocess.run([*wasm.resolve_wasm_linker(mojo),'--no-entry','--gc-sections','--export-memory',
                    '--export=__heap_base','--export=flint_walk','--export=flint_pack_instances','--export=flint_view_ranges','-z','stack-size=65536',
                    '--fatal-warnings','--strip-debug','--compress-relocations',
                    '--allow-undefined-file='+str(allow),'--export=aspen_candidates','--export=flint_visibility_ahead','--export=flint_motion_ranges',
                    str(obj),str(pack),str(candidates),'-o',str(Path(sys.argv[1])/'walk.wasm')],check=True)
