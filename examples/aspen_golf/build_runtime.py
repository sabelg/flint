"""Build Aspen's freestanding browser kernels with Flint's Mojo/LLVM wasm32 exporter."""
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

here = Path(__file__).resolve().parent
root = here.parents[1]
sys.path.insert(0, str(root / 'tools'))
import sketch_wasm as wasm

mojo = shutil.which('mojo') or str(root / '.pixi/envs/default/bin/mojo')
backend = wasm.create_wasm_backend(mojo=mojo, simd128=False, atomics=False)
exports = ('aspen_support', 'aspen_move', 'aspen_view', 'aspen_water')
dest = Path(sys.argv[1]) / 'runtime.wasm'
with tempfile.TemporaryDirectory(prefix='golf-', dir=dest.parent) as temp:
    work = Path(temp).resolve()
    obj = wasm._runtime_object(mojo, backend, work, here / 'runtime.mojo', 'runtime', exports)
    allow = work / 'math'
    allow.write_text('sin\ncos\nexp\nfmax\nfmin\n')
    subprocess.run([*wasm.resolve_wasm_linker(mojo), '--no-entry', '--gc-sections',
                    '--export-memory', '--export=__heap_base', *['--export=' + e for e in exports],
                    '--fatal-warnings', '--strip-debug', '--compress-relocations',
                    '--allow-undefined-file=' + str(allow), str(obj), '-o', str(work / dest.name)], check=True)
    (work / dest.name).replace(dest)
