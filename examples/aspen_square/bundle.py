"""Single, offline web build with the v37 NativeMesh stream and Mojo WASM camera."""
import base64, gzip, sys, json, hashlib, subprocess
from pathlib import Path
here=Path(__file__).resolve().parent
out=Path(sys.argv[1])
for source, digest in json.loads((here/'materials.sha256.json').read_text()).items():
    if hashlib.sha256((here/source).read_bytes()).hexdigest()!=digest:
        raise ValueError(f"{source} changed. Regenerate the WebGPU cache with node {here}/compile_gpu.mjs")
subprocess.run(["node",str(here/"bake_lighting.cjs"),str(out/"aspen.bin"),str(out/"lighting.bin.gz")],check=True)
page=(here/'index.html').read_text()
for key,path in [('MESHLET_GPU','../../tools/flint_view_meshlets.js'),('MATERIAL_GPU','../../tools/flint_material_gpu.js'),('INSTANCE_IDS','../../tools/flint_instance_ids.js'),('OCCLUSION_GPU','../../tools/flint_occlusion_gpu.js'),('FRAME_DELIVERY','../../tools/frame_delivery.js'),('ROOM_STREAM','../../tools/room_stream.js'),('GAUSSIAN','../../tools/gaussian_webgl.js'),('VERT','scene.vert'),('FRAG','scene.frag'),('POST','post.frag'),('HOST','host.js'),('TERRAIN','terrain.js'),('RENDER','render.js'),('WALK','../../tools/sketch_walk.js'),('APP','app.js'),('PLAN','floor.js')]:
    page=page.replace('@@'+key+'@@',(here/path).read_text())
for key,path in [('LIGHTING',out/'lighting.bin.gz'),('WGSL',here/'materials.wgsl.gz'),('BIN',out/'aspen.bin'),('CAM',out/'walk.wasm'),('ART',here/'prints.webp'),('SERIES',here/'ridge-prints.webp'),('CLOTH',here/'rugs.webp'),('TOWN',here/'storefronts.webp'),('RUG',here/'oushak.webp'),('LEAVES',here/'aspen.webp')]:
    data=path.read_bytes()
    if key=='BIN':
        data=gzip.compress(data,compresslevel=7,mtime=0)
    page=page.replace('@@'+key+'@@',base64.b64encode(data).decode())
maps = [base64.b64encode((here / 'textures' / f'{i}-{layer}.webp').read_bytes()).decode()
        for i in range(10) for layer in ('color', 'surface')]
page = page.replace('@@MATERIALS@@', json.dumps(maps))
full=[base64.b64encode((here/'textures'/'hd'/f'{i}-{layer}.webp').read_bytes()).decode()
      for i in range(10) for layer in ('color','surface')]
page=page.replace('@@HIGHRES@@',json.dumps(full))
page=page.replace('@@SPLATS@@',base64.b64encode((out/'aspen.bin.gauss').read_bytes()).decode())
assert '@@' not in page
(out/'AspenSquare.html').write_text(page)
# The HTTP edition receives only the common assets and independently hashed detail.
sys.path.insert(0,str(here.parent.parent/'tools'))
from pack_scene import instance_spans
from room_delivery import export_rooms,stream_html
web=out/'stream'
web.mkdir(exist_ok=True)
def asset(name,ext,data):
    filename=f'{name}.{hashlib.sha256(data).hexdigest()[:12]}.{ext}'
    (web/filename).write_bytes(data)
    return filename
(web/'walking-test.html').write_bytes((here/'walking-test.html').read_bytes())
source=out/'aspen.bin'
export_rooms(source,out/'editable-rooms.json')
streamed,name,geo,manifest=stream_html(page,source,asset,instance_spans(source))
assert len(manifest)==100
(web/'index.html').write_text(streamed.replace('</title>','</title><link rel="icon" href="data:,">'))
(out/'delivery.json').write_text(json.dumps(dict(shell=len(geo),rooms=manifest),indent=2))
