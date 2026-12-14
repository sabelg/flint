"""Browser acceptance tests for incremental terrain, streamed buildings and timed audio."""
import argparse
import base64
import io
import json
import os
from pathlib import Path
import shutil
import struct
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer

sys.path.insert(0, str(Path(__file__).resolve().parent))

import flint_cli
import sketch_wasm
import sketch_wasm_abi as abi
import sketch_web
from test_bet_g_webgpu import _make_scene_v7_with_texture

ROOT = Path(__file__).resolve().parents[1]
COMMON = ROOT / "tests/e2e_creative_3d/common"
sys.path.insert(0, str(COMMON))
from web_runtime_check import chrome, firefox_run


def building(x, name):
    binary = struct.pack("<9f", x-.45, 0, 0, x+.45, 0, 0, x, .9, 0)
    gltf = {"asset":{"version":"2.0"}, "buffers":[{"byteLength":len(binary)}],
            "bufferViews":[{"buffer":0,"byteLength":len(binary)}],
            "accessors":[{"bufferView":0,"type":"VEC3","componentType":5126,"count":3}],
            "meshes":[{"primitives":[{"attributes":{"POSITION":0}}]}], "nodes":[{"mesh":0}]}
    return b3dm(gltf,binary,[name])


def b3dm(gltf,binary,names):
    def padded(obj, align):
        data = json.dumps(obj).encode()
        return data + b" " * (-len(data) % align)
    doc = padded(gltf, 4)
    glb = (struct.pack("<4sII", b"glTF", 2, 28+len(doc)+len(binary)) +
           struct.pack("<I4s",len(doc),b"JSON") + doc +
           struct.pack("<I4s",len(binary),b"BIN\0") + binary)
    ft = padded({"BATCH_LENGTH":len(names)}, 8)
    bt = padded({"id":names}, 8) + b"    "
    return struct.pack("<4s6I",b"b3dm",1,28+len(ft)+len(bt)+len(glb),len(ft),0,len(bt),0)+ft+bt+glb


def district():
    """A gridded city in one mesh, with one batch-table record per indexed building."""
    verts, indices, batches, names = [], [], [], []
    for z in range(32):
        for x in range(32):
            i = len(names)
            names.append(f"building-{x}-{z}")
            h = 1.0 + ((x * 7 + z * 3) % 8) * .3
            for height in (0, h):
                for dx, dz in ((-.7,-.7),(.7,-.7),(.7,.7),(-.7,.7)):
                    verts.extend((100+2*x+dx,height,2*z+dz))
                    batches.append(i)
            for a,b,c in ((4,6,5),(4,7,6),(0,1,5),(0,5,4),(1,2,6),(1,6,5),
                          (2,3,7),(2,7,6),(3,0,4),(3,4,7)):
                indices.extend((8*i+a,8*i+b,8*i+c))
    buffers=[struct.pack(f"<{len(verts)}f",*verts),struct.pack(f"<{len(indices)}H",*indices),
             struct.pack(f"<{len(batches)}H",*batches)]
    views, offset=[],0
    for buf in buffers:
        views.append({"buffer":0,"byteOffset":offset,"byteLength":len(buf)})
        offset+=len(buf)
    gltf={"asset":{"version":"2.0"},"buffers":[{"byteLength":offset}],"bufferViews":views,
          "accessors":[{"bufferView":0,"type":"VEC3","componentType":5126,"count":len(batches)},
                       {"bufferView":1,"type":"SCALAR","componentType":5123,"count":len(indices)},
                       {"bufferView":2,"type":"SCALAR","componentType":5123,"count":len(batches)}],
          "meshes":[{"primitives":[{"indices":1,"attributes":{"POSITION":0,"_BATCHID":2}}]}],
          "nodes":[{"mesh":0}]}
    return b3dm(gltf,b"".join(buffers),names)


def incompatible_modules(original, directory):
    # Keep custom claims intact while altering one actual property of the linked module.
    for reason in ("signature", "offset", "shared"):
        reader = abi.Reader(original)
        result = bytes(reader.take(8))
        while reader.pos < len(original):
            kind = reader.byte()
            data = bytes(reader.take(reader.uint()))
            r = abi.Reader(data)
            if kind == 7 and reason == "signature":
                records = [(r.name(), r.byte(), r.uint()) for _ in range(r.uint())]
                wrong = next(i for name, tag, i in records if name == "flint_pcg_world_size")
                data = abi.leb(len(records)) + b"".join(abi.sized(name.encode()) + bytes([tag]) +
                    abi.leb(wrong if name == "flint_pcg_rows_into" else i) for name, tag, i in records)
            if kind == 11 and reason == "offset":
                start = data.index(b"FLNTPABI") + 8*4
                data = data[:start] + bytes([data[start] ^ 4]) + data[start+1:]
            if kind == 2 and reason == "shared":
                marker = abi.sized(b"env") + abi.sized(b"memory") + bytes([2,0])
                assert data.count(marker) == 1
                start = data.index(marker)+len(marker)
                minimum = abi.Reader(data[start:]).uint()
                data = data[:start-1] + bytes([3]) + abi.leb(minimum) + abi.leb(256) + data[start+len(abi.leb(minimum)):]
            result += abi.section(kind, data)
        (directory/(reason+".wasm")).write_bytes(result)


def compare_renderer(api):
    from PIL import Image, ImageChops, ImageStat
    api.evaluate('window.city=flintTerrain.streamTileset("/city.json");city.done')
    route=[]
    for eye,center in (([122,15,35],[120,0,20]),([130,18,30],[130,0,30]),([153,18,58],[150,0,50])):
        api.evaluate(f"flintViewer.setView({eye},{center})")
        images=[]
        picks=[]
        times=[]
        for enabled in ("false","true"):
            api.evaluate(f"flintWebGPURenderer.setMeshletsEnabled({enabled})")
            api.evaluate("(async()=>{for(let i=0;i<5;i++) await frame();})()")
            shot=api.call("Page.captureScreenshot",format="png")["data"]
            images.append(Image.open(io.BytesIO(base64.b64decode(shot))).convert("RGB"))
            picks.append(api.evaluate("flintViewer.pickAt(.5,.5)?.feature?.id"))
            stats=api.evaluate("flintWebGPURenderer.getStats()")
            if enabled=="true":
                visibility=api.evaluate("flintWebGPURenderer.getMeshletVisibility()")
                assert 0<visibility["visible"]<visibility["total"]==stats["indirectMeshlets"], visibility
            times.append([stats["cpuSubmitMs"],stats.get("gpuFrameMs")])
        assert picks[0] and picks[0].startswith("building-") and picks[0]==picks[1],picks
        diff=ImageStat.Stat(ImageChops.difference(*images)).mean
        assert max(diff)<2.0, diff
        route.append({"meanPixelError":diff,"building":picks[0],"cpuGpuMs":times,"clusters":visibility})
    return route


def chrome_memory(pid):
    """Linux snapshot for this browser process tree. PSS apportions shared mappings."""
    pending, seen = [pid], set()
    rss = pss = 0
    while pending:
        current = pending.pop()
        if current in seen:
            continue
        seen.add(current)
        path = Path("/proc") / str(current)
        try:
            for child_list in path.glob("task/*/children"):
                pending.extend(map(int, child_list.read_text().split()))
            for line in (path / "smaps_rollup").read_text().splitlines():
                if line.startswith("Rss:"):
                    rss += int(line.split()[1])
                if line.startswith("Pss:"):
                    pss += int(line.split()[1])
        except (FileNotFoundError, ProcessLookupError, PermissionError):
            continue
    return {"rssMiB": rss/1024, "pssMiB": pss/1024, "processes": len(seen)}


def hosted_checks(api, base):
    api.call("Network.enable")
    api.call("Network.setCacheDisabled",cacheDisabled=False)
    api.call("Network.clearBrowserCache")
    api.call("Network.emulateNetworkConditions",offline=False,latency=45,
             downloadThroughput=1500000,uploadThroughput=500000)
    results={}
    def visit(label, page):
        api.call("Page.navigate",url=base+page+"flintProbe&flintBackend=webgpu")
        for _ in range(180):
            if api.evaluate("!!window.flintTerrain && !!window.flintViewer"): break
            time.sleep(.05)
        result=api.evaluate("""(async()=>{
          const r=await flintTerrain.cook({0:888,1:63});
          const assets=performance.getEntriesByType('resource').filter(e=>e.name.endsWith('.wasm'));
          return {hash:r.worldHash,firstFrameMs:performance.getEntriesByName('flint-first-frame')[0]?.startTime,
            htmlTransfer:performance.getEntriesByType('navigation')[0].transferSize,
            modules:Object.fromEntries(assets.map(e=>[e.name.split('/').pop(),e.transferSize])),
            selected:document.querySelector('#flint-pcg-wasm').dataset.selected,
            simd:globalThis.FLINT_WASM_MANIFEST.simd128};
        })()""")
        assert result.get("firstFrameMs",0)>0, result
        results[label]=result
        return result
    cold=visit("cold","hosted.html?")
    warm=visit("warm","hosted.html?")
    scalar=visit("scalar","hosted.html?flintWasm=scalar&")
    edited=visit("edited","hosted-edited.html?flintWasm=scalar&")
    assert cold["hash"]==warm["hash"]==scalar["hash"]!=edited["hash"], results
    assert cold["simd"] and not scalar["simd"] and cold["selected"]!=scalar["selected"], results
    assert all(cold["modules"].values()) and not any(warm["modules"].values()), results
    assert sum(size>0 for size in edited["modules"].values())==1, results
    assert len(edited["modules"].keys() - scalar["modules"].keys())==1, results
    api.call("Network.emulateNetworkConditions",offline=False,latency=0,downloadThroughput=-1,uploadThroughput=-1)
    return results


def exercise(directory, browser, direct_available):
    release = threading.Event()
    entered = threading.Event()
    offline = threading.Event()
    priority_held, priority_release = threading.Event(), threading.Event()
    requested = []
    browser_pid = None
    class Handler(SimpleHTTPRequestHandler):
        def log_message(self,*_):
            pass
        def end_headers(self):
            if self.path.startswith("/wasm/"):
                self.send_header("Cache-Control","public,max-age=31536000,immutable")
            super().end_headers()
        def do_GET(self):
            if self.path == "/process-memory":
                payload=json.dumps(chrome_memory(browser_pid)).encode()
                self.send_response(200)
                self.send_header("Content-Type","application/json")
                self.end_headers()
                self.wfile.write(payload)
                return
            if self.path.startswith("/priority-"):
                requested.append(self.path)
                if self.path == "/priority-first.b3dm":
                    priority_held.set()
                    priority_release.wait(10)
            if self.path in ("/tileset.json","/east.b3dm","/west.b3dm"):
                if offline.is_set():
                    self.send_error(503)
                    return
                if self.path == "/east.b3dm":
                    entered.set()
                    release.wait(20)
            if self.path == "/edited/pcg.wasm":
                time.sleep(.15)
            return super().do_GET()
    for x,name in [(-1,"west"),(1,"east")]:
        (directory/(name+".b3dm")).write_bytes(building(x,name))
    (directory/"tileset.json").write_text(json.dumps({"asset":{"version":"1.0"},"root":{
        "refine":"ADD","children":[{"boundingVolume":{"sphere":[x,0,0,1]},"content":{"uri":n+".b3dm"}}
                                   for x,n in [(-1,"west"),(1,"east")]]}}))
    children = []
    for x, label in ((0,"first"),(-40,"left"),(40,"right")):
        name = f"priority-{label}.b3dm"
        (directory/name).write_bytes(building(x,label))
        children.append({"boundingVolume":{"sphere":[x,0,0,1]},"content":{"uri":name}})
    (directory/"priority.json").write_text(json.dumps({"asset":{"version":"1.0"},"root":{"children":children}}))
    (directory/"city.b3dm").write_bytes(district())
    (directory/"city.json").write_text(json.dumps({"asset":{"version":"1.0"},"root":{"boundingVolume":{"sphere":[131,31,0,80]},"content":{"uri":"city.b3dm"}}}))
    (directory/"probe.html").write_text("<title>GPU adapter warm-up</title>")
    script = (ROOT/"tools/sketch_wasm_math.js").read_text()+(COMMON/"terrain_benchmark.js").read_text()+(COMMON/"wasm_exports_check.js").read_text()
    cwd = Path.cwd()
    os.chdir(directory)
    try:
        with ThreadingHTTPServer(("127.0.0.1",0),Handler) as server, chrome(browser, extra_args=(
            "--enable-unsafe-webgpu","--enable-features=Vulkan","--use-vulkan=native",
            "--use-angle=vulkan","--ignore-gpu-blocklist")) as api:
            threading.Thread(target=server.serve_forever,daemon=True).start()
            try:
                tab_session=api.session
                api.session=None
                browser_pid=next(p["id"] for p in api.call("SystemInfo.getProcessInfo")["processInfo"] if p["type"]=="browser")
                api.session=tab_session
                api.call("Page.enable")
                api.call("Emulation.setDeviceMetricsOverride",width=420,height=280,deviceScaleFactor=1,mobile=False)
                base=f"http://127.0.0.1:{server.server_port}/"
                api.call("Page.navigate",url=base+"probe.html")
                adapter_ready = False
                for _ in range(20):
                    adapter_ready = api.evaluate("navigator.gpu?.requestAdapter().then(a=>a?.features.has('indirect-first-instance'))")
                    if adapter_ready: break
                    time.sleep(.1)
                api.call("Page.navigate",url=base+"index.html?flintBackend=webgpu&profileGpu=1&flintProbe")
                for _ in range(200):
                    if api.evaluate("!!window.flintViewer && !!window.flintTerrain"): break
                    time.sleep(.1)
                api.evaluate("window.gpuErrors=[]; window.flintWebGPUDevice?.addEventListener('uncapturederror',e=>gpuErrors.push(e.error.message))")
                api.evaluate("window.sampleTerrainProcessMemory=()=>fetch('/process-memory',{cache:'no-store'}).then(r=>r.json());true")
                api.evaluate(script)
                report={}
                report["tiles"]=api.evaluate("startTiles()")
                assert entered.is_set()
                release.set();api.evaluate("finishTiles()")
                offline.set()
                api.call("Network.enable")
                api.call("Network.setCacheDisabled", cacheDisabled=True)
                api.call("Network.emulateNetworkConditions",offline=True,latency=0,downloadThroughput=0,uploadThroughput=0)
                api.evaluate("offlineTiles()")
                api.call("Network.emulateNetworkConditions",offline=False,latency=0,downloadThroughput=-1,uploadThroughput=-1)
                api.evaluate('window.priorityTiles=flintTerrain.streamTileset("/priority.json",{concurrency:1}); true')
                assert priority_held.wait(5), requested
                api.evaluate("flintViewer.setView([40,2,5],[40,0,0]); (async()=>{for(let i=0;i<4;i++) await frame();})()")
                priority_release.set()
                api.evaluate("priorityTiles.done.then(()=>priorityTiles.close())")
                assert requested == [f"/priority-{side}.b3dm" for side in ("first","right","left")], requested
                report["tiles"]["requestOrder"]=requested
                report["terrain"]=api.evaluate(f"terrainChecks({json.dumps(direct_available)})")
                report["directWasm32"]="matched baseline in browser" if direct_available else "compiler rejected wasm32-unknown-unknown"
                report["rowsMs"]=api.evaluate("benchmarkTerrain()")
                report["audio"]=api.evaluate("audioChecks()")
                if direct_available:
                    report["sdkPhysics"]=api.evaluate("compareSdkPhysics()")
                    direct_audio=api.evaluate("audioChecks('/direct/audio.wasm')")
                    assert direct_audio==report["audio"], (direct_audio,report["audio"])
                if adapter_ready:
                    assert api.evaluate("flintViewer.getBackend().backend")=="webgpu", "WebGPU adapter available but renderer fell back"
                if adapter_ready and api.evaluate("flintViewer.getBackend().backend")=="webgpu":
                    report["meshlets"]=compare_renderer(api)
                report["renderer"]=api.evaluate("flintViewer.getBackend()")
                if api.evaluate("gpuErrors.length"):
                    raise AssertionError(api.evaluate("gpuErrors.slice(0,4)"))
                report["hosted"]=hosted_checks(api,base)
                api.call("Network.emulateNetworkConditions",offline=True,latency=0,downloadThroughput=0,uploadThroughput=0)
                api.call("Page.navigate",url=(directory/"index.html").as_uri()+"?flintProbe")
                for _ in range(100):
                    if api.evaluate("location.protocol==='file:' && !!window.flintViewer && !!window.flintTerrain"):
                        break
                    time.sleep(.05)
                offline_hash=api.evaluate("flintTerrain.cook({0:888,1:63},{workers:4}).then(r=>r.worldHash)")
                assert offline_hash==report["hosted"]["cold"]["hash"], offline_hash
                report["offlineFileHash"]=offline_hash
                if shutil.which("geckodriver") and shutil.which("firefox"):
                    report["firefoxWorker"]=firefox_run(base+"hosted.html", """(async()=>{
                      await loadFlintWasmAssets();
                      const host=createFlintUnifiedWasmWorker();
                      try {
                        const tag=name=>document.getElementById('flint-'+name+'-wasm');
                        await host.start({worldBytes:tag('world').flintModule,pcgBytes:tag('pcg').flintModule});
                        const hashes=[];
                        for(const workers of [1,2,4]) {
                          const tile=await host.cookPcg({0:888,1:63},{workers});
                          hashes.push(tile.worldHash);
                        }
                        return {hashes,browser:navigator.userAgent,simd:host.simd128Requested};
                      } finally {host.terminate();}
                    })()""")
                    assert report["firefoxWorker"]["hashes"]==[offline_hash]*3, report["firefoxWorker"]
                print(json.dumps(report),flush=True)
            finally:
                release.set()
                priority_release.set()
                server.shutdown()
    finally:
        os.chdir(cwd)


class WasmBrowserFeatures(unittest.TestCase):
    def test_real_browser(self):
        mojo,_=flint_cli._resolve_mojo_env()
        browser=shutil.which("google-chrome") or shutil.which("chromium")
        if not mojo or not browser:
            self.skipTest("Mojo and Chromium required")
        with tempfile.TemporaryDirectory(prefix="flint-wasm-browser-") as tmp:
            site=Path(tmp)
            src=ROOT/"src/flint/wasm"
            for name,simd in (("scalar",False),("simd",True)):
                sketch_wasm.compile_unified_world_pcg(mojo,src/"world_runtime.mojo",src/"pcg_runtime.mojo",
                                                       site/name,simd128=simd)
            (site/"edited").mkdir()
            text=(src/"pcg_runtime.mojo").read_text()
            old="output[unsafe_offset=(gz - first) * res + gx + lane] = h[lane]"
            self.assertEqual(text.count(old),1)
            edit=site/"edited/terrain.mojo"
            edit.write_text(text.replace(old,old+" * (Float32(1.25) if gx + lane >= res // 2 else Float32(1.0))"))
            sketch_wasm.compile_pcg_runtime(mojo,edit,site/"edited/pcg.wasm",import_memory=True,link_arena=True)
            incompatible_modules((site/"edited/pcg.wasm").read_bytes(),site/"edited")
            sketch_wasm.compile_audio_worklet(mojo,ROOT/"src/flint/audio/wasm_worklet.mojo",site/"audio.wasm")
            (site/"scene.bin").write_bytes(_make_scene_v7_with_texture(16,16))
            sketch_web.main([str(site/"scene.bin"),str(site/"index.html"),"demo.mojo","--worker",
                             "--world-wasm",str(site/"scalar/world_runtime.wasm"),
                             "--pcg-wasm",str(site/"scalar/pcg_runtime.wasm"),"--audio-wasm",str(site/"audio.wasm")])
            for filename, pcg in (("hosted","scalar/pcg_runtime.wasm"),("hosted-edited","edited/pcg.wasm")):
                options=["--simd-world-wasm",str(site/"simd/world_runtime.wasm")]
                if filename=="hosted":
                    options+=["--simd-pcg-wasm",str(site/"simd/pcg_runtime.wasm")]
                sketch_web.main([str(site/"scene.bin"),str(site/(filename+".html")),"demo.mojo","--worker","--wasm-assets",
                                 "--world-wasm",str(site/"scalar/world_runtime.wasm"),"--pcg-wasm",str(site/pcg),
                                 "--audio-wasm",str(site/"audio.wasm"),*options])
            direct_mojo = os.environ.get("FLINT_TEST_DIRECT_MOJO", mojo)
            direct = subprocess.run([
                sys.executable,str(ROOT/"tools/sketch_wasm.py"),"--direct-wasm32","--unified-world-pcg",
                direct_mojo,str(src/"world_runtime.mojo"),str(site/"direct")
            ],text=True,capture_output=True)
            if direct.returncode:
                if "FLINT_TEST_DIRECT_MOJO" in os.environ:
                    self.fail(direct.stderr)
                self.assertIn('No available targets are compatible with triple "wasm32-unknown-unknown"',direct.stderr)
            else:
                subprocess.run([sys.executable,str(ROOT/"tools/sketch_wasm.py"),"--direct-wasm32",
                    "--mode","audio-worklet",direct_mojo,str(ROOT/"src/flint/audio/wasm_worklet.mojo"),
                    str(site/"direct/audio.wasm")],check=True)
            exercise(site,browser,direct.returncode==0)


def export_benchmark(directory):
    mojo, _ = flint_cli._resolve_mojo_env()
    if not mojo:
        raise RuntimeError("Mojo is required to build the benchmark")
    source = ROOT / "src/flint/wasm/pcg_runtime.mojo"
    for name, simd in (("scalar",False),("simd",True)):
        sketch_wasm.compile_pcg_runtime(mojo,source,directory/name/"pcg_runtime.wasm",
                                        simd128=simd,import_memory=True,link_arena=True)
    harness = (ROOT/"tools/sketch_wasm_math.js").read_text()+(COMMON/"terrain_benchmark.js").read_text()
    (directory/"index.html").write_text(
        '<!doctype html><meta name="viewport" content="width=device-width, initial-scale=1">'
        '<title>Flint terrain benchmark</title><h1>Flint terrain benchmark</h1>'
        '<button id="start">Measure 64 × 64 terrain</button><pre id="result"></pre>'
        '<script>'+harness+"""
        document.querySelector("#start").onclick=async function() {
          const output=document.querySelector("#result");
          this.disabled=true;
          output.textContent="Measuring…";
          try {
            const rowsMs=await benchmarkTerrain();
            output.textContent=JSON.stringify({browser:navigator.userAgent,rowsMs},null,2);
          } catch(error) {output.textContent=error.message;}
          finally {this.disabled=false;}
        };
        </script>""", encoding="utf-8")


if __name__ == "__main__":
    parser=argparse.ArgumentParser(add_help=False)
    parser.add_argument("--export-benchmark", type=Path, metavar="DIRECTORY")
    args, rest=parser.parse_known_args()
    if args.export_benchmark:
        export_benchmark(args.export_benchmark)
    else:
        unittest.main(argv=[sys.argv[0],*rest])
