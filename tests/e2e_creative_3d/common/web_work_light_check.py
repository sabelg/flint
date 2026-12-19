"""Exercise the same portable workbench with and without probe, shadows, and sheen."""
import base64
from pathlib import Path
import re
import struct
import sys
import time
import zlib

from png_inspect import decode_and_validate_png
from web_runtime_check import check_export, chrome


def variants(page, directory):
    html = page.read_text()
    tag = re.search(r'<script id="take"[^>]*>(.*?)</script>', html, re.S)
    data = bytearray(zlib.decompress(base64.b64decode(tag[1])))
    version, _, frames = struct.unpack_from('<3I', data)
    assert version == 7 and frames == 1
    cursor = 44

    def uint():
        nonlocal cursor
        value, = struct.unpack_from('<I', data, cursor)
        cursor += 4
        return value

    for _ in range(uint()):
        flags = uint()
        n_pos = uint(); cursor += n_pos * 4
        n_nrm = uint(); cursor += n_nrm * (2 if (flags & 1) else 4)
        n_uv0 = uint(); cursor += n_uv0 * (2 if (flags & 2) else 4)
        n_col = uint(); cursor += n_col
        idx_cnt = uint()
        cursor += idx_cnt * (2 if (flags & 4) else 4)
        if (flags & 4) and (idx_cnt & 1):
            cursor += 2
        n_uv1 = uint(); cursor += n_uv1 * (2 if (flags & 2) else 4)
    for _ in range(uint()):
        size = uint()*uint()*4
        cursor += size
    assert uint() == 1, "Expected a single shared environment probe"
    dim, levels = uint(), uint()
    assert dim >= 16 and levels >= 3
    sh = struct.unpack_from('<27f', data, cursor)
    assert min(sh[:3]) > 0 and max(map(abs, sh[3:])) > .01
    cursor += 108
    peak = []
    for level in range(levels):
        size = 6 * (dim >> level) ** 2 * 8
        peak.append(max(max(p[:3]) for p in struct.iter_unpack('<4e', data[cursor:cursor+size])))
        cursor += size
    assert peak[0] > 1 and peak[0] > 1.5*peak[-1], peak

    cursor += 40  # Sun, radiance, intensity, exposure and background.
    probe_offset = cursor
    assert uint() == 1
    lights = uint()
    assert lights == 1 and struct.unpack_from('<f', data, cursor+28)[0] == 1
    cursor += 64 * lights
    draws = uint()
    assert draws == 4
    sheen_offset = None
    for _ in range(draws):
        # Four draw IDs/flags, matrix, material factors, blend, maps and UV set.
        cursor += 16 + 64 + 56 + 24
        specular, *sheen = struct.unpack_from('<5f', data, cursor)
        if sheen[0] > 0:
            assert abs(specular-.24) < .001 and abs(sheen[-1]-.58) < .001
            sheen_offset = cursor + 4
        cursor += 20 + (4 if version >= 7 else 0)
    assert sheen_offset is not None
    print(f"{dim}px cubemap, {levels} roughness levels, peak radiance {peak[0]:.2f} to {peak[-1]:.2f}")

    def variant(name, offset, replacement):
        changed = data.copy()
        changed[offset:offset+len(replacement)] = replacement
        out = directory / (name+'.html')
        payload = base64.b64encode(zlib.compress(changed)).decode('ascii')
        out.write_text(html[:tag.start(1)] + payload + html[tag.end(1):])
        return out.resolve()

    return variant("no-probe", probe_offset, bytes(4)), variant("no-sheen", sheen_offset, bytes(12))


def verify(page, executable=None):
    check_export(page)
    no_probe, no_sheen = variants(page, Path.cwd())
    if not executable:
        return
    with chrome(executable) as tab:
        tab.call("Page.enable")
        tab.call("Network.enable")
        tab.call("Network.emulateNetworkConditions", offline=True, latency=0, downloadThroughput=0, uploadThroughput=0)
        tab.call("Emulation.setDeviceMetricsOverride", width=640, height=400, deviceScaleFactor=1, mobile=False)
        tab.call("Emulation.setEmulatedMedia", features=[{"name":"prefers-reduced-motion", "value":"no-preference"}])

        def open_page(path):
            tab.call("Page.navigate", url=path.resolve().as_uri())
            deadline = time.monotonic() + 20
            while not tab.evaluate("!!document.querySelector('#workbench input')?.oninput"):
                error = tab.evaluate("document.querySelector('#error')?.textContent")
                assert not error and time.monotonic() < deadline, error or "Workbench failed to initialize"
                time.sleep(.05)
            tab.evaluate("document.querySelectorAll('footer,#workbench,h1').forEach(e=>e.style.display='none')")

        def capture(name, light, shadows):
            tab.evaluate(f"""(()=>{{
              const [x,s]=document.querySelectorAll('#workbench input');
              x.value={light};x.dispatchEvent(new Event('input'));
              s.checked={str(shadows).lower()};s.dispatchEvent(new Event('change'));
            }})()""")
            tab.evaluate("new Promise(done=>requestAnimationFrame(()=>requestAnimationFrame(()=>requestAnimationFrame(done))))")
            error = tab.evaluate("document.querySelector('#error').textContent")
            assert not error, error
            path = Path(name+'.png')
            path.write_bytes(base64.b64decode(tab.call("Page.captureScreenshot",format="png")["data"]))
            return decode_and_validate_png(str(path))['rgba']

        def differences(a, b, roi, threshold, floor_only=False):
            x0,y0,x1,y1 = roi
            matches = []
            for y in range(y0,y1):
                for x in range(x0,x1):
                    if floor_only and any((x-cx)**2+(y-185)**2 < 60**2 for cx in (183,320,456)):
                        continue
                    pos = (640*y+x)*4
                    deltas = [a[pos+i]-b[pos+i] for i in range(3)]
                    if (sum(deltas)/3 if floor_only else max(map(abs,deltas))) > threshold:
                        matches.append(x)
            return matches

        open_page(page)
        left = capture("left-lit",-2.9,False)
        shaded_left = capture("left-shadow",-2.9,True)
        right = capture("right-lit",2.9,False)
        shaded_right = capture("right-shadow",2.9,True)
        floor = (80,186,560,269)
        left_mask = differences(left,shaded_left,floor,7,True)
        right_mask = differences(right,shaded_right,floor,7,True)
        assert min(len(left_mask),len(right_mask))>200, (len(left_mask),len(right_mask))
        centers = [sum(xs)/len(xs) for xs in (left_mask,right_mask)]
        assert abs(centers[0]-centers[1])>12, centers
        tab.evaluate("""new Promise((done,fail)=>{
          const canvas=document.querySelector('canvas'), gl=canvas.getContext('webgl2');
          const loss=gl.getExtension('WEBGL_lose_context');
          canvas.addEventListener('webglcontextlost',()=>setTimeout(()=>loss.restoreContext(),100),{once:true});
          canvas.addEventListener('webglcontextrestored',done,{once:true});
          loss.loseContext();setTimeout(()=>fail(Error("Context restoration timed out")),8000);
        }).then(()=>true)""")
        restored = capture("restored-shadow",2.9,True)
        assert not differences(shaded_right,restored,(80,125,560,270),2), "Restoring changed lighting"
        open_page(no_probe)
        simple = capture("probe-disabled",-2.9,False)
        steel = [(410,140,496,198),(278,140,359,198)]
        changes = [len(differences(left,simple,roi,12)) for roi in steel]
        assert min(changes)>250, changes
        open_page(no_sheen)
        matte = capture("sheen-disabled",-2.9,False)
        sheen_changes = len(differences(left,matte,(133,142,232,211),2))
        assert sheen_changes>150, sheen_changes
        assert not differences(left,matte,steel[1],1), "Changing cloth affected the adjacent steel"
        assert tab.resource_urls == {p.resolve().as_uri() for p in (page,no_sheen,no_probe)},tab.resource_urls
        print(f"Shadow centroids {centers}, changed metal pixels {changes}, changed cloth pixels {sheen_changes}")


if __name__ == '__main__':
    verify(Path(sys.argv[1]), sys.argv[2] if len(sys.argv)>2 else None)
