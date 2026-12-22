"""Check a hosted Glade can animate before its full-resolution textures arrive."""
import argparse
import base64
import contextlib
from functools import partial
from http.server import ThreadingHTTPServer
import json
from pathlib import Path
import re
import struct
import subprocess
import sys
import tempfile
from threading import Event, Thread
import zlib

from web_hosted_check import GalleryHandler, wait_for
from web_runtime_check import chrome

ROOT = Path(__file__).resolve().parents[3]


def blob(html, name):
    tag = re.search(r'<script id="' + name + r'"[^>]*>(.*?)</script>', html, re.S)
    return base64.b64decode(tag[1])


def split_take(data):
    # Return the exact geometry prefix, texture table and remaining frame/lighting data.
    version, = struct.unpack_from('<I', data)
    assert version == 7
    count, = struct.unpack_from('<I', data, 44)
    cursor = 48
    for _ in range(count):
        flags, = struct.unpack_from('<I', data, cursor)
        cursor += 4
        strides = (
            4,
            2 if (flags & 1) else 4,
            2 if (flags & 2) else 4,
            1,
        )
        for stride in strides:
            length, = struct.unpack_from('<I', data, cursor)
            cursor += 4 + length * stride
        idx_cnt, = struct.unpack_from('<I', data, cursor)
        cursor += 4 + idx_cnt * (2 if (flags & 4) else 4)
        if (flags & 4) and (idx_cnt & 1):
            cursor += 2
        uv1_cnt, = struct.unpack_from('<I', data, cursor)
        cursor += 4 + uv1_cnt * (2 if (flags & 2) else 4)
    prefix = data[:cursor]
    count, = struct.unpack_from('<I', data, cursor)
    cursor += 4
    textures = []
    for _ in range(count):
        width, height = struct.unpack_from('<II', data, cursor)
        size = width * height * 4
        textures.append((width, height, data[cursor+8:cursor+8+size]))
        cursor += 8 + size
    return prefix, textures, data[cursor:]


def manifest(html):
    return json.loads(re.search(r'const upgrades = (\[.*?\]);', html)[1])


def package(directory, source):
    take = zlib.decompress(blob(source, 'take'))
    scene = directory / 'scene.bin'
    scene.write_bytes(take)
    Path(str(scene) + '.clips').write_bytes(zlib.decompress(blob(source, 'flint-clips')))
    guest = directory / 'behavior.wasm'
    guest.write_bytes(blob(source, 'flint-wasm'))
    entry = ROOT / 'examples/sketches/maroon_glade/main.mojo'
    target = directory / 'maroon-glade.html'
    command = [sys.executable, ROOT/'tools/sketch_web.py', scene, target, entry, guest]
    subprocess.run(command, check=True)
    offline = target.read_bytes()
    assert zlib.decompress(blob(offline.decode(), 'take')) == take and not manifest(offline.decode())
    subprocess.run([*command, '--hosted'], check=True)
    html = target.read_text()
    items = manifest(html)
    assert items and all(i['kind'] == 'texture' for i in items)
    assert blob(html, 'flint-clips') == blob(source, 'flint-clips')
    assert blob(html, 'flint-wasm') == blob(source, 'flint-wasm')
    geometry, originals, frames = split_take(take)
    preview_geometry, previews, preview_frames = split_take(zlib.decompress(blob(html, 'take')))
    assert (geometry, frames) == (preview_geometry, preview_frames)
    assert len(previews) == len(originals)
    by_slot = {i['slot']: i for i in items}
    for slot, (before, after) in enumerate(zip(originals, previews), start=1):
        if slot in by_slot:
            i = by_slot[slot]
            assert max(after[:2]) == 64
            assert before == (i['w'], i['h'], zlib.decompress((directory/i['url']).read_bytes()))
        else:
            assert before == after
    sidecar_bytes = sum((directory/url).stat().st_size for url in {i['url'] for i in items})
    print(f'Initial HTML {len(offline):,} → {target.stat().st_size:,} bytes; '
          f'{len(items)} texture upgrades use {sidecar_bytes:,} unique sidecar bytes.')

    # A valid import-only module with the clone ABI must keep original texels on the first frame.
    name = b'flint_clone_albedo_texture'
    imports = bytes([1, 3]) + b'env' + bytes([len(name)]) + name + bytes([0, 0])
    guest.write_bytes(b'\0asm\x01\0\0\0' + bytes([1,4,1,0x60,0,0,2,len(imports)]) + imports)
    clone = directory/'clone.html'
    subprocess.run([sys.executable, ROOT/'tools/sketch_web.py', scene, clone, entry, guest, '--hosted'], check=True)
    assert zlib.decompress(blob(clone.read_text(), 'take')) == take and not manifest(clone.read_text())
    # The viewer uploads one resolution per texture slot on each device.
    return target, len(by_slot)


def play_before_refinement(page, count, browser):
    with ThreadingHTTPServer(('127.0.0.1', 0), partial(GalleryHandler, directory=str(page.parent))) as server:
        server.allow_detail = Event()
        worker = Thread(target=server.serve_forever, daemon=True)
        worker.start()
        try:
            with chrome(browser) as api:
                api.call('Page.enable')
                api.call('Page.navigate', url=f'http://127.0.0.1:{server.server_port}/{page.name}')
                wait_for(api, "document.querySelector('#glade')?.dataset.ready === 'yes'")
                def walk():
                    api.evaluate("""document.querySelector('canvas').focus();
                        document.dispatchEvent(new KeyboardEvent('keydown',{code:'KeyW',key:'w',bubbles:true}));0""")
                    wait_for(api, "document.querySelector('#glade').dataset.pose === 'walk'")
                    api.evaluate("document.dispatchEvent(new KeyboardEvent('keyup',{code:'KeyW',key:'w',bubbles:true}));0")
                    wait_for(api, "document.querySelector('#glade').dataset.pose === 'idle'")
                walk()
                assert not api.evaluate("document.querySelector('canvas').dataset.refinedTextures")
                server.allow_detail.set()
                wait_for(api, f"+document.querySelector('canvas').dataset.refinedTextures === {count}")
                walk()
                assert not api.evaluate("document.querySelector('#error').textContent")
        finally:
            server.allow_detail.set()
            server.shutdown()
            worker.join()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('offline_glade', type=Path)
    parser.add_argument('--browser', help='Chrome or Chromium executable for the delayed-delivery play test')
    args = parser.parse_args()
    source = args.offline_glade.read_text()
    with tempfile.TemporaryDirectory() as temp:
        directory = Path(temp)
        page, count = package(directory, source)
        if args.browser:
            with contextlib.chdir(directory):
                play_before_refinement(page, count, args.browser)
            print('Animation passed before and after full texture delivery.')
