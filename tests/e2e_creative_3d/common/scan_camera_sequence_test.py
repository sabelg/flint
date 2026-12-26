"""Exercise eight camera captures and interrupted outline review in mobile Chrome."""
import argparse
import functools
import os
from pathlib import Path
import shlex
import shutil
import tempfile
import threading
import time
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer

from web_runtime_check import chrome


def camera_wrapper(directory, browser):
    # Plain light backdrop with a dark rectangular subject and margins on all sides.
    width, height = 160, 120
    luma = bytes(38 if 50 <= x < 110 and 10 <= y < 110 else 215
                 for y in range(height) for x in range(width))
    frame = luma + bytes([128]) * (width * height // 2)
    fixture = directory / 'camera.y4m'
    fixture.write_bytes(b'YUV4MPEG2 W160 H120 F15:1 Ip A1:1 C420jpeg\n' + (b'FRAME\n' + frame) * 4)
    launcher = directory / 'chrome-camera'
    launcher.write_text('#!/bin/sh\nexec ' + shlex.quote(browser) +
                        ' --use-fake-device-for-media-stream --use-fake-ui-for-media-stream' +
                        ' --use-file-for-fake-video-capture=' + shlex.quote(str(fixture)) + ' "$@"\n')
    launcher.chmod(0o700)
    return str(launcher)


def exercise(api, url):
    def wait(expression):
        end = time.monotonic() + 20
        while time.monotonic() < end:
            if api.evaluate(expression):
                return
            time.sleep(.08)
        raise AssertionError((expression, api.evaluate("document.getElementById('status')?.textContent")))

    def click(control):
        api.evaluate(f"document.getElementById('{control}').click()")

    def reload():
        api.evaluate('window.olderDocument=true')
        api.call('Page.reload')
        wait("!window.olderDocument && document.getElementById('batch') && !document.getElementById('camera').disabled")

    api.call('Page.enable')
    api.call('Emulation.setDeviceMetricsOverride', width=412, height=915, deviceScaleFactor=1, mobile=True)
    api.call('Page.navigate', url=url)
    wait("!!document.getElementById('batch')?.onchange && !document.getElementById('camera').disabled")
    assert api.evaluate("document.getElementById('batchOption').hidden")
    api.evaluate("document.querySelector('[data-mode=person]').click()")
    click('batch')
    for index in range(8):
        if index in (0, 3):
            click('camera')
            wait("!document.getElementById('video').hidden && document.getElementById('video').videoWidth>0")
        assert api.evaluate("document.getElementById('editTools').hidden")
        click('snap')
        wait(f"document.getElementById('progress').textContent==='{index + 1} / 8' && !document.getElementById('snap').disabled")
        if index == 2:
            reload()
            wait("document.getElementById('progress').textContent==='3 / 8'")
            assert api.evaluate("document.getElementById('batch').checked")
            assert api.evaluate("document.querySelectorAll('[aria-label*=\u0022awaiting review\u0022]').length===3")
    wait("!document.getElementById('editTools').hidden && document.getElementById('video').srcObject===null")
    for index in range(8):
        assert api.evaluate("document.getElementById('buildActions').hidden")
        wait(f"document.getElementById('stageTag').textContent==='{index * 45}°' && !document.getElementById('save').disabled")
        click('save')
        wait(f"document.querySelectorAll('#slots [data-saved=true]').length==={index+1}")
        if index == 3:
            reload()
            wait("!document.getElementById('editTools').hidden")
    wait("!document.getElementById('buildActions').hidden && !document.getElementById('build').disabled")
    click('build')
    wait("!!document.getElementById('download').href && !document.getElementById('download').hidden")
    click('animate')
    wait("document.getElementById('character')?.textContent==='Your person scan'")
    transfer_url = api.evaluate("location.href")
    api.evaluate("window.olderDocument=true")
    api.call("Page.reload")
    wait("!window.olderDocument && document.getElementById('character')?.textContent==='Your person scan'")
    click('remove')
    wait("!location.hash && document.getElementById('character')?.textContent==='Studio mannequin'")
    api.call('Page.navigate', url='about:blank')
    api.call('Page.navigate', url=transfer_url)
    wait("document.getElementById('status')?.textContent.includes('no longer saved')")



if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--url', help='Scanner URL; defaults to the local gallery source.')
    parser.add_argument('--browser', default=shutil.which('google-chrome') or 'chromium')
    args = parser.parse_args()
    gallery = Path(__file__).resolve().parents[3] / 'examples/art_gallery'
    handler = functools.partial(SimpleHTTPRequestHandler, directory=gallery)
    with ThreadingHTTPServer(('127.0.0.1', 0), handler) as server, tempfile.TemporaryDirectory() as tmp:
        threading.Thread(target=server.serve_forever, daemon=True).start()
        os.chdir(tmp)
        with chrome(camera_wrapper(Path(tmp), args.browser)) as api:
            exercise(api, args.url or f'http://127.0.0.1:{server.server_port}/scanner.html')
        server.shutdown()
    print('Eight camera views, resumed capture and review, then GLB export passed.')
