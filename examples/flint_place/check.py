"""Step 4: open the place in a real browser, take pictures, measure. python check.py PLACE SECONDS "name:x,z,deg[,height]" ... -> build/look/place_NAME.jpg"""
import json, sys, time, base64, os, socket, struct, urllib.request, subprocess, shutil, http.server, threading, functools
os.makedirs('build/look', exist_ok=True); P = sys.argv[1]; WAIT = float(sys.argv[2]); SHOTS = sys.argv[3:]; GPU = os.environ.get('GPU', 'low'); W, H = map(int, os.environ.get('SIZE', '1600x900').split('x')); U = '/tmp/flint_place_check'; shutil.rmtree(U, ignore_errors=True); os.makedirs(U); site = U + '/site'; os.makedirs(site)
for d in (f'{P}/web', 'player'):
    for f in os.listdir(d):
        if f.split('.')[-1] in ('bin', 'webp', 'json', 'wasm', 'js', 'html', 'mp3', 'woff2'): os.symlink(os.path.abspath(f'{d}/{f}'), f'{site}/{f}')
for d in (f'{P}/web/air',):
    if os.path.isdir(d): os.symlink(os.path.abspath(d), f'{site}/air')
class Hd(http.server.SimpleHTTPRequestHandler):
    def log_message(s, *a): pass
if os.environ.get('BENCH'):
    for f in os.listdir('bench'): os.symlink(os.path.abspath(f'bench/{f}'), f'{site}/{f}')
srv = http.server.ThreadingHTTPServer(('127.0.0.1', 8137), functools.partial(Hd, directory=site)); threading.Thread(target=srv.serve_forever, daemon=True).start()
fl = ['--enable-unsafe-webgpu', '--enable-features=Vulkan', '--use-vulkan=native', '--use-angle=gl-egl'] + (['--ozone-platform=headless'] if GPU == 'low' else ['--ozone-platform=wayland', '--disable-vulkan-surface']); env = dict(os.environ, LD_PRELOAD='/usr/lib/x86_64-linux-gnu/libdrm.so.2 /usr/lib/x86_64-linux-gnu/libdrm_amdgpu.so.1'); url = os.environ.get('URL', 'http://127.0.0.1:8137/' + os.environ.get('PAGE', 'index.html')) + '?time&' + os.environ.get('ARGS', '')
pr = subprocess.Popen(['google-chrome', '--headless=new', '--user-data-dir=' + U + '/u', f'--window-size={W},{H + 87}', '--no-first-run', '--js-flags=--expose-gc', *fl, '--ignore-gpu-blocklist', '--remote-debugging-port=9393', '--autoplay-policy=no-user-gesture-required', url], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, env=env)
try:
    for _ in range(40):
        time.sleep(.3)
        try: T = [t for t in json.load(urllib.request.urlopen('http://127.0.0.1:9393/json')) if t['type'] == 'page']; break
        except Exception: pass
    u = T[0]['webSocketDebuggerUrl']; h, path = u[5:].split('/', 1); host, port = h.split(':'); s = socket.create_connection((host, int(port))); s.sendall(f'GET /{path} HTTP/1.1\r\nHost: {h}\r\nUpgrade: websocket\r\nConnection: Upgrade\r\nSec-WebSocket-Key: {base64.b64encode(os.urandom(16)).decode()}\r\nSec-WebSocket-Version: 13\r\n\r\n'.encode()); f = s.makefile('rb')
    while f.readline().strip(): pass
    n = 0; log = []
    def call(m, **k):
        global n; n += 1; d = json.dumps(dict(id=n, method=m, params=k)).encode(); L = len(d); s.sendall(b'\x81' + (bytes([128 | L]) if L < 126 else bytes([254]) + struct.pack('>H', L)) + b'\0\0\0\0' + d)
        while True:
            _, l = f.read(2); l &= 127; l = struct.unpack('>H', f.read(2))[0] if l == 126 else struct.unpack('>Q', f.read(8))[0] if l == 127 else l; r = json.loads(f.read(l))
            if r.get('method') in ('Runtime.consoleAPICalled', 'Runtime.exceptionThrown'): q = r['params']; log.append(q.get('type', 'EXC') + ' ' + (' '.join(str(a.get('value', a.get('description', ''))) for a in q.get('args', [])) or json.dumps(q.get('exceptionDetails', {}).get('exception', {}).get('description', q))))
            if r.get('id') == n: return r.get('result', {})
    ev = lambda e: call('Runtime.evaluate', expression=e, returnByValue=True, awaitPromise=True, userGesture=True).get('result', {}).get('value'); call('Runtime.enable'); t = time.time()
    while not ev("!!window.PLACE&&document.getElementById('cover').classList.contains('gone')") and time.time() - t < 34: time.sleep(.25)
    print('ready after', round(time.time() - t, 1), 's |', ev("document.getElementById('load').textContent"), '| size', ev("window.PLACE&&PLACE.E.size.join('x')"), 'errors', ev("JSON.stringify((window.ERR||[]).slice(0,6))")); [print('LOG', l[:700]) for l in log[:14]]
    for x in filter(None, os.environ.get('JS', '').split(';;')): print('JS', x[:60], '->', ev(x)); time.sleep(.6)
    for a in SHOTS:
        name, q = a.split(':'); q = q.split(','); act = q[4:] if len(q) > 4 else []; ev(f"PLACE.{'raw' if name[0] == 'r' else 'set'}({q[0]},{q[1]},{q[2]}*Math.PI/180{',' + q[3] if len(q) > 3 and q[3] else ''})"); 
        for k in act: ev(f"PLACE.key['{k}']=1")
        time.sleep(WAIT); open(f'build/look/place_{name}.jpg', 'wb').write(base64.b64decode(call('Page.captureScreenshot', format='jpeg', quality=93)['data'] if os.environ.get('UI') else ev('PLACE.snap()').split(',')[1])); print(name, ev("(()=>{const s=PLACE.stat;return `${s.fps.toFixed(0)} fps, worst ${(s.last*1000||0).toFixed(0)} ms, card ${PLACE.E.gpu.toFixed(1)} ms, ${PLACE.E.size.join('x')}, at ${PLACE.get(0).toFixed(0)},${PLACE.get(2).toFixed(0)} ${(PLACE.get(4)*2.237).toFixed(0)} mph, ground ${PLACE.get(11)}, ${document.getElementById('street').textContent}`})()"))
        for k in act: ev(f"PLACE.key['{k}']=0")
    [print('LOG', l[:500]) for l in log[14:20]]
finally: pr.terminate(); pr.wait(5); shutil.rmtree(U, ignore_errors=True)
