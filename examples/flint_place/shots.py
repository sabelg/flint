# python shots.py : run JS steps and photograph the page itself. STEPS="name|js|wait;;..."
import os,re
s=open('check.py').read(); a=s.index('    for a in SHOTS:'); b=s.index("    [print('LOG', l[:500])")
s=s[:a]+'''    if os.environ.get('DPR'): call('Emulation.setDeviceMetricsOverride', width=W, height=H, deviceScaleFactor=float(os.environ['DPR']), mobile=True); time.sleep(.5)
    for st in os.environ['STEPS'].split(';;'):
        name, js, wt = st.strip().split('|')
        if js.startswith('T '):  # T type x,y x,y ...
            for m in js[2:].split('/'):
                k, *pts = m.split(); call('Input.dispatchTouchEvent', type='touch' + k, touchPoints=[dict(x=float(q.split(',')[0]), y=float(q.split(',')[1]), id=int(q.split(',')[2]) if q.count(',') > 1 else i) for i, q in enumerate(pts)]); time.sleep(.03)
            print(name)
        else: print(name, ev(js))
        time.sleep(float(wt)); open(f'build/look/place_{name}.jpg', 'wb').write(base64.b64decode(call('Page.captureScreenshot', format='jpeg', quality=90)['data'])); print('  ', ev("`${PLACE.stat.fps.toFixed(0)} fps, card ${PLACE.E.gpu.toFixed(1)} ms ${PLACE.E.size.join('x')} | ${document.querySelector('.none')?1:''} ${[0,1,2,4].map(k=>PLACE.get(k).toFixed(1))} | ${document.getElementById('street').textContent} | ${document.getElementById('say').textContent}`"))
'''+s[b:]
exec(compile(s,'shots','exec'))
