# python hear.py PLACE 1 : record what the page plays in a few places -> build/look/hear_NAME.webm. STEPS="name|js|seconds;;..."
import os
s=open('check.py').read(); a=s.index('    for a in SHOTS:'); b=s.index("    [print('LOG', l[:500])")
s=s[:a]+'''    ev("PLACE.snd.start()"); time.sleep(3); print('recordings ready', ev('PLACE.snd.ready'))
    for st in os.environ['STEPS'].split(';;'):
        name, js, wt = st.strip().split('|'); ev(js); time.sleep(2.5)
        ev("(()=>{const m=new MediaRecorder(window.TS||=PLACE.snd.tap(),{audioBitsPerSecond:128000}),c=[];window.REC=null;m.ondataavailable=e=>c.push(e.data);m.onstop=async()=>{const u=new Uint8Array(await new Blob(c).arrayBuffer());let s='';for(const v of u)s+=String.fromCharCode(v);window.REC=btoa(s)};m.start();window.MR=m;return 1})()")
        time.sleep(float(wt)/2); now = ev('JSON.stringify(PLACE.snd.now)'); time.sleep(float(wt)/2); ev('MR.stop()'); time.sleep(.4); open(f'build/look/hear_{name}.webm','wb').write(base64.b64decode(ev('REC'))); print(name, now, ev("`${[0,2,4].map(k=>PLACE.get(k).toFixed(1))} ground ${PLACE.get(11)} | ${document.getElementById('street').textContent}`"))
'''+s[b:]
exec(compile(s,'hear','exec'))
