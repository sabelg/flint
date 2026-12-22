"""Run the Fern Exchange browser editing regression locally or against a hosted URL."""
import sys,time,json,tempfile,threading,functools
from pathlib import Path
ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0,str(ROOT/'tests/e2e_opaque/r1_r7_suite'))
from py_verify import _launch_chrome,_QuietHandler,ThreadingHTTPServer
site=ROOT/'examples/art_gallery/fern-stall'
server=ThreadingHTTPServer(('127.0.0.1',0),functools.partial(_QuietHandler,directory=str(site)))
threading.Thread(target=server.serve_forever,daemon=True).start()
url=sys.argv[1] if len(sys.argv)>1 else f'http://127.0.0.1:{server.server_port}/'
def ready(c,cond):
    end=time.monotonic()+90
    while time.monotonic()<end:
        if c.evaluate(cond):return
        time.sleep(.2)
    raise RuntimeError((cond,c.evaluate("document.body.innerText.slice(-580)"),c.exceptions,c.console_errors))
def setup(c,w,h):
    c.call('Page.enable');c.call('Runtime.enable');c.call('Emulation.setDeviceMetricsOverride',width=w,height=h,deviceScaleFactor=1,mobile=w<700)
def el_visibility(c, element):
    return c.evaluate(f"document.getElementById({json.dumps(element)}).getBoundingClientRect().width > 0")
for w,h in [(1140,740),(390,844)]:
 with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp,_launch_chrome('/usr/bin/google-chrome',Path(tmp)) as c:
    setup(c,w,h);c.call('Page.navigate',url=url)
    ready(c,'document.getElementById("editor")?.disabled===false')
    print(w,c.evaluate('document.getElementById("status").textContent'),flush=True)
    assert c.evaluate("document.documentElement.scrollWidth<=innerWidth")
    assert c.evaluate("new URL(view.src).pathname.endsWith("+repr('plate-mobile.html' if w<700 else 'plate.html')+")")
    ready(c,"document.getElementById('view').contentWindow.flintViewer.pickAt(.5,.52)?.handle===view.contentWindow.flintViewer.find('seeds-01')")
    hit=c.evaluate("""(()=>{const f=document.getElementById('view'), viewer=f.contentWindow.flintViewer, r=f.getBoundingClientRect(), id=viewer.find('seeds-01');for(let v=.39;v<.75;v+=.025)for(let u=.42;u<.6;u+=.02){if(viewer.pickAt(u,v)?.handle===id)return [r.left+r.width*u,r.top+r.height*v]}return null})()""")
    assert hit, "The canister could not be picked"
    x,y=hit
    if w<700:
        c.call('Emulation.setTouchEmulationEnabled',enabled=True,maxTouchPoints=1)
        c.call('Input.dispatchTouchEvent',type='touchStart',touchPoints=[{'x':x,'y':y}])
        c.call('Input.dispatchTouchEvent',type='touchMove',touchPoints=[{'x':x+17,'y':y}])
        c.call('Input.dispatchTouchEvent',type='touchEnd',touchPoints=[])
    else:
        c.call('Input.dispatchMouseEvent',type='mousePressed',x=x,y=y,button='left',clickCount=1)
        c.call('Input.dispatchMouseEvent',type='mouseMoved',x=x+17,y=y,buttons=1)
        c.call('Input.dispatchMouseEvent',type='mouseReleased',x=x+17,y=y,button='left')
    assert c.evaluate("document.querySelector('#inventory [aria-pressed=true]').dataset.id")=="seeds-01"
    ready(c,'Math.abs(Number(across.value))>.01')
    # Exercise every independent model and layout persistence.
    c.evaluate("""for(const [i,b] of [...document.querySelectorAll('#inventory button')].entries()){b.click();across.value=+across.value+.12;across.dispatchEvent(new Event('input'));angle.value=15+i;angle.dispatchEvent(new Event('input'));}save.click()""")
    saved=c.evaluate("JSON.parse(localStorage.getItem('flint:layout:fern-exchange-seed-stall:v1'))")
    assert [p['yaw'] for p in saved['placements']]==[15,16,17],saved
    c.evaluate("angle.value=89;angle.dispatchEvent(new Event('input'));reopen.click()")
    assert c.evaluate('angle.value')=='17'
    c.call('Page.reload');ready(c,'document.getElementById("status")?.textContent.includes("Restored")')
    assert c.evaluate('angle.value')=='15'
    def upload(layout):
        return c.evaluate("(async()=>{const d=new DataTransfer();d.items.add(new File(["+json.dumps(json.dumps(layout))+"],'scene.json',{type:'application/json'}));upload.files=d.files;upload.dispatchEvent(new Event('change'));await new Promise(r=>setTimeout(r,100));return document.getElementById('status').textContent})()")
    invalid=json.loads(json.dumps(saved));invalid['placements'][1]['position']=invalid['placements'][0]['position']
    assert 'overlap' in upload(invalid)
    saved['placements'][0]['yaw']=48
    assert 'Opened layout file' in upload(saved)
    assert c.evaluate('angle.value')=='48'
    c.evaluate("walk.click();for(let i=0;i<12;i++)forward.click()")
    assert c.evaluate("document.getElementById('status').textContent.includes('blocks')")
    c.evaluate("sourceView.click()")
    assert el_visibility(c, 'steps') is False
    assert not c.exceptions,c.exceptions
    print(w,'all three moved, rotated, saved, reopened after refresh, imported, collision checked',flush=True)
server.shutdown()
