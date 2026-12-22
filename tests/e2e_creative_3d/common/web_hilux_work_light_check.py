"""Measure engine-bay shadows under the movable inspection lamp."""
import base64
import contextlib
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
import sys
from threading import Thread
import time
from urllib.parse import parse_qsl, urlencode, urlsplit, urlunsplit

from png_inspect import decode_and_validate_png
from web_runtime_check import chrome


class Quiet(SimpleHTTPRequestHandler):
    def log_message(self, *args):
        pass


@contextlib.contextmanager
def engine_page(source):
    parts = urlsplit(source)
    if parts.scheme in ("https","http"):
        query = dict(parse_qsl(parts.query))
        query["view"] = "engine"
        yield urlunsplit(parts._replace(query=urlencode(query)))
        return
    page = Path(source).resolve()
    with ThreadingHTTPServer(("127.0.0.1",0),partial(Quiet,directory=str(page.parent))) as server:
        worker = Thread(target=server.serve_forever,daemon=True)
        worker.start()
        try:
            yield f"http://127.0.0.1:{server.server_port}/{page.name}?view=engine"
        finally:
            server.shutdown()
            worker.join()


def verify(url, browser):
    with chrome(browser) as tab:
        tab.call("Page.enable")
        tab.call("Emulation.setDeviceMetricsOverride",width=1000,height=700,deviceScaleFactor=1,mobile=False)
        tab.call("Page.navigate",url=url)
        deadline=time.monotonic()+30
        while not tab.evaluate("!!document.querySelector('#count')?.textContent && !document.querySelector('#work-lamp').hidden"):
            error=tab.evaluate("document.querySelector('#error')?.textContent")
            assert not error and time.monotonic()<deadline,error or "Engine bay failed to initialize"
            time.sleep(.05)
        # Allow hosted textures to finish their independent refinement before comparing pixels.
        tab.evaluate("""new Promise((resolve,reject)=>{
          const start=performance.now();
          function ready() {
            const uploads=Number(document.querySelector('canvas').dataset.refinedTextures || 0);
            if(uploads>0 || !performance.getEntriesByType('resource').some(r=>r.name.includes('.deflate'))) resolve();
            else if(performance.now()-start>30000) reject(Error("Hosted textures did not arrive"));
            else setTimeout(ready,100);
          }
          setTimeout(ready,500);
        })""")

        def render(position,shadow):
            tab.evaluate(f"""(()=>{{
              const pos=document.querySelector('#lamp-position'), s=document.querySelector('#lamp-shadows');
              pos.value={position};pos.dispatchEvent(new Event('change'));
              s.checked={str(shadow).lower()};s.dispatchEvent(new Event('change'));
            }})()""")
            tab.evaluate("new Promise(r=>requestAnimationFrame(()=>requestAnimationFrame(()=>requestAnimationFrame(r))))")
            image=tab.call("Page.captureScreenshot",format="png",
                           clip={"x":460,"y":258,"width":360,"height":220,"scale":1})
            path=Path(f"hilux-{position}-{shadow}.png")
            path.write_bytes(base64.b64decode(image['data']))
            return decode_and_validate_png(str(path))['rgba']

        def mask(lit,shade):
            return {i//4 for i in range(0,len(lit),4)
                    if sum(lit[i:i+3])-sum(shade[i:i+3])>15}

        off=render(0,False)
        left=render(1,False)
        left_shadow=mask(left,render(1,True))
        right=render(3,False)
        right_shadow=mask(right,render(3,True))
        assert min(len(left_shadow),len(right_shadow))>500,(len(left_shadow),len(right_shadow))
        union=len(left_shadow|right_shadow)
        travel=len(left_shadow^right_shadow)/union
        assert travel>.25,travel
        assert len(mask(left,off))>500
        assert not tab.evaluate("document.querySelector('#error').textContent")
        tab.evaluate("document.querySelector('[data-mode=solid]').click()")
        assert tab.evaluate("document.querySelector('#work-lamp').hidden")
        print(f"Engine bay ROI: {len(left_shadow)} and {len(right_shadow)} shadowed pixels; {travel:.1%} changed when moving the lamp.")


if __name__ == '__main__':
    with engine_page(sys.argv[1]) as url:
        verify(url,sys.argv[2])
