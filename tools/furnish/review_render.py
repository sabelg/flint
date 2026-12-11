"""Capture the actual Flint plate with a locked camera and software WebGL."""
import base64
import contextlib
from functools import partial
from io import BytesIO
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Thread
import time
from urllib.parse import quote


@contextlib.contextmanager
def browser(scene):
    from picture_world_capture import _launch_chrome, _QuietHandler, ThreadingHTTPServer

    with ThreadingHTTPServer(("127.0.0.1", 0), partial(_QuietHandler, directory=scene)) as server:
        Thread(target=server.serve_forever, daemon=True).start()
        try:
            with TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
                with _launch_chrome(
                    os.getenv("FLINT_CHROME_BIN", "/usr/bin/google-chrome"), Path(tmp)
                ) as chrome:
                    chrome.call("Page.enable")
                    chrome.call("Runtime.enable")
                    yield chrome, f"http://127.0.0.1:{server.server_port}/"
        finally:
            server.shutdown()


def open_plate(chrome, url, page, width, height, mobile=False):
    chrome.call(
        "Emulation.setDeviceMetricsOverride",
        width=width,
        height=height,
        deviceScaleFactor=1,
        mobile=mobile,
    )
    chrome.call("Page.navigate", url=url + quote(page) + "?placementLights=1&flintBackend=webgl2")
    end = time.monotonic() + 90
    while not chrome.evaluate("Boolean(window.flintViewer)"):
        if time.monotonic() > end:
            raise RuntimeError("Timed out opening the Flint plate")
        time.sleep(0.1)
    decoder = (Path(__file__).resolve().parents[1] / "sketch_glb.js").read_text()
    chrome.evaluate(
        "window.decodeForReview=(()=>{"
        + decoder
        + ";return buf=>{const asset=parseFlintGLB(buf);return [asset,flintModelGraph(asset)]}})()"
    )
    chrome.evaluate(
        """{
      document.head.appendChild(document.createElement('style')).textContent=
        'body>h1,body>footer{display:none!important}';
      window.tick=()=>new Promise(r=>requestAnimationFrame(()=>requestAnimationFrame(r)));
      window.v=flintViewer;
    }"""
    )


def set_camera(c, view):
    c.evaluate(f"v.setView({json.dumps(view['eye'])},{json.dumps(view['target'])});tick()")


def load(c, path, position, name="subject"):
    # Pass a local asset directly to the local renderer, including candidate files outside the gallery.
    data = base64.b64encode(path.read_bytes()).decode("ascii")
    return c.evaluate(
        f"""(async()=>{{
      const bytes=Uint8Array.from(atob('{data}'),x=>x.charCodeAt(0));
      window.reviewBytes=bytes;window.reviewPosition={json.dumps(position)};
      window.subject=await v.loadModel(bytes,
        {{name:{json.dumps(name)},position:{json.dumps(position)}}});
      await subject.detailReady;await tick();return subject.size;
    }})()"""
    )


def screenshot(c):
    from PIL import Image

    raw = c.call("Page.captureScreenshot", format="png")
    return Image.open(BytesIO(base64.b64decode(raw["data"]))).convert("RGB")


def mask(image, empty):
    from PIL import ImageChops

    bands = ImageChops.difference(image, empty).split()
    return ImageChops.lighter(ImageChops.lighter(bands[0], bands[1]), bands[2]).point(
        lambda v: 255 if v > 6 else 0
    )


def frames(c, brief, path):
    pos = brief["shelfPosition"]
    size = load(c, path, pos)
    result = {}
    for name, view in brief["views"].items():
        set_camera(c, view)
        c.evaluate("v.setVisible('subject',true);tick()")
        image = screenshot(c)
        c.evaluate("v.setVisible('subject',false);tick()")
        empty = screenshot(c)
        silhouette = mask(image, empty)
        if not silhouette.getbbox():
            raise ValueError(f"No visible subject in {name} view")
        result[name] = (image, silhouette)
    c.evaluate("v.setVisible('subject',true);tick()")
    return size, result


def frame_latency(c, view):
    # Move the camera each frame to demand a redraw. Synchronize outstanding WebGL work.
    return c.evaluate(
        f"""(async()=>{{
      const camera={json.dumps(view)}, values=[];
      const gl=document.querySelector('canvas').getContext('webgl2');
      for(let i=0;i<15;i++){{
        const eye=[...camera.eye];eye[0]+=(i%2)*.004;
        const t=performance.now();v.setView(eye,camera.target);
        await new Promise(r=>requestAnimationFrame(r));gl.finish();
        if(i>=3)values.push(performance.now()-t);
      }}
      v.setView(camera.eye,camera.target);
      return values.sort((a,b)=>a-b);
    }})()"""
    )


def projected_box(c, width, height, yaw):
    """Project the imported triangle vertices through the active Flint camera."""
    box = c.evaluate(
        """(angle=>{
      const [a,graph]=decodeForReview(reviewBytes.buffer),world=graph.pose(null,0).world;
      const b=[Infinity,Infinity,-Infinity,-Infinity],co=Math.cos(angle),si=Math.sin(angle);
      for(const node of graph.order){
        const mesh=a.doc.meshes[a.doc.nodes[node].mesh];if(!mesh)continue;
        const m=world[node];
        for(const primitive of mesh.primitives){
          const p=a.data(primitive.attributes.POSITION,'VEC3');
          for(let i=0;i<p.length;i+=3){
            const [x,y,z]=[0,1,2].map(k=>m[k]*p[i]+m[k+4]*p[i+1]+m[k+8]*p[i+2]+m[k+12]);
            const uv=v.projectPoint(reviewPosition[0]+co*x+si*z,reviewPosition[1]+y,reviewPosition[2]-si*x+co*z);
            if(!uv)throw Error('Prop crosses the camera plane');
            b[0]=Math.min(b[0],uv[0]);b[1]=Math.min(b[1],uv[1]);
            b[2]=Math.max(b[2],uv[0]);b[3]=Math.max(b[3],uv[1]);
          }
        }
      }
      return b;
    })(%s)"""
        % (yaw * 3.141592653589793 / 180)
    )
    return [round(v * (width if i % 2 == 0 else height)) for i, v in enumerate(box)]
