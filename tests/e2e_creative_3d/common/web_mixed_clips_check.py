"""Ray-check rendered mixed clip geometry and its independently stationary copy."""
import sys
import time
from pathlib import Path
from web_runtime_check import chrome

with chrome(sys.argv[1]) as api:
    api.call("Page.enable")
    api.call("Page.navigate", url=Path("scene.html").resolve().as_uri())
    deadline = time.monotonic() + 18
    hits = []
    while time.monotonic() < deadline:
        error = api.evaluate('document.querySelector("#error")?.textContent')
        assert not error, error
        if api.evaluate("Boolean(window.flintViewer)"):
            hits = api.evaluate("""Promise.all([
              ['Face',0,2,2], ['Smile',0,0,2], ['Lantern',0,2,3], ['Face',1,5,0]
            ].map(async ([name,instance,x,y]) => {
              const handle=flintViewer.find(name,instance);
              const hit=await flintViewer.raycastMeshBatch(handle,[[x+.04,y+.04,4,0,0,-1]]);
              return hit.distances[0];
            }))""")
            if all(abs(d - 4) < .001 for d in hits):
                print("PASS live WebGL skinned face, standalone morph, rigid prop and stationary second actor")
                break
        time.sleep(.06)
    else:
        raise AssertionError(f"Mixed clip world-space geometry did not reach its endpoint: {hits}")
