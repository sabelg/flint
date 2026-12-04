"""Build the gallery sample and open it and a saved acting take directly in the game."""
import argparse
import functools
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
import os
from pathlib import Path
import tempfile
import threading
import time

from web_runtime_check import chrome


def exercise(tab, base):
    def wait(expression):
        end = time.monotonic() + 35
        while time.monotonic() < end:
            if tab.evaluate(expression):
                return
            time.sleep(.08)
        raise AssertionError((expression, tab.evaluate("document.querySelector('.model-status, #status')?.textContent")))

    tab.call("Page.enable")
    tab.call("Page.addScriptToEvaluateOnNewDocument", source="window.arrivalURL=location.href")
    tab.call("Page.navigate", url=base+"/scanner.html")
    wait("document.querySelector('#sample')?.onclick && !document.querySelector('#sample').disabled")
    assert tab.evaluate("document.querySelector('#openGlade').hidden")
    tab.evaluate("document.querySelector('#sample').click()")
    wait("document.querySelector('#download')?.href && !document.querySelector('#openGlade').disabled")
    tab.evaluate("document.querySelector('#openGlade').click()")
    wait("document.querySelector('.model-status')?.textContent === 'flint-object-scan.glb'")
    assert tab.evaluate("!location.hash && !document.querySelector('.remove').hidden")
    stale = tab.evaluate("arrivalURL")
    assert "#asset=" in stale
    tab.call("Page.navigate", url="about:blank")
    tab.call("Page.navigate", url=stale)
    wait("document.querySelector('.model-status')?.textContent.includes('no longer saved')")
    assert tab.evaluate("document.querySelector('.remove').hidden && !document.querySelector('.add').disabled")

    tab.call("Page.navigate", url=base+"/acting.html")
    wait("!!document.querySelector('#camera')?.onclick")
    tab.evaluate("""(async()=>{
      const {joints}=await import('./scan/rig.mjs');
      const db=await new Promise((ok,no)=>{const req=indexedDB.open('flint-acting',1);
        req.onsuccess=()=>ok(req.result);req.onerror=()=>no(req.error)});
      const frames=[0,.1,.2].map(t=>({time:t,root:[t,0,0],rotations:joints.map(()=>[0,0,0,1])}));
      await new Promise((ok,no)=>{const tx=db.transaction('takes','readwrite');
        tx.objectStore('takes').put({frames},'latest');tx.oncomplete=ok;tx.onabort=()=>no(tx.error)});
      db.close();
    })()""")
    tab.call("Page.reload")
    wait("document.querySelector('#draftStatus')?.textContent.includes('restored')")
    # Storage may be restricted on a phone. Keep the download and take available.
    tab.evaluate("window.originalOpen=indexedDB.open;indexedDB.open=()=>{throw Error('disabled')};"
                 "document.querySelector('#openGlade').click()")
    wait("document.querySelector('#status')?.textContent.includes('Download the animated GLB')")
    assert tab.evaluate("!document.querySelector('#export').hidden && !document.querySelector('#export').disabled")
    tab.evaluate("indexedDB.open=window.originalOpen;document.querySelector('#openGlade').click()")
    wait("document.querySelector('.model-status')?.textContent === 'flint-acting.glb'")
    assert tab.evaluate("document.querySelector('#glade select')?.options[0]?.value==='Acting' && !location.hash")

    # A stale read or second tab cannot consume a newer handoff.
    assert tab.evaluate("""(async()=>{
      const {openScanDatabase,consumeGladeModel}=await import('./scan/scan-transfer.mjs');
      const db=await openScanDatabase();
      await new Promise((ok,no)=>{const tx=db.transaction('session','readwrite');
        tx.objectStore('session').put({id:'new-id',file:new File(['latest'],'latest.glb')},'glade-transfer');
        tx.oncomplete=ok;tx.onabort=()=>no(tx.error)});
      db.close();
      return await consumeGladeModel('stale-id')===null &&
        (await consumeGladeModel('new-id')).name==='latest.glb' && await consumeGladeModel('new-id')===null;
    })()""")
    print("Scanner sample and restored acting take opened through the game importer. Stale and reused handoffs were rejected.")


class QuietHandler(SimpleHTTPRequestHandler):
    def log_message(self, *args):
        pass


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("game", type=Path, help="Exported Maroon's Glade HTML")
    parser.add_argument("--browser", default="/usr/bin/google-chrome")
    args = parser.parse_args()
    game = args.game.resolve(strict=True)
    gallery = Path(__file__).resolve().parents[3]/"examples/art_gallery"
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        (root/"maroon-glade.html").symlink_to(game)
        # Streamed exports may load optional full-resolution assets after the first frame.
        for assets in game.parent.glob("*.assets"):
            (root/assets.name).symlink_to(assets)
        for name in ("scanner.html","acting.html","scan"):
            (root/name).symlink_to(gallery/name)
        os.chdir(root)
        handler = functools.partial(QuietHandler,directory=root)
        with ThreadingHTTPServer(("127.0.0.1",0),handler) as server:
            threading.Thread(target=server.serve_forever, daemon=True).start()
            with chrome(args.browser) as tab:
                exercise(tab,f"http://127.0.0.1:{server.server_port}")
            server.shutdown()
