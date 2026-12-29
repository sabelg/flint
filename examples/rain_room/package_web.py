"""Bundle the compiled geometry with Flint's local browser host. No CDN requests."""
import base64
import json
import sys
from pathlib import Path
here=Path(__file__).resolve().parent
out=Path(sys.argv[1])
html=(here/'index.html').read_text()
for key,path in dict(UI='ui.html',VERT='scene.vert',FRAG='scene.frag',POST='post.frag',PLAYER='player.js',
                     CONTROLS='controls.js',STEREO='stereo.html',RECORDS='records.js',
                     ACOUSTICS='acoustics.js',WINDOW='window.js',WIND='wind.js',DEVICES='devices.js',THUNDER='thunder.js',STORM='storm.js',WALK='../../tools/sketch_walk.js').items():
    html=html.replace('@@'+key+'@@',(here/path).read_text())
html=html.replace('@@BIN@@',base64.b64encode((out/'rain.bin').read_bytes()).decode())
html=html.replace("@@WASM@@", base64.b64encode((out/"walk.wasm").read_bytes()).decode())
html=html.replace("@@PREVIEWS@@",json.dumps([base64.b64encode(x.read_bytes()).decode() for x in sorted((out/"thumbs").glob("*.jpg"))]))
def bundle(desktop):
    page=html.replace('@@PC_PANEL@@',(here/'pc.html').read_text() if desktop else '')
    page=page.replace('@@PC_CONTROLS@@',(here/'pc.js').read_text() if desktop else '')
    if desktop:
        page=page.replace('<title>Rain Room — Flint</title>','<title>Rain Room — Flint PC</title>')
    assert '@@' not in page
    return page

(out/'RainRoom.html').write_text(bundle(False))
(out/'RainRoomPC.html').write_text(bundle(True))
