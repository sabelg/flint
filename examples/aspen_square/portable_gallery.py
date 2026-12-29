"""Optional single-file, network-free edition with the four gallery views."""
from pathlib import Path
from zipfile import ZipFile
import base64
import json
import re
import sys

out = Path(sys.argv[1]).resolve()
page = (out/'AspenSquare.html').read_text()
with ZipFile(out/'netlify'/'AspenSquare-web.zip') as web:
    gallery = web.read('suites/index.html').decode()
    # Defer assigning src until the gallery script has selected the preview.
    gallery = re.sub(r' src="/room-[^"]+"', '', gallery)
    def embed(match):
        path = match[1]
        mime = 'svg+xml' if path.endswith('.svg') else 'webp'
        return '"data:image/'+mime+';base64,'+base64.b64encode(web.read(path)).decode()+'"'
    gallery, count = re.subn(r'"/((?:room|plan|bed|deck)-[0-9]+\.[a-f0-9]+\.(?:webp|svg))"',embed,gallery)
    assert count == 400
gallery = gallery.replace("history.replaceState(null,'',location.pathname+location.search+hash);", "currentMode=hash;")
gallery = gallery.replace('location.hash','currentMode').replace('const tabs=',"let currentMode='';const tabs=")
gallery = gallery.replace('</script>', '''
document.addEventListener('click',event=>{
 const a=event.target.closest('a');if(!a)return;
 event.preventDefault();
 if(!a.dataset.room)parent.hotel.go(0);
 else {
   const n=Number(a.dataset.room);
   parent.hotel.visit(n,currentMode==='#plans',Number(currentMode==='#bedrooms'),Number(currentMode==='#balconies'));
 }
 parent.document.getElementById('allRooms').close();
});
document.addEventListener('keydown',e=>{if(e.key==='Escape')parent.document.getElementById('allRooms').close()});
</script>''')
gallery = json.dumps(gallery,ensure_ascii=False).replace('<',r'\u003c')
page = page.replace('<div id="suiteInfo"', '<button id="browse">Browse all 100 suites ↗</button><div id="suiteInfo"')
page = page.replace('</style>', '''
#browse {width:100%;margin:0 0 11px}
#allRooms{background:#f7f5ee;border:0;padding:0;width:min(1540px,100vw);max-width:100vw;height:96dvh;max-height:100dvh;overflow:hidden}
#allRooms iframe{width:100%;height:100%;border:0}
@media(max-width:650px){#allRooms{border-radius:0;height:100dvh}}
</style>''')
page = page.replace('<dialog id="help">','<dialog id="allRooms"><iframe id="offlineDirectory" title="All suites, bedrooms, balconies and plans"></iframe></dialog><dialog id="help">')
page = page.replace('function tick(t){',"""$('browse').onclick=()=>{
 const frame=$('offlineDirectory');
 if(!frame.hasAttribute('srcdoc'))frame.srcdoc="""+gallery+""";
 show('allRooms');
};
function tick(t){
 if($('allRooms').open){last=t;requestAnimationFrame(tick);return}
""")
(out/'AspenSquare-Explore.html').write_text(page)
