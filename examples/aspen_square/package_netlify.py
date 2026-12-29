"""Split the verified portable edition for same-origin web delivery."""
from pathlib import Path
from html import escape
from plans import export
import json
import base64, hashlib, re, gzip, zipfile
import sys, subprocess
here=Path(sys.argv[1]).resolve()/'netlify'
here.mkdir(parents=True,exist_ok=True)
site=here/'site'
site.mkdir(exist_ok=True)
page=(here.parent/'AspenSquare.html').read_text()
files={}
def asset(name, ext, data):
    url=f'{name}.{hashlib.sha256(data).hexdigest()[:12]}.{ext}'
    files[url]=data
    return url
def image(match):
    kind,encoded=match.groups()
    return asset('image',kind,base64.b64decode(encoded, validate=True))
page,n=re.subn(r'data:image/(webp|png);base64,([a-zA-Z0-9+/=]{500,})',image,page)
assert n==6
def material(match):
    return '"'+asset('map','webp',base64.b64decode(match[1],validate=True))+'"'
page,n=re.subn(r'"(UklGR[a-zA-Z0-9+/=]{1024,})"',material,page)
assert n==40
page=page.replace("im.src='data:image/webp;base64,'+data;", "im.src=data;")
sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'tools'))
from pack_scene import instance_spans
from room_delivery import stream_html
page,mesh,geo,catalog=stream_html(page,here.parent/'aspen.bin',asset,instance_spans(here.parent/'aspen.bin'))
assert len(catalog)==100
assert "bytes('geometry')" not in page and "im.src=data;" in page
page=page.replace('</title>',f'''</title>
<link rel="icon" href="data:,">
<link rel="preload" href="{mesh}" as="fetch" crossorigin>
<meta name="description" content="Walk through an independent 3D reconstruction of Aspen Square in Flint v37. Explore the courtyard, lobby and suites in summer or winter.">''')
# Keep view navigation and elevator actions above Netlify's public badge.
page=page.replace('</style>', '''
footer nav{position:absolute;right:max(24px,env(safe-area-inset-right));bottom:calc(68px + env(safe-area-inset-bottom))}
@media(pointer:fine) and (min-width:860px){footer nav{position:static;margin-right:166px}}
@media(pointer:coarse),(max-width:720px){
 #hud{padding-left:max(16px,env(safe-area-inset-left));padding-right:max(16px,env(safe-area-inset-right))}
 footer nav,#context{right:max(16px,env(safe-area-inset-right))}
 #context{bottom:calc(126px + env(safe-area-inset-bottom))}
 footer>div{max-width:calc(100vw - 205px)}
 #place{overflow-wrap:anywhere}
}
@media(max-width:370px){header h1{font-size:18px}header small{font-size:7px;letter-spacing:1px}#place{font-size:16px}}
</style>''')
# Only engine-rendered thumbnails are published. Full-size QA captures stay local.
report=json.loads((here.parent/'suite-review.json').read_text())
rooms=report['rooms']
assert report['frames']==100 and not report['issues'] and not report['errors']
assert len({r['n'] for r in rooms})==len({r['key'] for r in rooms})==100
bedrooms=json.loads((here.parent/'bedrooms.json').read_text())
assert not bedrooms['errors'] and len(bedrooms['entries'])==258
assert len({(b['mobile'],b['id'],b['k']) for b in bedrooms['entries'] if b['valid']})==258
export(here.parent)
decks=json.loads((here.parent/'decks.json').read_text())
assert len(decks['views'])==420 and not decks['errors']
assert len({(r['n'],r['d'],r['mobile'],r['summer']) for r in decks['views'] if r['valid']})==420
subprocess.run(['node',str(Path(__file__).with_name('web_thumbnails.cjs')),str(here.parent)],check=True)
cards=[]
for idx,room in enumerate(rooms):
    n=room['n']
    name=escape(room['name'])
    kind=escape(room['kind'])
    house='Cooper' if n>=200 else 'Durant'
    floor=room['floor']
    thumb=asset(f'room-{n}','webp',(here/'thumbs'/f'suites-{n}.webp').read_bytes())
    bed=asset(f'bed-{n}','webp',(here/'thumbs'/f'bedrooms-{n}-1.webp').read_bytes())
    deck=asset(f'deck-{n}','webp',(here/'thumbs'/f'decks-{n}.webp').read_bytes())
    plan=asset(f'plan-{n}','svg',(here.parent/'plans'/f'{n}.svg').read_bytes())
    loading='lazy' if idx>=3 else 'eager'
    cards.append(f'''<a href="/?room={n}&amp;day" data-house="{house}" data-room="{n}">
    <figure><div class="photo"><img width="432" height="270" loading="{loading}" decoding="async" src="/{thumb}" data-primary="/{thumb}" data-bed="/{bed}" data-deck="/{deck}" data-plan="/{plan}" alt=""></div>
    <figcaption><div class="caption"><div><span>{n}</span> {name}</div></div>
    <div class="info">{kind} &nbsp; · &nbsp; {house} &nbsp; / &nbsp; Floor {floor}</div></figcaption></figure></a>''')
gallery=Path(__file__).with_name('gallery.html').read_text().replace('@@SUITES@@','\n'.join(cards))
files['suites/index.html']=gallery.encode()
page=page.replace('<div id="suiteInfo"', '<a id="gallery" href="/suites/">Browse all 100 suites ↗</a><div id="suiteInfo"')
page=page.replace('</style>','''#gallery{color:#ebd3a7;text-underline-offset:4px;font-size:13px;display:inline-block;padding:9px 0 13px}
#gallery:hover{color:white}
</style>''')
files['index.html']=page.encode()
files['walking-test.html']=Path(__file__).with_name('walking-test.html').read_bytes()
files['_headers']=b'/*\n  X-Content-Type-Options: nosniff\n  Referrer-Policy: strict-origin-when-cross-origin\n  X-Robots-Tag: noindex\n'
with zipfile.ZipFile(here/'AspenSquare-web.zip','w',zipfile.ZIP_DEFLATED,compresslevel=6) as z:
    for name,data in files.items():
        (site/name).parent.mkdir(parents=True,exist_ok=True)
        (site/name).write_bytes(data)
        z.writestr(name,data)
with zipfile.ZipFile(here/'AspenSquare-web.zip') as z:
    assert set(z.namelist())==set(files) and z.testzip() is None
print(len(files),len(page),'HTML bytes',len(geo),'geometry bytes',sum(map(len,files.values())),'total')
