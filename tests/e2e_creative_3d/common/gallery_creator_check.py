"""Create a playable sample quest, then reuse a measured asset in three independent scenes."""
import argparse
import os
import struct
import json
import tempfile
from pathlib import Path
from urllib.parse import urljoin
from gallery_layouts_check import open_page, wait as until, click, chrome


def wait(api, expression):
    return until(api, "Boolean("+expression+")")


def cube(path):
    points = [(.2 if n & 1 else -.2, .2 if n & 2 else -.2, .2 if n & 4 else -.2) for n in range(8)]
    order = (0,2,3,0,3,1,4,5,7,4,7,6,0,1,5,0,5,4,2,6,7,2,7,3,0,4,6,0,6,2,1,3,7,1,7,5)
    binary = b''.join(struct.pack('<3f', *points[i]) for i in order)
    doc = {'asset':{'version':'2.0'},'scene':0,'scenes':[{'nodes':[0]}],'nodes':[{'mesh':0,'extras':{'flintGrip':[0,.1,0]}}],
           'meshes':[{'primitives':[{'attributes':{'POSITION':0}}]}],'buffers':[{'byteLength':len(binary)}],
           'bufferViews':[{'buffer':0,'byteLength':len(binary)}],'accessors':[{'bufferView':0,'componentType':5126,'count':len(order),'type':'VEC3','min':[-.2]*3,'max':[.2]*3}]}
    raw=json.dumps(doc).encode();raw+=b' '*(-len(raw)%4)
    path.write_bytes(struct.pack('<4sII',b'glTF',2,28+len(raw)+len(binary))+struct.pack('<I4s',len(raw),b'JSON')+raw+struct.pack('<I4s',len(binary),b'BIN\x00')+binary)


def navigate(api,url,condition):
    api.call('Page.navigate',url=url)
    wait(api,condition)


def shelf(api,button):
    click(api,button)
    wait(api,"document.querySelector('.flint-library .asset')")
    click(api,'.flint-library .asset')


def create(api,base):
    navigate(api,base,"document.querySelector('a[href*=\"?make=1\"]')")
    click(api,'a[href*="?make=1"]')
    wait(api,"document.querySelector('#quest-editor')?.open")
    assert api.evaluate("document.querySelector('#quest-weight').value")== 'trail'
    click(api,'.time-trial')
    click(api,'.scan-rock')
    wait(api,"document.querySelector('#quest-scanner')?.open && document.querySelector('#quest-scanner iframe').contentDocument?.querySelector('#sample')")
    inner="document.querySelector('#quest-scanner iframe').contentDocument"
    wait(api,inner+".querySelector('#sample')?.onclick && !"+inner+".querySelector('#sample').disabled")
    api.evaluate(inner+".querySelector('#sample').click()")
    wait(api,inner+".querySelector('#download').href.startsWith('blob:') && !"+inner+".querySelector('#openGlade').disabled")
    api.evaluate(inner+".querySelector('#openGlade').click()")
    wait(api,"!document.querySelector('#quest-scanner').open && document.querySelector('#quest-weight').value==='model'")
    api.evaluate("document.querySelector('#quest-weight').value='trail';document.querySelector('#quest-weight').dispatchEvent(new Event('change'))")
    api.evaluate("document.querySelector('#quest-bell').value='left'")
    click(api,'.save')
    wait(api,"location.search.includes('quest=mine') && !document.querySelector('#quest-editor').open")
    click(api,'.remix');click(api,'.share')
    wait(api,"!document.querySelector('.share-url').hidden")
    # A generated link and a user-confirmed send are distinct milestones.
    assert api.evaluate("!document.querySelector('.sent').hidden && !document.querySelector('.trial-result').textContent")
    return api.evaluate("document.querySelector('.share-url').value")


def reuse(api,base,path):
    open_page(api,urljoin(base,'asset-studio.html'))
    wait(api,"!document.querySelector('#asset-studio .add').disabled");click(api,'#asset-studio .add')
    wait(api,"document.querySelector('.flint-library input')")
    doc=api.call('DOM.getDocument')['root']['nodeId']
    node=api.call('DOM.querySelector',nodeId=doc,selector='.flint-library input')['nodeId']
    api.call('DOM.setFileInputFiles',nodeId=node,files=[str(path)])
    wait(api,"document.querySelector('.flint-library .asset')?.textContent.includes('40 × 40 × 40 cm')")
    assert 'Grip 0 × 10 × 0 cm' in api.evaluate("document.querySelector('.flint-library .asset').textContent")
    click(api,'.flint-library .asset')
    wait(api,"document.querySelector('#asset-studio output').textContent==='40 × 40 × 40 cm'")
    api.evaluate("document.querySelector('.scale').value=2;document.querySelector('.scale').dispatchEvent(new Event('change'))")
    shelf(api,'#asset-studio .add')
    wait(api,"document.querySelector('.objects').length===2")
    api.evaluate("document.querySelector('.objects').selectedIndex=0;document.querySelector('.objects').dispatchEvent(new Event('change'))")
    assert api.evaluate("document.querySelector('.scale').valueAsNumber") == 2
    open_page(api,urljoin(base,'sunset-farm.html'))
    shelf(api,'#farm-shelf');wait(api,"document.querySelector('#scan-size').textContent.startsWith('0.400 × 0.400 × 0.400')")
    open_page(api,urljoin(base,'maroon-glade.html'))
    shelf(api,'.library');wait(api,"Math.abs(document.querySelector('.size').valueAsNumber-.4)<1e-5")
    open_page(api,urljoin(base,'asset-studio.html'))
    wait(api,"document.querySelector('.objects')?.length===2")
    assert api.evaluate("document.querySelector('.scale').valueAsNumber")==1


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('url');parser.add_argument('--browser',default='/usr/bin/google-chrome');parser.add_argument('--shelf-only',action='store_true')
    args=parser.parse_args();base=args.url.rstrip('/')+'/'
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
        os.chdir(tmp);path=Path(tmp)/'Measured cube.glb';cube(path)
        with chrome(args.browser,hardware=True) as api:
            if not args.shelf_only: link=create(api,base)
            reuse(api,base,path)
        if not args.shelf_only:
            with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as recipient:
                os.chdir(recipient)
                with chrome(args.browser,hardware=True) as api:
                    # Make the first edit compete with the shared recipe's network round trip.
                    api.call('Page.addScriptToEvaluateOnNewDocument',source="""
                      const fetchOriginal=window.fetch.bind(window);
                      window.fetch=async(...args)=>{
                        if(String(args[0]).startsWith('/api/quests/'))await new Promise(r=>setTimeout(r,1200));
                        return fetchOriginal(...args);
                      };
                    """)
                    open_page(api,link);wait(api,"document.querySelector('#glade')?.dataset.ready==='yes'")
                    click(api,'.remix');wait(api,"document.querySelector('#quest-bell').value==='left'")
    print('Passed creator gallery checks and independent 40 cm asset copies in studio, farm and Glade.')
