"""Exercise unreliable assets, canceled model picks, stable hints and real quest solves."""
import argparse
import json
import os
from pathlib import Path
import tempfile
from urllib.parse import urljoin
from gallery_creator_check import cube, wait
from gallery_layouts_check import click, open_page, chrome


def run(api, base, source):
    studio = urljoin(base, 'asset-studio.html')
    glade = urljoin(base, 'maroon-glade.html')
    open_page(api, studio)
    wait(api, "!document.querySelector('#asset-studio .add').disabled")
    # Two distinct files, sharing the same small test geometry.
    blob = json.dumps(list(source.read_bytes()))
    ids = api.evaluate("""(async()=>{
      const {saveAsset}=await import('./scan/asset-shelf.mjs');
      const bytes=new Uint8Array(""" + blob + """);
      const a=await saveAsset(new File([bytes],'A.glb'));
      new DataView(bytes.buffer).setFloat32(bytes.byteLength-4,.19,true);
      const b=await saveAsset(new File([bytes],'B.glb'));
      return [a.id,b.id];
    })()""")
    def replace_file(id, expression):
        api.evaluate("""new Promise((resolve,reject)=>{
          const request=indexedDB.open('flint-asset-shelf');
          request.onsuccess=()=>{
            const db=request.result,tx=db.transaction('files','readwrite'),files=tx.objectStore('files');
            files.put("""+expression+','+json.dumps(id)+""");
            tx.oncomplete=()=>{db.close();resolve(true)};tx.onabort=()=>reject(tx.error);
          };
        })""")
    placements = [dict(id=id, scale=i+1, x=i, z=0, yaw=0, clip='') for i, id in enumerate([ids[0],ids[1],ids[0]])]
    key = 'flint-asset-studio-v1'
    api.evaluate(f"localStorage.setItem('{key}',{json.dumps(json.dumps(placements))})")
    replace_file(ids[1], "new File(['damaged'],'B.glb')")
    api.call('Page.reload')
    wait(api, "document.querySelector('.objects')?.length===3 && !document.querySelector('.add').disabled")
    assert api.evaluate("document.querySelector('.objects').options[1].text.includes('unavailable')")
    assert api.evaluate("document.querySelector('.scale').valueAsNumber===3")
    api.evaluate("""document.querySelector('.objects').selectedIndex=0;
      document.querySelector('.objects').dispatchEvent(new Event('change'));
      document.querySelector('.scale').value=4;document.querySelector('.scale').dispatchEvent(new Event('change'))""")
    placements[0]['scale']=4
    assert json.loads(api.evaluate(f"localStorage.getItem('{key}')"))==placements
    # Restore the exact original geometry for B.
    replace_file(ids[1], "(()=>{const b=new Uint8Array("+blob+");new DataView(b.buffer).setFloat32(b.length-4,.19,true);return new File([b],'B.glb')})()")
    api.call('Page.reload')
    wait(api, "document.querySelector('.objects')?.length===3 && !document.querySelector('.add').disabled")
    assert api.evaluate("Array.from(document.querySelector('.objects').options,v=>v.text)")==['A.glb','B.glb','A.glb']

    open_page(api,glade)
    click(api,'.library')
    wait(api,"document.querySelector('.flint-library .asset')")
    click(api,'.flint-library .asset')
    wait(api,"document.querySelector('.model-status').textContent==='A.glb'")
    for cancel in ('close','escape'):
        click(api,'.remix');wait(api,"document.querySelector('#quest-editor').open")
        click(api,'.choose-shelf');wait(api,"document.querySelectorAll('.flint-library .asset').length===2")
        api.evaluate("document.querySelectorAll('.flint-library .asset')[1].click()")
        wait(api,"document.querySelector('.quest-message').textContent==='B.glb'")
        if cancel=='close':
            click(api,'#quest-editor .close')
        else:
            for kind in ('keyDown','keyUp'):
                api.call('Input.dispatchKeyEvent',type=kind,key='Escape',code='Escape',windowsVirtualKeyCode=27)
        wait(api,"!document.querySelector('#quest-editor').open")
        click(api,'.remix');wait(api,"document.querySelector('#quest-editor').open")
        assert api.evaluate("document.querySelector('.quest-message').textContent")=='A.glb'
        if cancel=='close':
            click(api,'.save');wait(api,"!document.querySelector('#quest-editor').open")
            assert api.evaluate("document.querySelector('.model-status').textContent")=='A.glb'
        else:
            click(api,'.share');wait(api,"!document.querySelector('.share-url').hidden")
            recipe=api.evaluate("""(async()=>{
              const {fetchQuest}=await import('./scan/quest-link.mjs');
              const r=await fetchQuest(new URL(document.querySelector('.share-url').value));return r.file.name;
            })()""")
            assert recipe=='A.glb',recipe

    open_page(api,glade+'?make=1&flintReleaseRoute')
    wait(api,"document.querySelector('#quest-editor').open")
    click(api,'.time-trial');click(api,'.save')
    wait(api,"!document.querySelector('#quest-editor').open")
    click(api,'.remix');wait(api,"document.querySelector('#quest-editor').open")
    click(api,'.share');wait(api,"!document.querySelector('.share-url').hidden")
    trial="JSON.parse(sessionStorage.getItem('flint-creator-trial-v1'))"
    assert api.evaluate(f"!!{trial}.launched && !!{trial}.link && !{trial}.solved && !{trial}.sent")
    click(api,'#quest-editor .close')
    # Move via the same controls as the release route. Stop inside bell range to
    # check the accessible hint before ringing it.
    api.evaluate("""(async()=>{
      const {followRoute}=await import('./scan/glade-release-route.mjs');
      const c=Array.from(document.querySelectorAll('canvas')).find(c=>c.flintRoutePlayer);
      const route=followRoute(c,false,()=>{});
      function tick(){
        if(document.querySelector('.hint').textContent==='Bell rope within reach'){
          c.flintRoutePlayer.move(0,0);return;
        }
        route.step();requestAnimationFrame(tick);
      }tick();
    })()""")
    wait(api,"document.querySelector('.hint').textContent==='Bell rope within reach'")
    api.evaluate("""window.hintWrites=0;window.hintObserver=new MutationObserver(rs=>hintWrites+=rs.length);
      hintObserver.observe(document.querySelector('.hint'),{childList:true,characterData:true,subtree:true})""")
    api.evaluate("new Promise(r=>setTimeout(r,2000))")
    assert api.evaluate("hintWrites")==0
    click(api,'.use')
    wait(api,f"!!{trial}.solved")
    assert api.evaluate("hintWrites")==1
    click(api,'.remix');wait(api,"document.querySelector('#quest-editor').open")
    click(api,'.sent')
    summary=json.loads(api.evaluate("document.querySelector('.trial-result').textContent"))
    assert all(summary[k] for k in ('launched','solved','createdLink','sent')),summary
    print('Passed A/B/C layout recovery, Close/Escape model selection, stable bell hint and independent launch/solve/link/send milestones.')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('url');p.add_argument('--browser',default='/usr/bin/google-chrome')
    args=p.parse_args()
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
        os.chdir(tmp);source=Path(tmp)/'cube.glb';cube(source)
        with chrome(args.browser,hardware=True) as api:run(api,args.url.rstrip('/')+'/',source)
