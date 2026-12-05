"""Restore a damaged eight-photo draft, review its flagged mask, and repair it in the scanner."""
import argparse
import contextlib
from pathlib import Path
import subprocess
import tempfile
from gallery_phone_check import wait
from web_runtime_check import chrome

ROOT=Path(__file__).resolve().parents[3]

def check(api,base):
    masks=subprocess.check_output(['node','--input-type=module','-e',"""
      import {makeView} from './tests/e2e_creative_3d/common/scanner_figure_fixture.mjs';
      console.log(JSON.stringify(Array.from({length:8},(_,i)=>{
        const {w,h,mask}=makeView(i);
        return {w,h,mask:Buffer.from(mask).toString('base64')};
      })));
    """],cwd=ROOT,text=True)
    api.call('Page.enable');api.call('Page.navigate',url=base.rstrip('/')+'/scanner.html')
    run=api.evaluate
    wait(api,"document.querySelector('#sample')?.onclick && !document.querySelector('#sample').disabled")
    run("""window.seed=async frames=>{
      const {openScanDatabase}=await import('./scan/scan-transfer.mjs'),db=await openScanDatabase();
      const rows=await Promise.all(frames.map(async({w,h,mask},index)=>{
        const pixels=Uint8Array.from(atob(mask),v=>v.charCodeAt(0));
        const c=document.createElement('canvas');c.width=w;c.height=h;
        const ctx=c.getContext('2d'),im=ctx.createImageData(w,h);
        for(let i=0;i<pixels.length;i++)im.data.set(pixels[i]?[76,81,95,255]:[225,227,220,255],i*4);
        ctx.putImageData(im,0,0);
        if(!index)for(let y=132;y<h;y++)pixels.fill(0,y*w,y*w+60);
        return {png:await new Promise(r=>c.toBlob(r)),mask:pixels,pending:false};
      }));
      const tx=db.transaction('session','readwrite'),s=tx.objectStore('session');
      s.clear();rows.forEach((r,i)=>s.put(r,i));s.put({mode:'person',height:172,viewCount:8},'settings');
      await new Promise((resolve,reject)=>{tx.oncomplete=resolve;tx.onabort=()=>reject(tx.error)});db.close();
    }""")
    run('seed('+masks+')')
    api.call('Page.reload')
    wait(api,"document.querySelector('#status')?.textContent.includes('restored')")
    run("document.querySelector('#build').click()")
    wait(api,"document.querySelector('#status').textContent.includes('amber area')")
    assert run("document.querySelector('#stageTag').textContent==='0°' && !document.querySelector('#acceptMismatch').disabled")
    run("document.querySelector('#acceptMismatch').click()")
    wait(api,"document.querySelector('#download').href.startsWith('blob:')")
    api.call('Page.reload')
    wait(api,"document.querySelector('#status')?.textContent.includes('restored')")
    run("document.querySelector('#build').click()")
    wait(api,"document.querySelector('#status').textContent.includes('amber area')")
    run("document.querySelector('#resegment').click();document.querySelector('#save').click()")
    wait(api,"document.querySelector('#status').textContent.includes('views are ready')")
    run("document.querySelector('#build').click()")
    wait(api,"document.querySelector('#download').href.startsWith('blob:')")
    assert run("""(async()=>{
      const {readScan}=await import('./scan/acting-asset.mjs');
      const {points}=readScan(await (await fetch(document.querySelector('#download').href)).arrayBuffer());
      let left=false,right=false;
      for(let i=0;i<points.length;i+=3)if(points[i+1]>.17&&points[i+1]<.24){
        left||=points[i]<-.04;right||=points[i]>.04;
      }
      return left&&right;
    })()""")
    print('Damaged front view identified, outline repaired in browser, two separate ankle regions exported.')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('url');p.add_argument('--browser',default='/usr/bin/google-chrome');args=p.parse_args()
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp,contextlib.chdir(tmp),chrome(args.browser) as api:
        check(api,args.url)
