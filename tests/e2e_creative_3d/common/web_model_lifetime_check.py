"""Exercise 30 real rig/texture import cycles and a progressive static mesh in Chromium."""
import argparse
import contextlib
import functools
import http.server
import os
import tempfile
import threading
import time
from pathlib import Path

from web_runtime_check import chrome

ROOT=Path(__file__).resolve().parents[3]

class Quiet(http.server.SimpleHTTPRequestHandler):
    def log_message(self,*args): pass

def check(page,browser,compressed=None):
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
        root=Path(tmp);(root/'game.html').symlink_to(page)
        for folder in page.parent.glob('*.assets'):(root/folder.name).symlink_to(folder)
        (root/'actor.glb').symlink_to(ROOT/'examples/sketches/maroon_glade/maroon.glb')
        (root/'tower.glb').symlink_to(ROOT/'examples/sketches/maroon_glade/crossing/belfry.glb')
        if compressed:(root/'tower.meshopt.glb').symlink_to(compressed)
        with contextlib.chdir(root),http.server.ThreadingHTTPServer(('127.0.0.1',0),functools.partial(Quiet,directory=root)) as server:
            threading.Thread(target=server.serve_forever,daemon=True).start()
            with chrome(browser) as api:
                api.call('Page.enable')
                api.call('Page.addScriptToEvaluateOnNewDocument',source="""
                  window.live={Buffer:0,Texture:0,VertexArray:0};
                  for(const name of Object.keys(live))for(const [prefix,step] of [['create',1],['delete',-1]]){
                    const key=prefix+name,proto=WebGL2RenderingContext.prototype,fn=proto[key];
                    proto[key]=function(...args){const result=fn.apply(this,args);if(step>0?result:args[0])live[name]+=step;return result};
                  }""")
                api.call('Page.navigate',url=f'http://127.0.0.1:{server.server_port}/game.html?flintProbe&flintQuality=fixed')
                for _ in range(200):
                    if api.evaluate('!!window.flintViewer'):break
                    time.sleep(.05)
                api.evaluate("""(async()=>{
                  window.actor=await (await fetch('actor.glb')).arrayBuffer();
                  window.tower=await (await fetch('tower.glb')).arrayBuffer();
                  window.frame=()=>new Promise(r=>requestAnimationFrame(r));
                  window.state=()=>JSON.stringify({...flintViewer.resources(),...live});
                  window.cycle=async()=>{
                    const model=await flintViewer.loadModel(actor,{fitSize:1});
                    model.play(model.clips[0]);await frame();
                    if(flintViewer.resources().playingModels!==1)throw Error('Actor clock is missing');
                    model.remove();model.remove();await frame();
                  };
                  await cycle();window.baseline=state();
                })()""")
                for _ in range(30):
                    assert api.evaluate('cycle().then(()=>state()===baseline)'),api.evaluate('[baseline,state()]')
                sizes=api.evaluate("""(async()=>{
                  const model=await flintViewer.loadModel(tower,{progressiveTextures:true,fitSize:2});
                  const low=flintViewer.resources().editableTriangles,handle=model.handles[0];
                  model.setPosition(2,0,1);await model.detailReady;
                  const high=flintViewer.resources().editableTriangles;
                  if(!(low>0 && low<high && flintViewer.find(model.name)===handle))throw Error('Unstable preview '+[low,high]);
                  model.remove();await frame();
                  if(state()!==baseline)throw Error('LOD resource leak '+state());
                  const early=await flintViewer.loadModel(tower,{progressiveTextures:true});early.remove();
                  await early.detailReady;await frame();if(state()!==baseline)throw Error('Cancelled preview leak');
                  return [low,high];
                })()""")
                if compressed:
                    comparison=api.evaluate("""(async()=>{
                      const bytes=await (await fetch('tower.meshopt.glb')).arrayBuffer();
                      flintViewer.setView([20,1,4],[20,0,0]);const c=document.querySelector('canvas');
                      const snapshot=()=>new Promise(resolve=>c.addEventListener('flint-rendered',()=>resolve(c.toDataURL()),{once:true}));
                      const empty=await snapshot(),times={};let expected;
                      for(const [name,data] of [['original',tower],['meshopt',bytes]]){
                        const elapsed=[];
                        for(let i=0;i<5;i++){
                          const t=performance.now(),m=await flintViewer.loadModel(data,{fitSize:2,position:[20,0,0]});
                          elapsed.push(performance.now()-t);
                          const pixels=await snapshot();
                          if(pixels===empty || (expected && expected!==pixels))throw Error('Compressed reference pixels differ');
                          expected=pixels;m.remove();
                        }
                        times[name]=elapsed.sort((a,b)=>a-b)[2];
                      }
                      return times;
                    })()""")
                    print("Lossless original and meshopt frame matched; median browser parse/upload (ms)",comparison)
                api.evaluate("""(()=>{const c=document.querySelector('canvas'),g=c.getContext('webgl2'),ext=g.getExtension('WEBGL_lose_context');
                  c.addEventListener('webglcontextlost',()=>setTimeout(()=>ext.restoreContext(),120),{once:true});
                  window.restored=false;c.addEventListener('webglcontextrestored',()=>{window.restored=true},{once:true});ext.loseContext()})()""")
                for _ in range(120):
                    if api.evaluate('window.restored'):break
                    time.sleep(.05)
                assert api.evaluate("restored && !document.querySelector('canvas').getContext('webgl2').isContextLost()")
                api.evaluate("cycle()")
                print(f'30 animated model cycles returned all mesh, texture, vertex array, buffer and player counts to baseline; preview {sizes[0]}→{sizes[1]} triangles preserved its handle; context restored.')
            server.shutdown()

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('page',type=Path);p.add_argument('--browser',default='google-chrome');p.add_argument('--compressed',type=Path)
    a=p.parse_args();check(a.page.resolve(),a.browser,a.compressed.resolve() if a.compressed else None)
