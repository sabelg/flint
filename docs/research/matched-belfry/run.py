"""Build and compare the same Blender belfry in Flint and a local Three.js package."""
import argparse
import base64
import contextlib
import functools
import hashlib
import http.server
import json
import os
import statistics
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path

ROOT=Path(__file__).resolve().parents[3]
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT/'tests/e2e_creative_3d/common'))
from web_runtime_check import chrome
from prepare import prepare

class Quiet(http.server.SimpleHTTPRequestHandler):
    def log_message(self,*args): pass

def run(three, output, executable, frames):
    prepare(three,output)
    asset=output/'belfry.glb'
    trials=[]
    with http.server.ThreadingHTTPServer(('127.0.0.1',0),functools.partial(Quiet,directory=output)) as server:
        threading.Thread(target=server.serve_forever,daemon=True).start()
        for i,engine in enumerate(['flint','three','three','flint','flint','three']):
            with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp, contextlib.chdir(tmp), chrome(executable) as api:
                api.call('Emulation.setDeviceMetricsOverride',width=412,height=740,deviceScaleFactor=1,mobile=True)
                api.call('Network.enable');api.call('Network.setCacheDisabled',cacheDisabled=True)
                api.call('Page.enable');api.call('Page.addScriptToEvaluateOnNewDocument',source="window.addEventListener('flint-ready',()=>{window.benchView=flintViewer.setView;window.benchReady=performance.now()})")
                api.call('Page.navigate',url=f'http://127.0.0.1:{server.server_port}/{engine}.html?flintQuality=fixed')
                timeout=time.monotonic()+20
                while not api.evaluate('window.benchReady'):
                    if time.monotonic()>timeout:raise RuntimeError(f"{engine} did not start")
                    time.sleep(.03)
                result=api.evaluate('''new Promise(resolve=>{
                  const canvas=document.querySelector('canvas'),gaps=[],ready=window.benchReady;
                  let previous=0,step=0;
                  function frame(now){
                    if(previous)gaps.push(now-previous);previous=now;
                    const a=2*Math.PI*step/COUNT;
                    benchView([6*Math.sin(a),2.8,6*Math.cos(a)],[0,1.3,0]);
                    if(step++<COUNT){requestAnimationFrame(frame);return}
                    gaps.sort((a,b)=>a-b);
                    resolve({readyMs:ready,p50:gaps[Math.floor(gaps.length*.5)],p95:gaps[Math.ceil(gaps.length*.95)-1],
                      viewport:[canvas.width,canvas.height],triangles:canvas.flintStats?.triangles??+canvas.dataset.triangles,
                      bytes:performance.getEntriesByType('resource').concat(performance.getEntriesByType('navigation')).reduce((n,e)=>n+e.encodedBodySize,0)});
                  }requestAnimationFrame(frame);
                })'''.replace('COUNT',str(frames)))
                assert result['viewport']==[412,740] and result['triangles']>0,result
                (output/f'{engine}.png').write_bytes(base64.b64decode(api.call('Page.captureScreenshot',format='png')['data']))
                trials.append(dict(engine=engine,**result))
        server.shutdown()
    assert len({r['triangles'] for r in trials})==1,trials
    result={'device':'Workstation headless Chrome / SwiftShader','assetSHA256':hashlib.sha256(asset.read_bytes()).hexdigest(),
            'three':json.loads((three/'package.json').read_text())['version'],'chrome':subprocess.check_output([executable,'--version'],text=True).strip(),
            'frames':frames,'trials':trials,'medians':{e:{k:round(statistics.median(r[k] for r in trials if r['engine']==e),2) for k in ['readyMs','p50','p95','bytes']} for e in ['flint','three']}}
    (output/'result.json').write_text(json.dumps(result,indent=2)+'\n'); print(json.dumps(result['medians']))

if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--three',type=Path,required=True,help='Installed three@0.187.0 package directory')
    cli.add_argument('--out',type=Path,default=ROOT/'build/matched-belfry')
    cli.add_argument('--browser',default='google-chrome');cli.add_argument('--frames',type=int,default=120)
    args=cli.parse_args();run(args.three.resolve(),args.out.resolve(),args.browser,args.frames)
