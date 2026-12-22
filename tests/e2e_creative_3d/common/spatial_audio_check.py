"""Exercise Web Audio decoding, emitter positions and motor cleanup in a real browser."""
import argparse
import base64
import functools
from http.server import ThreadingHTTPServer
import json
import os
from pathlib import Path
import tempfile
import threading
import wave

from glade_scan_handoff_check import QuietHandler
from web_runtime_check import chrome


def run(browser):
    repository=Path(__file__).resolve().parents[3]
    samples=repository/'examples/art_gallery/deepsong-assets/footsteps'
    data={}
    durations=[]
    for kind in ('wood','gravel','stone','water'):
        path=samples/(kind+'.wav')
        data[kind]=base64.b64encode(path.read_bytes()).decode()
        with wave.open(str(path)) as audio:
            durations.append(audio.getnframes()/audio.getframerate())
    script=(repository/'tools/sketch_spatial_audio.js').read_text()
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as scratch:
        root=Path(scratch);os.chdir(root)
        (root/'index.html').write_text('<button>Listen</button><script type="application/json" id="flint-audio-bank">'+
            json.dumps(data)+'</script><script>'+script+"""</script><script>
            window.played=[];window.decoded=0;window.stops=0;
            const decode=AudioContext.prototype.decodeAudioData;
            AudioContext.prototype.decodeAudioData=function(...args){return decode.apply(this,args).then(buf=>{decoded++;return buf})};
            const start=AudioBufferSourceNode.prototype.start;
            AudioBufferSourceNode.prototype.start=function(...args){played.push(this.buffer.duration);return start.apply(this,args)};
            const move=PannerNode.prototype.setPosition;
            PannerNode.prototype.setPosition=function(...args){window.lastPoint=args;return move.apply(this,args)};
            const stop=OscillatorNode.prototype.stop;
            OscillatorNode.prototype.stop=function(...args){stops++;return stop.apply(this,args)};
            const sound=createFlintSpatialAudio();document.querySelector('button').onclick=sound.wake;
            </script>""")
        handler=functools.partial(QuietHandler,directory=root)
        with ThreadingHTTPServer(('127.0.0.1',0),handler) as server:
            threading.Thread(target=server.serve_forever,daemon=True).start()
            try:
                with chrome(browser) as api:
                    api.call('Page.enable')
                    api.call('Page.navigate',url=f'http://127.0.0.1:{server.server_port}')
                    api.evaluate("new Promise(r=>{const t=setInterval(()=>{if(document.querySelector('button')){clearInterval(t);r(true)}},20)})")
                    for event in ['mousePressed','mouseReleased']:
                        api.call('Input.dispatchMouseEvent',type=event,x=22,y=18,button='left',clickCount=1)
                    result=api.evaluate("""(async()=>{
                      const until=performance.now()+5000;
                      while(decoded!==4||!sound.running){if(performance.now()>until)throw Error('Could not decode: '+decoded);await new Promise(r=>setTimeout(r,25))}
                      flintAudioCamera([2,1,0],[0,0,1],[0,1,0]);
                      for(const kind of ['wood','gravel','stone','water'])sound.surface(kind,3,4);
                      const engine=sound.motor(0,1,2);engine.setPosition(3,2,9);engine.setFrequency(66);engine.stop();engine.stop();
                      sound.mute(true);sound.dispose();return [played,lastPoint,stops]
                    })()""")
            finally:server.shutdown()
        assert len(result[0])==4 and all(abs(a-b)<.002 for a,b in zip(result[0],durations)),result
        assert result[1]==[3,2,9] and result[2]==1,result
        print("Decoded four recorded surface sounds, played each sample, moved a positional motor and stopped it once.")


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--browser',default='/usr/bin/google-chrome')
    run(parser.parse_args().browser)
