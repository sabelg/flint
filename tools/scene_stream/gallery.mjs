// One dedicated preview context at a time. Navigation, screen-reader text
// and the original thumbnails continue to work without WebGL or JavaScript.
import {mountScene} from './viewer.mjs';
const folder=new URL('.',import.meta.url);
const reduced=matchMedia('(prefers-reduced-motion: reduce)');
const touch=matchMedia('(pointer: coarse)');
const canvas=document.createElement('canvas');
canvas.setAttribute('aria-hidden','true');
canvas.style.cssText='position:absolute;inset:0;width:100%;height:100%;pointer-events:none';
let active,controller,timer,animation;
function stop(){
  clearTimeout(timer);cancelAnimationFrame(animation);
  controller?.abort();canvas.remove();active=null;
}
function start(figure,file){
  if(active===figure||document.hidden||reduced.matches)return;
  stop();active=figure;
  controller=new AbortController();
  const {signal}=controller;
  timer=setTimeout(async()=>{
    try{
      figure.style.position='relative';
      canvas.style.visibility='hidden';
      figure.append(canvas);
      const player=await mountScene(canvas,new URL(file+'.scene.json.deflate',folder),{
        signal,pixelRatio:Math.min(1.5,devicePixelRatio),pixelError:3,
        onFrame(frame,stats){
          if(signal.aborted)return;
          if(frame.visible)canvas.style.visibility='visible';
          canvas.dataset.scene=file;
          canvas.dataset.gpuBytes=stats.totalGpuBytes;
        },
      });
      if(signal.aborted)return;
      const {right,forward,eye,distance}=player.view;
      const begin=performance.now();
      let last=-Infinity;
      function tick(now){
        if(signal.aborted)return;
        if(now-last>=40){
          const a=.12*Math.sin((now-begin)*.0006),c=Math.cos(a),s=Math.sin(a);
          const f=forward.map((v,i)=>v*c+right[i]*s);
          player.setView({forward:f,right:right.map((v,i)=>v*c-forward[i]*s),
            eye:eye.map((x,i)=>x+(forward[i]-f[i])*(distance||1))});
          player.setTime((now-begin)*.001);
          last=now;
        }
        animation=requestAnimationFrame(tick);
      }
      animation=requestAnimationFrame(tick);
    }catch(e){
      if(!signal.aborted){stop();console.warn('Preview unavailable',file,e.message);}
    }
  },180);
}
async function install(){
  if(navigator.connection?.saveData||new URLSearchParams(location.search).get('stream')==='off')return;
  const response=await fetch(new URL('index.json',folder));
  if(!response.ok)return;
  const files=new Set(await response.json()),targets=new Map();
  let scroll;
  function nearest(){
    if(!touch.matches)return;
    let best=null,gap=Infinity;
    for(const figure of targets.keys()){
      const box=figure.getBoundingClientRect(),d=Math.abs((box.top+box.bottom-innerHeight)*.5);
      if(box.top>=0&&box.bottom<=innerHeight&&d<gap){best=figure;gap=d;}
    }
    if(best)start(best,targets.get(best));else stop();
  }
  for(const link of document.querySelectorAll('article a[href]')){
    const file=link.getAttribute('href'),figure=link.querySelector('figure');
    if(!figure||!files.has(file))continue;
    targets.set(figure,file);
    for(const event of ['pointerenter','focus'])link.addEventListener(event,()=>start(figure,file));
    for(const event of ['pointerleave','blur'])link.addEventListener(event,()=>{if(active===figure)stop();});
  }
  addEventListener('scroll',()=>{clearTimeout(scroll);scroll=setTimeout(nearest,100);},{passive:true});
  document.addEventListener('visibilitychange',()=>document.hidden?stop():nearest());
  reduced.addEventListener('change',()=>reduced.matches?stop():nearest());
  addEventListener('pagehide',stop);
  nearest();
}
install().catch(error=>console.warn('Gallery previews unavailable',error.message));
