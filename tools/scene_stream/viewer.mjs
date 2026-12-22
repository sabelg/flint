// Optional event-driven viewer for a dedicated canvas. The lower-level
// createRenderer API also works inside an application's own frame loop.
import {loadScene} from './scene.mjs';
import {createRenderer} from './renderer.mjs';

export async function mountScene(canvas,url,options={}){
  const controller=new AbortController();
  const signal=options.signal?AbortSignal.any([controller.signal,options.signal]):controller.signal;
  const gl=canvas.getContext('webgl2',{alpha:false,antialias:false});
  if(!gl)throw Error('WebGL2 unavailable');
  const mobile=matchMedia('(pointer:coarse)').matches;
  const scene=await loadScene(url,{cacheBytes:mobile?4*1024*1024:16*1024*1024,...options,signal});
  signal.throwIfAborted();
  const {clip,...initial}=scene.view;
  let view=initial,request=0,renderer,frameIndex=0;
  function update(){
    request=0;
    if(!renderer||signal.aborted)return;
    const ratio=options.pixelRatio??devicePixelRatio;
    const w=Math.max(1,Math.round(canvas.clientWidth*ratio));
    const h=Math.max(1,Math.round(canvas.clientHeight*ratio));
    if(canvas.width!==w)canvas.width=w;
    if(canvas.height!==h)canvas.height=h;
    view.aspect=w/h;
    const frame=renderer.render(view.eye,view);
    options.onFrame?.(frame,renderer.stats);
  }
  function invalidate(){
    if(!request&&renderer&&!signal.aborted)request=requestAnimationFrame(update);
  }
  function restore(){
    renderer=createRenderer(gl,scene,{owned:true,gpuBudgetBytes:(mobile?48:192)*1024*1024,...options,ownPages:true,invalidate});
    invalidate();
  }
  function lost(e){
    e.preventDefault();
    renderer?.dispose();renderer=null;
  }
  restore();
  const observer=new ResizeObserver(invalidate);
  observer.observe(canvas);
  canvas.addEventListener('webglcontextlost',lost);
  canvas.addEventListener('webglcontextrestored',restore);
  signal.addEventListener('abort',()=>{
    observer.disconnect();
    cancelAnimationFrame(request);
    canvas.removeEventListener('webglcontextlost',lost);
    canvas.removeEventListener('webglcontextrestored',restore);
    renderer?.dispose();renderer=null;
  },{once:true});
  return {
    get view(){return structuredClone(view);},
    get stats(){return renderer?.stats;},
    setView(camera){view={...view,...camera};invalidate();},
    setTime(seconds){
      if(!clip||!renderer||!Number.isFinite(seconds))return;
      const next=Math.floor(Math.max(0,seconds)*clip.fps)%clip.matrices.length;
      if(next===frameIndex)return;
      renderer.setTransforms(clip.matrices[next]);
      frameIndex=next;invalidate();
    },
    invalidateState(){renderer?.invalidateState();invalidate();},
    retry(){renderer?.retry();invalidate();},
    dispose(){controller.abort();},
  };
}
