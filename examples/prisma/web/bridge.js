// Browser-only host for the generated document. Camera, gestures, LZ4 decode
// and sample scheduling are exported by the freestanding Mojo module.
'use strict';
const $ = id => document.getElementById(id);
const canvas = document.querySelector('canvas');
const bar = document.querySelector('progress');
const fields = document.querySelector('fieldset');
const knobs = [...fields.querySelectorAll('input')];
const collection = JSON.parse($('settings').textContent);
const selected = Number(location.hash.slice(1));
const config = collection.scenes[selected] || collection.scenes[0];
if (collection.scenes.length > 1) {
  const menu = $('subjects');
  ['Trefoil', 'Amber', 'Marine', 'Alloy', 'Lens'].forEach((name, i) => menu.add(new Option(name, i)));
  menu.selectedIndex = collection.scenes.indexOf(config);
  $('scene').hidden = false;
  document.querySelector('h1').textContent = menu.selectedOptions[0].textContent;
  // Recreate the document to release all resources held by the previous scene.
  window.onhashchange = () => location.reload();
  menu.onchange = () => { location.hash = menu.value; };
}
collection.scenes = null;
$('settings').remove();
const decode = text => {
  if (Uint8Array.fromBase64) return Uint8Array.fromBase64(text);
  const s = atob(text), bytes = new Uint8Array(s.length);
  for (let i = 0; i < s.length; i++) bytes[i] = s.charCodeAt(i);
  return bytes;
};
let failed = false;
function fail(e) {
  if (failed) return;
  failed = true;
  document.body.dataset.state = 'error';
  $('state').textContent = 'Unavailable';
  $('problem').hidden = false;
  $('problem').textContent = e.message || String(e);
  $('badge').textContent = config.poster ? 'Native reference' : 'WebGPU unavailable';
  fields.disabled = true;
  $('poster').hidden = !config.poster;
  for (const id of ['reset', 'pan', 'save', 'reference', 'difference']) $(id).disabled = true;
}
// The decoder has a separate, short-lived memory. Retain only the small
// control instance after the scene has been copied to the WebGPU queue.
async function moduleInstance(module) {
  let heap;
  const instance = await WebAssembly.instantiate(module, {env:{
    fmaf:(a,b,c)=>Math.fround(a*b+c), sinf:Math.sin, cosf:Math.cos, expf:Math.exp,
    fminf:Math.min, fmaxf:Math.max, memcpy:(d,s,n)=>{heap.copyWithin(d,s,s+n); return d;}
  }});
  const api = instance.exports;
  heap = new Uint8Array(api.memory.buffer);
  return {api, grow(size) {
    api.memory.grow(Math.max(0, Math.ceil((size-heap.byteLength)/65536)));
    heap = new Uint8Array(api.memory.buffer);
    return heap;
  }};
}
async function upload(module, device, scene, authored, bytes) {
  const {api, grow} = await moduleInstance(module);
  const src = Number(api.__heap_base);
  const packed = decode(config.scene);
  config.scene = null;
  const dest = Math.ceil((src+packed.length)/16)*16;
  const heap = grow(dest+bytes);
  heap.set(packed,src);
  if (api.unpack(src,packed.length,dest,bytes)!==bytes) throw Error('Damaged scene packet');
  const header = new Float32Array(heap.buffer,dest,25);
  authored.set(header.subarray(0,13));
  authored.set(config.target,13);
  device.queue.writeBuffer(scene,0,heap,dest,bytes);
  return header[24]>0;
}
async function openViewer() {
  let setupStart=performance.now();
  const {width, spp, bytes, reference} = config;
  bar.max = spp;
  $('size').textContent = width + ' × ' + width;
  $('triangles').textContent = config.triangles.toLocaleString() + ' triangles';
  if (config.poster) {
    $('poster').src = 'data:image/png;base64,' + config.poster;
    $('poster').hidden = false;
    $('badge').textContent = 'Native reference';
    config.poster = true;
  }
  const adapter = await navigator.gpu?.requestAdapter({powerPreference:'high-performance'});
  if (!adapter) throw Error('Open this file in a WebGPU browser on a supported device, or serve it over HTTPS.');
  const limits = adapter.limits;
  const filmBytes = width*width*16;
  const largest = Math.max(bytes, filmBytes);
  if (largest > Math.min(limits.maxStorageBufferBindingSize, limits.maxBufferSize) ||
      width > limits.maxTextureDimension2D) throw Error('This export exceeds the GPU buffer limit. Export a smaller scene or image.');
  const device = await adapter.requestDevice({requiredLimits: {
    maxStorageBufferBindingSize:largest, maxBufferSize:largest
  }});
  device.lost.then(info => {if (info.reason !== 'destroyed') fail(Error('GPU connection lost. Reload to reconnect.'));});
  device.addEventListener('uncapturederror', e => fail(e.error));
  const info = adapter.info || {};
  const label = [info.vendor, info.architecture, info.description].filter(Boolean).join(' ');
  const software = info.isFallbackAdapter || /swiftshader|software|lavapipe|llvmpipe/i.test(label);
  $('adapter').textContent = (software ? 'Software adapter' : 'WebGPU') + ' · ' + (label || 'Default adapter') + ' · Mojo WASM';
  document.body.dataset.adapter = software ? 'software' : 'webgpu';
  if (software) {
    $('software').hidden=false;
    $('state').textContent='Software adapter';
    await new Promise(resolve => { $('software').onclick=resolve; });
    $('software').hidden=true;
    setupStart=performance.now();
  }
  const ctx = canvas.getContext('webgpu');
  const format = navigator.gpu.getPreferredCanvasFormat();
  canvas.width = canvas.height = width;
  ctx.configure({device,format,alphaMode:'opaque'});
  const shader = device.createShaderModule({code:$('shader').textContent});
  const diagnostics = (await shader.getCompilationInfo()).messages.filter(x=>x.type==='error');
  if (diagnostics.length) throw Error(diagnostics.map(x=>x.lineNum+' '+x.message).join('\n'));
  const compute = await device.createComputePipelineAsync({layout:'auto', compute:{module:shader,entryPoint:'main'}});
  const present = await device.createRenderPipelineAsync({layout:'auto',
    vertex:{module:shader,entryPoint:'vertex'},
    fragment:{module:shader,entryPoint:'fragment',targets:[{format}]}});
  const module = await WebAssembly.compile(decode(collection.wasm));
  collection.wasm = null;
  const {api, grow} = await moduleInstance(module);
  const state = Number(api.__heap_base);
  const base = state+128, uniform = base+64;
  const route=config.tour;
  if(route) {
    // Use exactly the Float32 timestamps the Mojo cursor can reach.
    route.rows=Float32Array.from(route.rows);
    if($('scene').hidden) document.querySelector('h1').textContent='Guided tour';
  }
  const heap = grow(uniform+112+(route?route.rows.length*4:0));
  if (api.init(state)>64) throw Error('Unexpected controller layout');
  const authored = new Float32Array(heap.buffer,base,16);
  const params = new Float32Array(heap.buffer,uniform,24);
  const U = GPUBufferUsage;
  const scene = device.createBuffer({size:bytes,usage:U.STORAGE | U.COPY_DST});
  const filter = await upload(module,device,scene,authored,bytes);
  const settings = device.createBuffer({size:96,usage:U.UNIFORM | U.COPY_DST});
  const film = device.createBuffer({size:filmBytes,usage:U.STORAGE});
  const texture = device.createTexture({size:[width,width],format:'rgba8unorm',
    usage:GPUTextureUsage.STORAGE_BINDING | GPUTextureUsage.TEXTURE_BINDING});
  const pixels = texture.createView();

  const guides=device.createBuffer({size:filter?filmBytes:16,usage:U.STORAGE});
  const slots=device.createBuffer({size:filter?filmBytes/4:4,usage:U.STORAGE});
  const drawGroup = device.createBindGroup({layout:compute.getBindGroupLayout(0),entries:[
    {binding:0,resource:{buffer:scene}},{binding:1,resource:{buffer:settings}},
    {binding:2,resource:{buffer:film}},{binding:3,resource:pixels},
    {binding:5,resource:{buffer:guides}},{binding:6,resource:{buffer:slots}}]});
  const filters=[];
  if(filter && spp>1) {
    const a=device.createBuffer({size:filmBytes,usage:U.STORAGE});
    const b=device.createBuffer({size:filmBytes,usage:U.STORAGE});
    for(const [stride,input,output] of [[1,film,a],[2,a,b],[4,b,a]]) {
      const pipeline=await device.createComputePipelineAsync({layout:'auto',
        compute:{module:shader,entryPoint:'filterFilm',constants:{stride}}});
      const group=device.createBindGroup({layout:pipeline.getBindGroupLayout(0),entries:[
        {binding:0,resource:{buffer:scene}}, {binding:1,resource:{buffer:settings}},
        {binding:3,resource:pixels}, {binding:5,resource:{buffer:guides}},
        {binding:6,resource:{buffer:slots}}, {binding:7,resource:{buffer:input}},
        {binding:8,resource:{buffer:output}}]});
      filters.push({pipeline,group});
    }
  }
  const showGroup = device.createBindGroup({layout:present.getBindGroupLayout(0),entries:[{binding:4,resource:pixels}]});
  let diffPipeline, diffGroup, diff=false;
  if(config.poster) {
    diffPipeline=await device.createRenderPipelineAsync({layout:'auto',
      vertex:{module:shader,entryPoint:'vertex'},
      fragment:{module:shader,entryPoint:'difference',targets:[{format}]}});
    await $('poster').decode();
    const ref=device.createTexture({size:[width,width],format:'rgba8unorm',
      usage:GPUTextureUsage.COPY_DST|GPUTextureUsage.RENDER_ATTACHMENT|GPUTextureUsage.TEXTURE_BINDING});
    device.queue.copyExternalImageToTexture({source:$('poster')},{texture:ref},[width,width]);
    diffGroup=device.createBindGroup({layout:diffPipeline.getBindGroupLayout(0),entries:[
      {binding:4,resource:pixels},{binding:9,resource:ref.createView()}]});
  }
  await device.queue.onSubmittedWorkDone();
  if(!software) $('setup').textContent='Setup and upload · '+(performance.now()-setupStart).toFixed(0)+' ms';
  function show(encoder) {
    const pass=encoder.beginRenderPass({colorAttachments:[{view:ctx.getCurrentTexture().createView(),
      loadOp:'clear',storeOp:'store',clearValue:[0,0,0,1]}]});
    pass.setPipeline(diff?diffPipeline:present); pass.setBindGroup(0,diff?diffGroup:showGroup); pass.draw(3); pass.end();
  }
  let count=0, scheduled=false, generation=0, started=0, comparing=false;
  function request() {
    if (scheduled || failed || comparing || count>=spp) return;
    scheduled=true;
    requestAnimationFrame(()=>frame().catch(fail));
  }
  async function frame() {
    if (failed || comparing) {scheduled=false; return;}
    const ticket=generation;
    if (!count) started=performance.now();
    const end=api.schedule(uniform,count,spp,width,config.batch,0);
    if (end<=count) throw Error('Invalid sample range');
    device.queue.writeBuffer(settings,0,params);
    const enc=device.createCommandEncoder();
    const pass=enc.beginComputePass();
    pass.setPipeline(compute); pass.setBindGroup(0,drawGroup);
    pass.dispatchWorkgroups(Math.ceil(width/8),Math.ceil(width/8)); pass.end();
    if(end===spp || [4,16,64].includes(end)) {
      for(const {pipeline,group} of filters){
        const filterPass=enc.beginComputePass();
        filterPass.setPipeline(pipeline);filterPass.setBindGroup(0,group);
        filterPass.dispatchWorkgroups(Math.ceil(width/8),Math.ceil(width/8));filterPass.end();
      }
    }
    show(enc);
    device.queue.submit([enc.finish()]);
    await device.queue.onSubmittedWorkDone();
    scheduled=false;
    if (failed) return;
    if (ticket===generation) {
      count=end;
      $('samples').textContent=count+' / '+spp+' spp';
      bar.value=count;
      if (!software) $('timing').textContent=(performance.now()-started).toFixed(0)+' ms elapsed';
      if(!comparing) $('save').disabled=false;
      $('difference').disabled=comparing;
      if (typeof window.onPrismaFrame==='function' && (count===spp || [1,4,16,64].includes(count))) {
        await window.onPrismaFrame(count);
      }
      if (count===spp) {
        $('state').textContent='Complete';
        document.body.dataset.state='ready';
      }
    }
    request();
  }
  function invalidate() {
    diff=false; $('difference').disabled=true; $('difference').setAttribute('aria-pressed','false');
    comparing=false; $('reference').setAttribute('aria-pressed','false');
    $('poster').hidden=true;
    $('save').disabled=true;
    generation++; count=0; bar.value=0;
    document.body.dataset.frame=String(generation);
    document.body.dataset.state='rendering'; $('state').textContent='Rendering';
    const zoom=api.camera(state,base,uniform);
    $('badge').textContent=Math.round(zoom*100)+'%';
    knobs.forEach((el,i)=>{
      params[16+i]=el.valueAsNumber;
      el.parentElement.querySelector('output').textContent=el.valueAsNumber.toFixed(2)+[' EV','×','×',' mm'][i];
    });
    request();
  }
  function send(op,id=0,x=0,y=0,z=0) {
    if (api.event(state,op,id,x,y,z)) invalidate();
  }
  let pan=false;
  // The host delivers events and displays progress. The shared Mojo cursor
  // owns timing, stop selection, clipping, drag capture and camera evaluation.
  let guided=!!route, tourRequest=0, lastTick=0, stopIndex=-1;
  const reduce=matchMedia('(prefers-reduced-motion: reduce)');
  const cursor=state+64, status=uniform+96, rows=status+16;
  const travel=new Float32Array(heap.buffer,status,3);
  const progress=$('position');
  const preceding=new Float32Array(16);
  function tick(now) {
    tourRequest=0;
    if(!guided || failed || document.hidden)return;
    const elapsed=lastTick?(now-lastTick)*.001:0;
    lastTick=now;
    navigate(4,elapsed);
  }
  function navigate(op,x=0,y=0,id=0) {
    if(!guided)return;
    preceding.set(authored);
    const index=api.tour(cursor,rows,route.names.length,base,status,op,x,y,id,+reduce.matches);
    if(index<0)throw Error('Invalid guided route');
    const [seconds,goal,playing]=travel;
    progress.value=seconds;
    const between=index+1<route.names.length && seconds>route.rows[index*9]+route.rows[index*9+1];
    const label=route.names[index]+(between?' → '+route.names[index+1]:'');
    if($('current').textContent!==label) $('current').textContent=label;
    progress.setAttribute('aria-valuetext',label+', '+seconds.toFixed(1)+' seconds');
    $('elapsed').textContent=seconds.toFixed(1)+' / '+Number(progress.max).toFixed(1)+' s';
    $('play').textContent=playing?'Pause':seconds>=Number(progress.max)?'Replay':'Play';
    $('previous').disabled=goal<=0;
    $('next').disabled=goal>=Number(progress.max);
    if(stopIndex!==index) {
      stopIndex=index;
      $('stops').selectedIndex=index;
    }
    if(authored.some((v,i)=>v!==preceding[i])) invalidate();
    if(playing || seconds!==goal) {
      if(!tourRequest)tourRequest=requestAnimationFrame(tick);
    } else {
      if(tourRequest)cancelAnimationFrame(tourRequest);
      tourRequest=lastTick=0;
    }
  }
  function mode(on) {
    if(!route)return;
    if(guided)navigate(9);
    guided=on;
    api.event(state,4,0,0,0,0);
    $('route').hidden=!guided;
    $('toggle').textContent=guided?'Explore freely':'Resume tour';
    $('toggle').setAttribute('aria-pressed',String(!guided));
    $('pan').hidden=guided;
    canvas.setAttribute('aria-label',guided
      ?'Guided tour. Drag or scroll to travel, arrows to change stops, Space to play or pause, T to explore freely.'
      :freeDescription);
    $('hint').textContent=guided?'Scroll or drag to travel · Use the arrows to jump between stops':freeHint;
    if(guided)navigate(9);
    invalidate();
  }
  const freeHint=$('hint').textContent;
  const freeDescription=canvas.getAttribute('aria-label');
  if(route){
    new Float32Array(heap.buffer,rows,route.rows.length).set(route.rows);
    progress.max=route.rows.at(-9);
    $('tour').hidden=false;
    route.names.forEach((name,i)=>$('stops').add(new Option((i+1)+' / '+name,i)));
    $('stops').onchange=e=>navigate(1,route.rows[e.target.selectedIndex*9]);
    $('toggle').onclick=()=>mode(!guided);
    $('play').onclick=()=>navigate(travel[2]?9:8);
    $('next').onclick=()=>navigate(3,1);
    $('previous').onclick=()=>navigate(3,-1);
    progress.oninput=()=>navigate(1,progress.valueAsNumber);
    document.addEventListener('visibilitychange',()=>{if(document.hidden)navigate(9);});
    navigate(0);
    mode(true);
  }

  function pointer(op,e) {
    const r=canvas.getBoundingClientRect();
    if(guided){
      navigate(5+op,(e.clientX-r.left)/r.width,(e.clientY-r.top)/r.height,e.pointerId);
      return;
    }
    send(op,e.pointerId,2*(e.clientX-r.left)/r.width-1,2*(e.clientY-r.top)/r.height-1,
      pan || e.shiftKey || (e.buttons&6) ? 1 : 0);
  }
  canvas.onpointerdown=e=>{canvas.setPointerCapture(e.pointerId); pointer(0,e);};
  canvas.onpointermove=e=>{if(canvas.hasPointerCapture(e.pointerId))pointer(1,e);};
  canvas.onpointerup=canvas.onpointercancel=canvas.onlostpointercapture=e=>pointer(2,e);
  window.onblur=()=>{send(6);navigate(7,0,0,-1);};
  canvas.oncontextmenu=e=>e.preventDefault();
  canvas.addEventListener('wheel',e=>{
    e.preventDefault();
    const r=canvas.getBoundingClientRect();
    const scale=e.deltaMode===1?16:e.deltaMode===2?r.height:1;
    if(guided){navigate(2,e.deltaY*scale*.00065);return;}
    send(3,0,2*(e.clientX-r.left)/r.width-1,2*(e.clientY-r.top)/r.height-1,
      -e.deltaY*scale*(e.ctrlKey?.009:.0018));
  },{passive:false});
  $('reset').onclick=()=>{
    for(const el of knobs) el.value=el.defaultValue;
    if(route){if(!guided)mode(true);navigate(0);}
    pan=false; $('pan').setAttribute('aria-pressed','false'); send(4);
  };
  canvas.ondblclick=()=>{if(guided)navigate(0);else send(4);};
  $('pan').onclick=()=>{pan=!pan; $('pan').setAttribute('aria-pressed',String(pan));};
  canvas.onkeydown=e=>{
    const arrow={ArrowLeft:[-1,0],ArrowRight:[1,0],ArrowUp:[0,-1],ArrowDown:[0,1]}[e.key];
    if(route && e.key.toLowerCase()==='t')mode(!guided);
    else if(guided && arrow)navigate(3,arrow[0]+arrow[1]);
    else if(guided && e.key===' ')navigate(travel[2]?9:8);
    else if(guided && e.key==='End')navigate(1,Number(progress.max));
    else if(guided && ['Home','Escape','0','r','R'].includes(e.key))navigate(0);
    else if(guided)return;
    else if (arrow) send(5,0,...arrow,+(e.shiftKey||pan));
    else if(['Home','Escape','0','r','R'].includes(e.key)) send(4);
    else if(['+','=','-'].includes(e.key)) send(3,0,0,0,e.key==='-'?-.22314355:.22314355);
    else return;
    e.preventDefault();
  };
  $('save').onclick=()=>{
    if (comparing) {
      const a=document.createElement('a');
      a.href=$('poster').src; a.download='prisma-'+reference+'.png'; a.click();
      return;
    }
    redraw();
    canvas.toBlob(blob=>{
      if (!blob) return fail(Error('Could not capture the frame.'));
      const a=document.createElement('a');
      a.href=URL.createObjectURL(blob);a.download=diff?'prisma-difference.png':'flint-prisma.png';a.click();
      setTimeout(()=>URL.revokeObjectURL(a.href),2000);
    });
  };
  function redraw(){
    const encoder=device.createCommandEncoder(); show(encoder); device.queue.submit([encoder.finish()]);
  }
  if (config.poster) {
    $('compare').hidden=false;
    $('difference').onclick=()=>{
      diff=!diff;
      $('difference').setAttribute('aria-pressed',String(diff));
      $('badge').textContent=diff?'Absolute difference ×16':Math.round(100*api.camera(state,base,uniform))+'%';
      redraw();
    };
    const button=$('reference');
    button.hidden=false;
    button.textContent=reference.toUpperCase()+' reference';
    button.onclick=()=>{
      if(guided)navigate(9);
      comparing=!comparing; button.setAttribute('aria-pressed',String(comparing));
      if(diff) {diff=false; $('difference').setAttribute('aria-pressed','false'); redraw();}
      $('poster').hidden=!comparing;
      $('difference').disabled=comparing||count===0;
      $('save').disabled=!comparing&&count===0;
      $('badge').textContent=comparing?'Native reference':Math.round(100*api.camera(state,base,uniform))+'%';
      request();
    };
  }
  fields.disabled=false;
  for(const control of knobs)control.oninput=invalidate;
  invalidate();
}
openViewer().catch(fail);
