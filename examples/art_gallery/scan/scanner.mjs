import {setupModelTransfer} from './send-model.mjs';
import {skinPlayback} from './skin-playback.mjs';
import {actingGLB,readScan,skinScan} from './acting-asset.mjs';
import {setupOrbitVideo} from './orbit-video.mjs';
import {openScanDatabase,openInGlade,transferKey} from './scan-transfer.mjs';
import {loadPoseModel,personCutout} from './pose-model.mjs';
import {bounds,foreground} from './reconstruct.mjs';
import {canvas,decode,makeAtlas,encodeGLB,renderModel} from './asset.mjs';
const $=id=>document.getElementById(id);
const labels=['Front','Front right','Right','Back right','Back','Back left','Left','Front left'];
let shots=Array(8).fill(null),selected=0,mode='object',phase='views',stream=null,editing=null,tool='erase',strokes=[],undo=[],draftUrl=null,release=null,busy=true,token=0;
const db=openScanDatabase();
let levelCount=8,passes=[],pivot=null,grip=null,firstPoint=null;
const previewTools={coverage:false,get picking(){return $('surfaceAction').value!=='rotate'},onPick:surfacePick};
let finishedFile=null,builtScan=null,orbitPerformance=null,playback=null;
function motionSummary(){
  if(!orbitPerformance||mode!=='person')return '';
  const {take,issue}=orbitPerformance;
  return [take?take.frames.at(-1).time.toFixed(1)+' s body animation.':'Static scan.',issue].filter(Boolean).join(' ');
}
let storageFailed=false;
const note=text=>{$('status').textContent=[text,storageFailed?'Local storage is unavailable. Keep this tab open until you download.':''].filter(Boolean).join(' ')};
async function storage(action,key,value){
  const d=await db;
  return new Promise((resolve,reject)=>{
    const tx=d.transaction('session',action==='get'?'readonly':'readwrite'),store=tx.objectStore('session');
    const req=action==='put'?store.put(value,key):action==='clear'?store.clear():store.get(key);
    tx.oncomplete=()=>resolve(req.result);tx.onerror=()=>reject(tx.error);tx.onabort=()=>reject(tx.error);
  });
}
let writes=Promise.resolve();
function persist(action,key,value){
  writes=writes.then(()=>storage(action,key,value)).catch(()=>{storageFailed=true;note('')});
  return writes;
}
function draftSettings(viewCount=shots.length){return {mode,height:$('height').value,batch:$('batch').checked,viewCount,levelCount,passes:[...passes],pivot,grip}}
function settings(){return persist('put','settings',draftSettings())}
const angleOf=i=>i<levelCount?i*360/levelCount:((i-levelCount)%4)*90;
const pitchOf=i=>i<levelCount?0:passes[Math.floor((i-levelCount)/4)];
const cue=i=>angleOf(i)+'°'+(pitchOf(i)>0?' above':pitchOf(i)<0?' below':'');
function viewName(i){return (labels[angleOf(i)/45]??(angleOf(i)+'° view'))+(pitchOf(i)>0?' above':pitchOf(i)<0?' below':'')}
const blobOf=(c,type='image/png',quality)=>new Promise((resolve,reject)=>c.toBlob(b=>b?resolve(b):reject(Error('Image encoding failed.')),type,quality));
function sourceShot(source){
  const w=source.width,h=source.height;
  return {source,mask:foreground(source.getContext('2d').getImageData(0,0,w,h).data,w,h)};
}
function clearAnchors(){pivot=null;grip=null;firstPoint=null;reviewedLayout=[];reviewedViews=[]}
function resetResult(){
  firstPoint=null;$('surfaceHint').textContent='';
  finishedFile=null;builtScan=null;playback=null;$('playScan').hidden=true;
  if(release){release();release=null}
  if(draftUrl){URL.revokeObjectURL(draftUrl);draftUrl=null}
  $('download').removeAttribute('href');
}
function closeCamera(){if(stream)stream.getTracks().forEach(t=>t.stop());stream=null;$('video').srcObject=null}
let mismatch=null,reviewedLayout=[],reviewedViews=[];
function discardEdit(){mismatch=null;maskRequest=null;editing=null;undo=[];strokes=[]}
function drawPhoto(source,mask){
  const c=$('editor');if(c.width!==source.width||c.height!==source.height){c.width=source.width;c.height=source.height}
  const ctx=c.getContext('2d');ctx.drawImage(source,0,0);
  if(mask){
    const im=ctx.getImageData(0,0,c.width,c.height);
    for(let i=0;i<mask.length;i++)if(!mask[i]){
      im.data[i*4]=25+im.data[i*4]*.18;im.data[i*4+1]=47+im.data[i*4+1]*.20;im.data[i*4+2]=39+im.data[i*4+2]*.19;im.data[i*4+3]=255;
    }
    ctx.putImageData(im,0,0);
  }
  if(mismatch&&editing){
    const {width,cell,patches}=mismatch;
    ctx.fillStyle='rgba(255,174,60,.58)';
    for(const at of patches){
      const x=(at%width)*cell,y=Math.floor(at/width)*cell;
      if(!mask[Math.min(c.height-1,Math.floor(y+cell/2))*c.width+Math.min(c.width-1,Math.floor(x+cell/2))])ctx.fillRect(x,y,cell+1,cell+1)
    }
  }
  if(strokes.length){
    ctx.beginPath();strokes.forEach(([x,y],i)=>i?ctx.lineTo(x,y):ctx.moveTo(x,y));ctx.strokeStyle='#dcf78d';ctx.lineWidth=Math.max(1,c.width/240);ctx.stroke();
    for(const [x,y] of strokes){ctx.beginPath();ctx.arc(x,y,c.width/140,0,Math.PI*2);ctx.fillStyle='#dcf78d';ctx.fill()}
  }
}
const updateTransfer=setupModelTransfer(()=>finishedFile);
function sync(){
  $('surfaceTools').hidden=phase!=='result'||mode!=='object';
  $('extraViews').hidden=mode!=='object'||phase!=='views';
  $('above').disabled=busy||passes.includes(45);$('below').disabled=busy||passes.includes(-45);
  $('dropPass').hidden=!passes.length;$('dropPass').disabled=busy;
  updateTransfer?.(phase==='result'&&draftUrl&&!busy);
  const count=shots.filter(Boolean).length,result=phase==='result',review=phase==='review',live=phase==='camera';
  const pending=shots.filter(shot=>shot?.pending).length;
  document.querySelector('.workspace').dataset.phase=phase;
  const locked=busy||review||live;const current=shots[selected];
  if($('slots').children.length!==shots.length)fillSlots();
  $('progress').textContent=count+' / '+shots.length;$('angle').textContent=viewName(selected)+' · '+angleOf(selected)+'°';
  $('panelTitle').textContent=result?'Your 3D asset':review?'Review outline':live?'Capture view':'Capture setup';
  $('guide').textContent=mode==='person'?'Start at the front with the person’s arms slightly apart. Keep the phone level at mid-body. Use Record a person for body animation.':'Start at the front and move to your right by 45° each time. Frame the whole object against a plain background and keep the lens level at its midpoint.';
  document.querySelectorAll('[data-mode]').forEach(b=>{b.setAttribute('aria-pressed',b.dataset.mode===mode);b.disabled=locked||result});
  $('height').disabled=locked||result;
  [...$('slots').children].forEach((button,i)=>{
    const shot=shots[i],angle=angleOf(i),state=shot?.pending?'awaiting review':shot?'captured':'empty';
    button.textContent=(shot?.pending?'• ':'')+cue(i);
    button.dataset.saved=!!shot&&!shot.pending;button.disabled=locked;
    button.title=viewName(i)+', '+angle+' degrees, '+state;
    button.setAttribute('aria-label',button.title);button.setAttribute('aria-current',i===selected);
  });
  $('videoEntry').hidden=phase!=='views';$('openOrbit').disabled=$('importOrbit').disabled=busy;
  $('batchOption').hidden=mode!=='person'||phase!=='views'||shots.length!==8;$('batch').disabled=locked;
  $('reviewPending').hidden=!pending||phase!=='views';$('reviewPending').disabled=busy;
  $('reviewPending').textContent='Review outlines ('+pending+')';
  $('clear').hidden=!count;$('clear').disabled=busy||review||live;
  $('captureActions').hidden=phase!=='views';$('cameraActions').hidden=!live;$('reviewActions').hidden=!review;
  $('buildActions').hidden=(!result&&phase!=='building'&&!(count===shots.length&&!pending&&phase==='views'));
  $('build').hidden=result;$('build').disabled=busy;$('build').textContent=phase==='building'?'Building mesh…':'Build 3D asset';
  $('animate').hidden=!result||mode!=='person';$('animate').disabled=busy;
  $('saveShelf').hidden=!result;$('saveShelf').disabled=busy;
  $('openGlade').hidden=!result;$('openGlade').disabled=busy;
  $('showViews').disabled=busy;
  $('acceptMismatch').hidden=!review||!mismatch;
  $('acceptMismatch').disabled=busy||!!strokes.length||!!undo.length;
  $('download').hidden=!result;$('showViews').hidden=!result;
  $('camera').disabled=$('file').disabled=busy;$('edit').hidden=!current||!!current.pending;$('edit').disabled=busy;
  $('sample').hidden=!!count||phase!=='views';$('sample').disabled=busy;
  $('waiting').hidden=phase!=='views'||!!current||!count;
  $('poster').hidden=review||live||result||!!count;$('model').hidden=!result;$('editor').hidden=!(review||(!live&&!result&&current));
  $('video').hidden=$('reticle').hidden=!live;$('snap').disabled=busy;
  $('snap').textContent=mode==='person'&&$('batch').checked?'Capture '+viewName(selected).toLowerCase():'Capture view';
  $('editTools').hidden=!review;$('save').disabled=busy||!!strokes.length;$('cancel').disabled=busy;
  $('stageTitle').textContent=result?'Mesh preview':review?'Outline editor':live?'Rear camera':current?'Captured view':count?'Next view':'Sample subject';
  $('stageTag').textContent=result?'GLB':review||live||count?angleOf(selected)+'°':'Tide jar';
  $('caption').textContent=result?'Drag to orbit':live?'Keep the subject centered':review?'Bright area stays in the model':count?viewName(selected):'Ceramic study';
  if(review){drawPhoto(editing.source,editing.mask);setToolControls()}
  else if(current&&!live&&!result)drawPhoto(current.source,current.mask);
}
let segmenter=null,maskRequest=null;
$('personMask').onclick=async()=>{
  if(!editing||mode!=='person'||busy)return;
  const subject=editing,request={};maskRequest=request;setToolControls();
  note('Finding the person on this device…');
  try{
    segmenter??=loadPoseModel('full','IMAGE',true).catch(error=>{segmenter=null;throw error});
    const model=await segmenter;
    if(maskRequest!==request||editing!==subject||busy)return;
    const mask=personCutout(model,subject.source);
    if(mask){remember();subject.mask=mask;strokes=[];tool='erase';note('Person found. Review the outline before saving.')}
    else note('No person found. Use Keep or Trace outline to select the subject.');
  }catch(error){if(maskRequest===request&&editing===subject)note('Could not find a person. Use the outline tools or try again.')}
  finally{if(maskRequest===request)maskRequest=null;sync()}
};
addEventListener('pagehide',()=>{
  maskRequest=null;const loaded=segmenter;segmenter=null;loaded?.then(model=>model.close(),()=>{});
});
function setToolControls(){
  $('personMask').hidden=mode!=='person';
  $('personMask').disabled=busy||!!maskRequest||!!strokes.length;
  document.querySelectorAll('[data-tool]').forEach(b=>b.setAttribute('aria-pressed',b.dataset.tool===tool));
  $('brushLabel').hidden=tool==='trace';$('finishTrace').hidden=tool!=='trace';$('finishTrace').disabled=strokes.length<3;$('undo').disabled=!undo.length&&!strokes.length;
  $('toolHint').textContent=tool==='trace'?'Tap points around the subject, then close the outline. This replaces the mask.':tool==='erase'?'Brush over background that was kept.':'Brush over missing parts of the subject.';
}
function select(i){resetResult();selected=i;phase='views';note('');sync()}
function fillSlots(){
  $('slots').replaceChildren();
  shots.forEach((_,i)=>{
    const b=document.createElement('button');b.className='slot';b.onclick=()=>select(i);$('slots').append(b);
  });
}
document.querySelectorAll('[data-mode]').forEach(b=>b.onclick=()=>{
  if(mode!==b.dataset.mode){if(passes.length){note('Remove tilted passes before switching subjects.');return}mode=b.dataset.mode;$('height').value=mode==='person'?'170':'25';settings();sync()}
});
async function extraPass(pitch){
  if(busy||phase!=='views'||mode!=='object'||passes.includes(pitch))return;
  const start=shots.length,next=[...passes,pitch];busy=true;sync();
  try{
    await writes;const database=await db;
    await new Promise((resolve,reject)=>{
      const tx=database.transaction('session','readwrite'),store=tx.objectStore('session');
      for(let i=start;i<start+4;i++)store.delete(i);
      store.put({...draftSettings(start+4),passes:next},'settings');
      tx.oncomplete=resolve;tx.onabort=()=>reject(tx.error);
    });
  }catch{storageFailed=true}
  selected=start;passes=next;shots.push(null,null,null,null);busy=false;sync();
  note('Capture '+viewName(selected)+' at a 45° tilt.');
}
$('above').onclick=()=>extraPass(45);$('below').onclick=()=>extraPass(-45);
$('dropPass').onclick=()=>{
  if(!passes.length||busy)return;
  if(shots.slice(-4).some(Boolean)&&!confirm('Remove these four tilted views?'))return;
  passes.pop();shots.splice(-4);selected=0;settings();sync();
};
$('coverage').onchange=()=>{previewTools.coverage=$('coverage').checked;previewTools.redraw?.()};
$('surfaceAction').onchange=()=>{
  firstPoint=null;const action=$('surfaceAction').value;$('metric').hidden=action!=='scale';
  $('surfaceHint').textContent=({scale:'Enter the known distance, then tap both ends on the surface.',pivot:'Tap the surface where the model should rotate.',grip:'Tap where the hand should hold the model.',repair:'Tap an area to review its nearest capture angle.',rotate:''})[action];
};
async function surfacePick(point,normal){
  const action=$('surfaceAction').value;if(busy||action==='rotate')return;
  if(!point){$('surfaceHint').textContent='Tap directly on the subject.';return}
  if(action==='repair'){
    let best=-Infinity,index=0;
    shots.forEach((_,i)=>{
      const yaw=angleOf(i)*Math.PI/180,pitch=pitchOf(i)*Math.PI/180;
      const score=(normal[0]*Math.sin(yaw)+normal[2]*Math.cos(yaw))*Math.cos(pitch)+normal[1]*Math.sin(pitch);
      if(score>best){index=i;best=score}
    });
    select(index);
    const tilt=Math.abs(normal[1])>.58?(normal[1]>0?45:-45):0;
    if(tilt&&!passes.includes(tilt)){ $('extraViews').open=true;note('This surface faces '+(tilt>0?'up. Add a top pass.':'down. Add an underside pass.')+' Other views are saved.'); }
    else note('Retake '+viewName(index)+' or review its outline. Other views are saved.');
    return;
  }
  const metres=Number($('height').value)/100;
  if(action==='scale'){
    if(!firstPoint){firstPoint=point;$('surfaceHint').textContent='First point set. Tap the other end.';return}
    const length=Math.hypot(...point.map((v,i)=>v-firstPoint[i])),cm=Number($('knownDistance').value);
    if(length<metres*.005||!(cm>=.1&&cm<=500)){firstPoint=null;$('surfaceHint').textContent='Use two distinct points and a distance from 0.1 to 500 cm.';return}
    const height=metres*cm/length;
    if(height<.5||height>500){firstPoint=null;$('surfaceHint').textContent='Those points imply an unsupported subject height. Measure again.';return}
    $('height').value=height.toFixed(3);
  }else if(action==='pivot'){pivot=point.map(v=>v/metres)}
  else if(action==='grip'){grip=point.map(v=>v/metres)}
  await settings();await build();$('surfaceHint').textContent=action==='scale'?'Measured scale applied to the GLB.':action==='grip'?'Hand grip saved in GLB node extras (flintGrip, metres).':'The GLB mesh now rotates around this point.';
}
$('height').onchange=settings;
$('batch').onchange=settings;
function review(shot){
  editing={source:shot.source,mask:shot.mask.slice()};tool='erase';undo=[];strokes=[];phase='review';
  note(shot.pending?'Review the '+viewName(selected).toLowerCase()+' outline. '+shots.filter(s=>s?.pending).length+' remaining.':'Check the highlighted subject before using this view.');sync();
}
$('reviewPending').onclick=()=>{
  if(levelCount===16){showSheet();return}
  if(!shots[selected]?.pending)selected=shots.findIndex(shot=>shot?.pending);
  if(selected>=0)review(shots[selected]);
};
$('edit').onclick=()=>review(shots[selected]);
$('acceptMismatch').onclick=async()=>{
  if(!mismatch || !editing || editing.mask.some((v,i)=>v!==shots[selected].mask[i]))return;
  reviewedViews.push(selected);discardEdit();phase='views';await build();
};
$('file').onchange=async e=>{
  const file=e.target.files[0];e.target.value='';if(!file||busy)return;
  busy=true;sync();
  try{review(sourceShot(await decode(file)))}catch{note('Could not open this image. Try a JPEG, PNG or WebP photo.')}
  finally{busy=false;sync()}
};
$('camera').onclick=async()=>{
  busy=true;sync();const myToken=++token;
  try{
    if(!navigator.mediaDevices?.getUserMedia)throw Error('Camera access requires HTTPS and a supported browser. Choose a photo instead.');
    const media=await navigator.mediaDevices.getUserMedia({audio:false,video:{facingMode:{ideal:'environment'},width:{ideal:1280},height:{ideal:960}}});
    if(myToken!==token){media.getTracks().forEach(t=>t.stop());return}
    stream=media;$('video').srcObject=stream;await $('video').play();phase='camera';note('Move to the indicated angle.');
  }catch(e){closeCamera();note(e.name==='NotAllowedError'?'Camera permission was declined. Allow it in Chrome or choose a photo.':e.name==='NotFoundError'?'No camera was found. Use Choose a photo to import a view.':e.message)}
  finally{busy=false;sync()}
};
$('stop').onclick=()=>{closeCamera();phase='views';note('');sync()};
$('snap').onclick=async()=>{
  const v=$('video');if(busy||phase!=='camera'||!v.videoWidth)return;
  const s=Math.min(1,640/Math.max(v.videoWidth,v.videoHeight)),c=canvas(Math.round(v.videoWidth*s),Math.round(v.videoHeight*s));
  c.getContext('2d').drawImage(v,0,0,c.width,c.height);
  const shot=sourceShot(c);
  if(mode!=='person'||!$('batch').checked){review(shot);return}
  busy=true;sync();
  try{
    const png=await blobOf(c);
    await persist('put',selected,{png,mask:shot.mask,pending:true});
    shots[selected]={...shot,pending:true};
    const next=shots.findIndex(s=>!s);
    if(next>=0){
      selected=next;note('Photo saved. Move to '+viewName(next).toLowerCase()+' at '+angleOf(next)+'°.');
    }else{
      closeCamera();selected=shots.findIndex(s=>s.pending);review(shots[selected]);
    }
  }catch(e){note(e.message)}
  finally{busy=false;sync()}
};
$('cancel').onclick=()=>{discardEdit();phase=stream?'camera':'views';note('');sync()};
document.querySelectorAll('[data-tool]').forEach(b=>b.onclick=()=>{tool=b.dataset.tool;strokes=[];sync()});
function remember(){maskRequest=null;undo.push(editing.mask.slice());if(undo.length>8)undo.shift()}
$('resegment').onclick=()=>{
  remember();const c=editing.source;
  editing.mask=foreground(c.getContext('2d').getImageData(0,0,c.width,c.height).data,c.width,c.height,Number($('tolerance').value));
  strokes=[];sync();
};
$('undo').onclick=()=>{maskRequest=null;if(strokes.length)strokes.pop();else if(undo.length)editing.mask=undo.pop();sync()};
$('finishTrace').onclick=()=>{
  if(strokes.length<3)return;
  remember();const c=canvas(editing.source.width,editing.source.height),ctx=c.getContext('2d');
  ctx.beginPath();strokes.forEach(([x,y],i)=>i?ctx.lineTo(x,y):ctx.moveTo(x,y));ctx.closePath();ctx.fill();
  const px=ctx.getImageData(0,0,c.width,c.height).data;
  for(let i=0;i<editing.mask.length;i++)editing.mask[i]=Number(px[4*i+3]>110);
  strokes=[];tool='erase';sync();
};
let prev=null;
function point(e){const c=$('editor'),r=c.getBoundingClientRect();return [(e.clientX-r.left)*c.width/r.width,(e.clientY-r.top)*c.height/r.height]}
function brush(x,y){
  const {source,mask}=editing,r=Number($('brush').value)*source.width/400;
  for(let j=Math.max(0,Math.floor(y-r));j<=Math.min(source.height-1,y+r);j++){
    const dx=Math.sqrt(Math.max(0,r*r-(j-y)**2));
    for(let i=Math.max(0,Math.ceil(x-dx));i<=Math.min(source.width-1,x+dx);i++)mask[j*source.width+i]=Number(tool==='keep');
  }
}
$('editor').onpointerdown=e=>{
  if(phase!=='review'||busy)return;const p=point(e);
  if(tool==='trace'){maskRequest=null;strokes.push(p);sync();return}
  remember();prev=p;$('editor').setPointerCapture(e.pointerId);brush(...p);sync();
};
$('editor').onpointermove=e=>{
  if(!prev||!editing)return;const p=point(e),n=Math.ceil(Math.hypot(p[0]-prev[0],p[1]-prev[1])/2);
  for(let j=1;j<=n;j++)brush(prev[0]+(p[0]-prev[0])*j/n,prev[1]+(p[1]-prev[1])*j/n);
  prev=p;drawPhoto(editing.source,editing.mask);
};
$('editor').onpointerup=$('editor').onpointercancel=$('editor').onlostpointercapture=()=>{prev=null};
$('save').onclick=async()=>{
  const {source,mask}=editing,problem=outlineProblem(editing);
  if(problem){note(problem);return}
  busy=true;sync();
  try{
    const png=await blobOf(source);shots[selected]=editing;await persist('put',selected,{png,mask});await settings();discardEdit();
    let next=-1;for(let j=1;j<=shots.length;j++){const k=(selected+j)%shots.length;if(!shots[k]){next=k;break}}
    if(next>=0){selected=next;phase=stream?'camera':'views';note('View saved. Capture '+viewName(next).toLowerCase()+' next.')}
    else{
      closeCamera();
      const pending=shots.findIndex(shot=>shot.pending);
      if(levelCount===16){phase='views';showSheet()}
      else if(pending>=0){selected=pending;review(shots[pending])}
      else{phase='views';note('All '+shots.length+' views are ready. Check the height, then build the asset.')}
    }
  }catch(e){note(e.message)}
  finally{busy=false;sync()}
};
$('clear').onclick=()=>{
  if(!confirm('Clear the scan session and its photos from this browser?'))return;
  closeCamera();discardEdit();resetResult();orbitPerformance=null;shots=Array(8).fill(null);levelCount=8;passes=[];clearAnchors();selected=0;phase='views';persist('clear');note('Session cleared.');sync();
};
$('sample').onclick=async()=>{
  busy=true;sync();note('Opening eight sample views…');
  try{
    const sample=await Promise.all(Array.from({length:8},async(_,i)=>{
      const r=await fetch(new URL('./sample/view-'+i+'.webp',import.meta.url));if(!r.ok)throw Error('The sample did not load.');
      return sourceShot(await decode(await r.blob()));
    }));
    orbitPerformance=null;levelCount=8;passes=[];clearAnchors();shots=sample;selected=0;mode='object';$('height').value='24';
    const pngs=await Promise.all(sample.map(s=>blobOf(s.source)));
    pngs.forEach((png,i)=>persist('put',i,{png,mask:sample[i].mask}));settings();
    busy=false;await build();
  }catch(e){note(e.message);busy=false;sync()}
};
async function build(){
  if(busy||shots.some(s=>!s||s.pending))return;
  const height=Number($('height').value);
  if(!(height>=.5&&height<=500)){note('Enter the subject height between 0.5 and 500 cm.');$('height').focus();return}
  resetResult();busy=true;closeCamera();phase='building';sync();note('Reconstructing the surface from the reviewed outlines…');
  let worker;
  try{
    worker=new Worker(new URL('./worker.mjs',import.meta.url),{type:'module'});
    if(shots.length!==reviewedLayout.length || shots.some((shot,i)=>shot!==reviewedLayout[i])){
      reviewedLayout=shots.slice();reviewedViews=[];
    }
    const {mesh,issue}=await new Promise((resolve,reject)=>{
      worker.onmessage=e=>e.data.error?reject(Error(e.data.error)):resolve(e.data);
      worker.onerror=e=>reject(Error(e.message||'Reconstruction failed.'));
      worker.postMessage({shots:shots.map((s,i)=>({w:s.source.width,h:s.source.height,mask:s.mask,yaw:angleOf(i),pitch:pitchOf(i)})),metres:height/100,reviewed:reviewedViews});
    });
    if(issue){
      selected=issue.view;review(shots[selected]);mismatch=issue;tool='keep';
      note('Check '+viewName(selected)+'. Other angles suggest the amber area may be missing. Brush to keep it, or confirm the outline if this is a real opening.');
      return;
    }
    const atlas=makeAtlas(shots),jpg=new Uint8Array(await(await blobOf(atlas,'image/jpeg',.91)).arrayBuffer());
    const exportMesh={...mesh};
    if(mode==='object'){
      const origin=pivot??[0,0,0];
      if(pivot)exportMesh.position=mesh.position.map((v,i)=>v-origin[i%3]*height/100);
      if(grip)exportMesh.grip=grip.map((v,k)=>(v-origin[k])*height/100);
    }
    const bytes=encodeGLB(exportMesh,jpg),options={type:'model/gltf-binary'};
    builtScan=new Blob([bytes],options);
    const take=mode==='person'&&orbitPerformance?.take;
    let file=builtScan;
    if(take){
      const scan=readScan(bytes.buffer),binding=skinScan(scan.points,scan.height);
      file=new Blob([actingGLB(take,scan,binding)],options);
      playback={binding,sample:skinPlayback(take,scan.height),playing:!matchMedia('(prefers-reduced-motion: reduce)').matches};
    }
    const filename=take?'flint-person-animated.glb':'flint-'+mode+'-scan.glb';
    finishedFile=new File([file],filename,options);
    draftUrl=URL.createObjectURL(finishedFile);
    $('download').textContent=take?'Download animated GLB':'Download GLB';
    $('animate').textContent=take?'Record another take':'Animate this scan';
    $('download').href=draftUrl;$('download').download=filename;phase='result';sync();
    note((mesh.indices.length/3).toLocaleString()+' triangles · '+height+' cm · '+(file.size/1048576).toFixed(1)+' MB '+motionSummary());
    try{
      release=renderModel($('model'),mesh,atlas,playback,mode==='object'?previewTools:null);
      if(playback){$('playScan').hidden=false;updatePlayLabel()}
    }catch(e){note(e.message)}
  }catch(e){phase='views';note(e.message)}
  finally{worker?.terminate();busy=false;sync()}
}
function updatePlayLabel(){$('playScan').textContent=playback.playing?'Pause animation':'Play animation'}
$('playScan').onclick=()=>{
  if(!playback)return;
  playback.playing=!playback.playing;playback.update?.();updatePlayLabel();
};
const isPuzzle=new URL(location.href).searchParams.has('puzzle')&&window.parent!==window;
if(isPuzzle)$('openGlade').textContent='Use this scan in my puzzle';
$('saveShelf').onclick=async()=>{
  if(busy||!finishedFile)return;busy=true;sync();
  try{const {saveAsset}=await import('./asset-shelf.mjs');await saveAsset(finishedFile);note('Saved to your asset shelf.')}
  catch(err){note(err.message)}finally{busy=false;sync()}
};
$('openGlade').onclick=async()=>{
  if(isPuzzle&&finishedFile){window.parent.postMessage({type:'flint-puzzle-scan',file:finishedFile},location.origin);return}
  if(busy||!finishedFile)return;
  busy=true;sync();
  try{await openInGlade(finishedFile)}
  catch{note('Could not open this model in the game. Download the GLB and choose Add GLB in Maroon’s Glade.')}
  finally{busy=false;sync()}
};
$('animate').onclick=async()=>{
  if(busy||!builtScan||mode!=='person')return;
  busy=true;sync();
  try{
    const id=crypto.randomUUID();
    await storage('put',transferKey,{id,file:builtScan});
    location.assign('./acting.html#scan='+id);
  }catch{
    note(orbitPerformance?.take?'Could not transfer the scan for another take. Your animated GLB is available to download.':'Could not transfer the scan in this browser. Download the GLB and use Choose human scan in Acting Capture.');
  }finally{busy=false;sync()}
};
function outlineProblem({source,mask}){
  const b=bounds(mask,source.width,source.height);
  if(b.count<48||b.bottom-b.top<8||b.right-b.left<5)return 'The cutout is too small. Use Keep or trace the subject.';
  if(b.top<1||b.left<1||b.bottom>=source.height-1||b.right>=source.width-1)return 'The cutout touches the edge. Leave a margin around the subject or erase the remaining background.';
  return '';
}
async function writeVideoDraft(records,performance=orbitPerformance,meta=draftSettings(records.length)){
  const database=await db;
  await new Promise((resolve,reject)=>{
    const tx=database.transaction('session','readwrite'),store=tx.objectStore('session');
    records.forEach((record,i)=>store.put(record,i));
    store.put(meta,'settings');
    store.put(performance,'orbitPerformance');
    tx.oncomplete=resolve;tx.onabort=tx.onerror=()=>reject(Error('Could not save these views. Check available browser storage and try again.'));
  });
}
function showSheet(){
  if(levelCount!==16||shots.some(s=>!s))return;
  const grid=$('sheetFrames');grid.replaceChildren();let invalid=0;
  shots.forEach((shot,i)=>{
    const thumb=canvas(80,80),ctx=thumb.getContext('2d'),source=shot.source;
    const ratio=Math.min(80/source.width,80/source.height),w=Math.max(1,Math.round(source.width*ratio)),h=Math.max(1,Math.round(source.height*ratio));
    thumb.width=w;thumb.height=h;ctx.drawImage(source,0,0,w,h);
    const im=ctx.getImageData(0,0,w,h);
    for(let y=0;y<h;y++)for(let x=0;x<w;x++){
      const original=Math.floor((y+.5)*source.height/h)*source.width+Math.floor((x+.5)*source.width/w);
      if(!shot.mask[original])im.data.set([32,42,36,255],4*(y*w+x));
    }
    ctx.putImageData(im,0,0);
    const button=document.createElement('button'),label=document.createElement('span'),problem=outlineProblem(shot);
    label.textContent=angleOf(i)+'°'+(problem?' · fix':'');button.append(thumb,label);
    button.setAttribute('aria-label','Edit '+angleOf(i)+' degree outline'+(problem?', needs correction':''));
    if(problem){button.className='invalid';invalid++}
    button.onclick=()=>{$('sheetDialog').close();selected=i;review(shot);if(problem)note(problem)};
    grid.append(button);
  });
  $('sheetHint').textContent=invalid?invalid+' outlines need correction before building.':'16 angles · one full turn';
  if(motionSummary())$('sheetHint').textContent+=' · '+motionSummary();
  $('sheetBuild').disabled=!!invalid;$('sheetClose').disabled=false;
  if(!$('sheetDialog').open)$('sheetDialog').showModal();
}
$('sheetClose').onclick=()=>$('sheetDialog').close();
$('sheetDialog').oncancel=e=>{if($('sheetClose').disabled)e.preventDefault()};
$('sheetBuild').onclick=async()=>{
  if(busy||shots.some(s=>!s||outlineProblem(s)))return;
  busy=true;$('sheetBuild').disabled=$('sheetClose').disabled=true;
  for(const b of $('sheetFrames').children)b.disabled=true;
  try{
    const records=await Promise.all(shots.map(async shot=>({png:await blobOf(shot.source),mask:shot.mask,pending:false})));
    await writeVideoDraft(records);shots.forEach(s=>s.pending=false);$('sheetDialog').close();
  }catch(error){busy=false;showSheet();$('sheetHint').textContent=error.message;return}
  busy=false;await build();
};
setupOrbitVideo({
  hasViews:()=>shots.some(Boolean),
  async accept(frames,findPerson,signal,progress,committing,performance){
    let model=null;
    if(findPerson){
      progress('Loading the person outline model…');
      try{
        segmenter??=loadPoseModel('full','IMAGE',true).catch(error=>{segmenter=null;throw error});
        model=await segmenter;
      }catch{/* Background matching and manual review remain available. */}
    }
    const next=[],records=[];let detected=0;
    for(const [i,source] of frames.entries()){
      signal.throwIfAborted();progress('Preparing outline '+(i+1)+' of '+frames.length+'…');
      let mask=null;
      if(model){try{mask=personCutout(model,source)}catch{model=null}}
      if(mask)detected++;
      const shot=mask?{source,mask}:sourceShot(source);
      next.push({...shot,pending:true});records.push({png:await blobOf(source),mask:shot.mask,pending:true});
    }
    await writes;signal.throwIfAborted();committing();progress('Saving the video views…');
    // Replace the complete draft in one transaction, so a cancelled or failed
    // import cannot mix angles from different people.
    const meta={...draftSettings(records.length),levelCount:records.length,passes:[],pivot:null,grip:null,mode:'person',height:mode==='person'?$('height').value:'170'};
    await writeVideoDraft(records,performance,meta);
    mode=meta.mode;levelCount=records.length;passes=[];clearAnchors();$('height').value=meta.height;
    resetResult();orbitPerformance=performance;shots=next;selected=0;phase='views';sync();
    note('16 video views ready. '+(findPerson?'Person detected in '+detected+' of 16. ':''));
    setTimeout(showSheet,0);
  }
});
$('build').onclick=build;$('showViews').onclick=()=>select(selected);
document.addEventListener('visibilitychange',()=>{if(document.hidden){token++;closeCamera();if(phase==='camera'){phase='views';sync()}}});
window.addEventListener('pagehide',()=>{token++;closeCamera()});
sync();
(async()=>{
  try{
    const meta=await storage('get','settings');
    levelCount=meta?.levelCount===16||(!meta?.levelCount&&meta?.viewCount===16)?16:8;
    passes=meta?.mode==='object'&&Array.isArray(meta.passes)?[...new Set(meta.passes.filter(p=>Math.abs(p)===45))]:[];
    shots=Array(levelCount+passes.length*4).fill(null);
    if(meta?.mode==='object'){pivot=meta.pivot??null;grip=meta.grip??null}
    const records=await Promise.all(shots.map((_,i)=>storage('get',i)));
    if(levelCount===16)orbitPerformance=await storage('get','orbitPerformance')??null;
    if(meta){mode=meta.mode==='person'?'person':'object';$('height').value=meta.height;$('batch').checked=meta.batch===true}
    for(let i=0;i<shots.length;i++)if(records[i]){const source=await decode(records[i].png);if(records[i].mask.length===source.width*source.height)shots[i]={source,mask:records[i].mask,pending:records[i].pending===true}}
    if(shots.some(Boolean)){
      const missing=shots.findIndex(s=>!s),pending=shots.findIndex(s=>s?.pending);
      selected=missing>=0?missing:Math.max(0,pending);
      if(missing<0&&pending>=0&&shots.length===16)showSheet();
      else if(missing<0&&pending>=0)review(shots[selected]);
      else note('Your local session has been restored.');
    }
  }catch{note('Local draft storage is unavailable. Keep this tab open until you download.')}
  finally{busy=false;sync()}
})();
