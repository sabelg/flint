import {adjustTake,patchTake} from './take-edit.mjs';
import {maroonRig} from './maroon-take.mjs';
import {setupModelTransfer} from './send-model.mjs';
import {openInGlade,transferredScan} from './scan-transfer.mjs';
import {loadPoseModel} from './pose-model.mjs';
import {joints,solveFrame,makeTake,posed} from './rig.mjs';
import {readScan,actingGLB,setActorHeight} from './acting-asset.mjs';

const $=id=>document.getElementById(id);
const video=$('footage'),canvas=$('bones'),ctx=canvas.getContext('2d');
const modelNames={lite:'Lite',full:'Full'};
const modelHint={
  auto:'Automatic uses Lite for the camera and Full for saved videos.',
  lite:'Lite has a smaller download and is suited to live recording.',
  full:'Full uses a larger body model. Saved videos can be processed at the device’s own pace.'
};
$('quality').onchange=()=>{$('qualityHint').textContent=modelHint[$('quality').value]};
let characterLoading=false,maroon=null,previousTake=null,previewTake=null;
function updateRetarget(){
  previewTake=take?adjustTake(take,Number($('spread').value),!maroon&&$('floorLock').checked):null;
}
$('spread').oninput=$('floorLock').onchange=updateRetarget;
let session=null,take=null,scan=null,side=false,playing=false,playStart=0,seek=0,exporting=false;
const status=s=>{if($('status').textContent!==s)$('status').textContent=s};
function actingFile(){
  const bytes=maroon?maroon.exportTake(previewTake,$('floorLock').checked):actingGLB(previewTake,scan);
  const value=$('targetHeight').value,metres=value===''?null:Number(value)/100;
  return new File([setActorHeight(bytes,metres)],'flint-acting.glb',{type:'model/gltf-binary'});
}
const updateTransfer=setupModelTransfer(actingFile);
function controls(){
  updateTransfer?.(take&&!session&&!exporting&&!characterLoading);
  const busy=!!session||exporting;
  for(const id of ['camera','lens','quality','delay','clip','mesh','remove'])$(id).disabled=busy;
  $('count').hidden=session?.phase!=='countdown';$('transport').hidden=!session;
  $('record').hidden=session?.phase!=='ready';
  $('stop').hidden=!session;$('stop').textContent=['recording','importing'].includes(session?.phase)?'Finish take':'Cancel';
  $('repairTake').hidden=!take||busy;$('undoPatch').hidden=!previousTake;
  $('maroon').disabled=busy||characterLoading;$('redoCamera').disabled=$('redoFile').disabled=busy;
  $('takeDraft').hidden=!take||busy;
  $('playback').hidden=!take||busy;$('orbit').hidden=!!session;
  $('openGlade').hidden=$('export').hidden=!take;
  $('openGlade').disabled=$('export').disabled=busy||characterLoading;$('remove').hidden=!scan&&!maroon;
  $('view').textContent=session?'Camera view':take?'Take preview':'Body rig';
  $('label').textContent=session?(session.phase==='importing'?'Imported video':'Live camera'):(side?'Side view':'Front view');
  $('orbit').textContent=side?'Front view':'Side view';
  $('play').textContent=playing?'Pause':'Play';
}
// Store a single skeletal take. Camera frames and character files stay outside this database.
let savedTake=null;
const draftDatabase=new Promise((resolve,reject)=>{
  const open=indexedDB.open('flint-acting',1);
  open.onupgradeneeded=()=>open.result.createObjectStore('takes');
  open.onsuccess=()=>resolve(open.result);
  open.onerror=()=>reject(open.error);
  open.onblocked=()=>reject(Error('Local storage is busy.'));
});
async function accessDraft(mode,action){
  const db=await draftDatabase;
  return new Promise((resolve,reject)=>{
    const tx=db.transaction('takes',mode),request=action(tx.objectStore('takes'));
    tx.oncomplete=()=>resolve(request.result);
    tx.onabort=()=>reject(tx.error||Error('Local storage was interrupted.'));
  });
}
function setTake(next,autoplay){
  take=next;seek=0;playing=autoplay;playStart=performance.now();
  const end=take.frames.at(-1).time;
  $('time').max=end;$('repairStart').max=$('repairEnd').max=end;
  const issues=take.issues??[],issue=issues[0];$('repairStart').value=issue?.start.toFixed(2)??0;$('repairEnd').value=issue?.end.toFixed(2)??end.toFixed(2);
  $('trackingIssues').textContent=issues.length?issues.map(i=>i.joint+' '+i.start.toFixed(1)+'–'+i.end.toFixed(1)+' s').join(' · '):'Choose the interval to replace. The motion outside it is preserved.';
  updateRetarget();
}
async function saveDraft(current){
  $('draftStatus').textContent='Saving this take…';
  try{
    await accessDraft('readwrite',store=>store.put(current,'latest'));
    savedTake=current;
    if(take===current)$('draftStatus').textContent='Motion saved on this device.';
  }catch{
    if(take===current)$('draftStatus').textContent='Local save unavailable. Download your take before leaving.';
  }
}
async function restoreDraft(){
  try{
    const saved=await accessDraft('readonly',store=>store.get('latest'));
    if(!saved||take||!Array.isArray(saved.frames)||saved.frames.length<3||saved.frames[0].rotations?.length!==joints.length)return;
    savedTake=saved;setTake(saved,false);
    $('draftStatus').textContent='Last motion take restored from this device.';controls();
  }catch{/* Capture and download also work when local storage is unavailable. */}
}
$('discard').onclick=async()=>{
  if(!take||session||exporting||!confirm('Discard the current take and its saved motion on this device?'))return;
  const current=take;
  try{await accessDraft('readwrite',store=>store.delete('latest'))}
  catch{
    // Motion can still be discarded from memory if its original save failed.
    if(savedTake){
      $('draftStatus').textContent='Could not delete the saved motion. Try again.';return;
    }
  }
  savedTake=null;
  if(take===current){previousTake=null;previewTake=null;take=null;playing=false;seek=0;$('draftStatus').textContent='';status('Take discarded.');controls()}
};
function stopSession(){
  const old=session;if(!old)return;
  session=null;old.abort.abort();old.stream?.getTracks().forEach(t=>t.stop());
  video.pause();video.srcObject=null;video.removeAttribute('src');video.load();video.hidden=true;
  if(old.url)URL.revokeObjectURL(old.url);
  old.tracker?.close();controls();
}
function finish(reason=''){
  const s=session;if(!s)return;
  stopSession();
  if(!['importing','recording'].includes(s.phase)){status(reason||'Capture closed.');return}
  try{
    let next=makeTake(s.samples,true);next.poseModel=s.model;
    if(s.patch){next=patchTake(s.patch.source,next,s.patch.start,s.patch.end);previousTake=s.patch.source}
    else previousTake=null;
    setTake(next,!document.hidden);void saveDraft(next);
    status((reason?reason+' ':'')+modelNames[s.model]+' · '+take.frames.length+' tracked frames · '+take.frames.at(-1).time.toFixed(1)+' s. '+(take.dropped?'Kept the longest tracked section. ':'')+'Review the motion and download your take.');
  }catch(error){status((reason?reason+' ':'')+error.message)}
  controls();
}
function waitEvent(target,event,signal){
  return new Promise((resolve,reject)=>{
    const timeout=setTimeout(()=>fail(),15000);
    const tidy=()=>{clearTimeout(timeout);target.removeEventListener(event,ok);target.removeEventListener('error',fail);signal.removeEventListener('abort',fail)};
    const ok=()=>{tidy();resolve()},fail=()=>{tidy();reject(Error('Video could not be read. Try an MP4 or WebM clip.'))};
    if(signal.aborted){fail();return}
    target.addEventListener(event,ok,{once:true});target.addEventListener('error',fail,{once:true});signal.addEventListener('abort',fail,{once:true});
  });
}
async function begin(file,patch=null){
  if(session)return;
  const s={phase:'loading',patch,abort:new AbortController(),samples:[],marks:null,clock:0,last:-1};
  const preference=$('quality').value;
  s.model=preference==='auto'?(file?'full':'lite'):preference;
  session=s;playing=false;controls();status('Loading the '+modelNames[s.model]+' body tracker…');
  try{
    let engine;
    try{engine=await loadPoseModel(s.model,'VIDEO')}
    catch(error){
      if(session!==s)return;
      if(preference!=='auto'||s.model!=='full')throw error;
      s.model='lite';status('Full could not load. Trying Lite…');
      engine=await loadPoseModel(s.model,'VIDEO');
    }
    if(session!==s){engine.close();return} s.tracker=engine;
    if(file){
      status('Reading the video…');s.url=URL.createObjectURL(file);
      const loaded=waitEvent(video,'loadeddata',s.abort.signal);video.src=s.url;video.load();await loaded;
    }else{
      if(!navigator.mediaDevices?.getUserMedia)throw Error('Camera access is unavailable. Choose a video instead.');
      status('Opening camera…');
      const stream=await navigator.mediaDevices.getUserMedia({audio:false,video:{facingMode:{ideal:$('lens').value},width:{ideal:640},height:{ideal:480}}});
      if(session!==s){stream.getTracks().forEach(t=>t.stop());return}
      s.stream=stream;
      stream.getVideoTracks()[0].addEventListener('ended',()=>{
        if(session===s)finish('Camera disconnected.');
      },{signal:s.abort.signal});
      video.srcObject=stream;await video.play();
    }
    if(session!==s)return;
    video.hidden=false;s.phase=file?'importing':'ready';controls();
    if(file){
      status('Tracking the performance with '+modelNames[s.model]+'…');
      if(Number.isFinite(video.duration)&&video.duration>0){
        const limit=Math.min(60,video.duration);
        for(let i=0;i/12<limit&&session===s;i++){
          const time=i/12;
          if(i){const moved=waitEvent(video,'seeked',s.abort.signal);video.currentTime=time;await moved}
          if(session!==s)return;
          sample(s,time);await new Promise(resolve=>setTimeout(resolve,0));
        }
        if(session===s)finish();
      }else{
        s.realtime=true;await video.play();
      }
    }else status('Position the actor, then tap Record acting for a '+$('delay').value+'-second countdown.');
  }catch(error){
    if(session!==s)return;
    stopSession();
    status(error.name==='NotAllowedError'?'Camera permission was declined. Choose a video or allow camera access in Chrome.':
      'Could not start or finish capture. '+error.message+' Check the connection when loading the tracker.');
  }
}
function sample(s,time){
  // Temporal filters should follow the recorded motion even when inference is slower than playback.
  const timestamp=s.phase==='importing'?time*1000:performance.now();
  const result=s.tracker.detectForVideo(video,timestamp);
  s.marks=result.landmarks[0];s.clock=time;
  const frame=solveFrame(result.worldLandmarks[0],s.marks,video.videoWidth/video.videoHeight);
  if(frame&&['recording','importing'].includes(s.phase))s.samples.push({...frame,time});
  if(s.phase==='recording'&&s.found!==!!frame){
    status(frame?'Recording body motion.':'Tracking lost. Bring the actor back into frame.');s.found=!!frame;
  }
}
function line(a,b,color,width){
  ctx.strokeStyle=color;ctx.lineWidth=width;ctx.lineCap='round';ctx.beginPath();ctx.moveTo(...a);ctx.lineTo(...b);ctx.stroke();
}
const limbs=[[11,12],[11,23],[12,24],[23,24],[11,13],[13,15],[12,14],[14,16],[23,25],[25,27],[27,31],[24,26],[26,28],[28,32]];
function draw(now){
  const w=canvas.clientWidth,h=canvas.clientHeight;
  if(canvas.width!==w||canvas.height!==h){canvas.width=w;canvas.height=h}
  ctx.clearRect(0,0,w,h);
  if(session){
    const s=session;
    if(s.phase==='countdown'){
      const left=Math.ceil((s.start-performance.now())/1000);
      if(left>0){$('count').textContent=left;status('Recording in '+left+'…')}
      else{s.phase='recording';s.start=now;s.last=-1;controls()}
    }
    if(video.readyState>=2&&!video.hidden&&(s.phase==='ready'||s.phase==='recording'||s.realtime)){
      const time=s.realtime?video.currentTime:s.phase==='recording'?(now-s.start)/1000:0;
      if(time>=60||video.ended){finish();return}
      if(now-s.last>=66&&s.videoTime!==video.currentTime){
        s.last=now;s.videoTime=video.currentTime;sample(s,time);
      }
    }
    const scale=Math.min(w/video.videoWidth,h/video.videoHeight);
    const point=p=>[(w-video.videoWidth*scale)/2+p.x*video.videoWidth*scale,(h-video.videoHeight*scale)/2+p.y*video.videoHeight*scale];
    if(s.marks)for(const [a,b] of limbs)if(s.marks[a].visibility>.35&&s.marks[b].visibility>.35)line(point(s.marks[a]),point(s.marks[b]),'#dbfc88',3);
    $('clock').textContent=s.clock.toFixed(1)+' s';
  }else{
    let points=joints.map(j=>j[2]);
    if(take){
      if(playing)seek=((now-playStart)/1000)%take.frames.at(-1).time;
      const i=take.frames.findIndex(f=>f.time>=seek);
      const frame=previewTake.frames[i<0?take.frames.length-1:i];points=maroon?maroon.pose(frame,$('floorLock').checked).points:posed(frame);$('time').value=seek;
    }
    const size=Math.min(h*.87,w*.86),project=([x,y,z])=>[w/2+(side?z:x)*size,h*.93-y*size];
    const center=points[0][side?2:0];const adjusted=p=>{const xy=project(p);xy[0]-=center*size;return xy};
    line([w*.13,h*.93],[w*.87,h*.93],'#779085',1);
    for(let i=1;i<joints.length;i++)line(adjusted(points[joints[i][1]]),adjusted(points[i]),i>=12?'#83bbad':'#ddf6b5',4);
    for(const p of points){const [x,y]=adjusted(p);ctx.beginPath();ctx.arc(x,y,3,0,Math.PI*2);ctx.fillStyle='#ebf2dc';ctx.fill()}
    $('clock').textContent=seek.toFixed(1)+' s';
  }
}
function repaint(now){
  try{draw(now)}catch(error){finish('Tracking stopped. '+error.message)}
  requestAnimationFrame(repaint);
}
function repair(file){
  if(!take||session)return;
  const start=Number($('repairStart').value),end=Number($('repairEnd').value);
  if(!(start>=0&&end<=take.frames.at(-1).time+.011&&end-start>=.25)){status('Choose at least 0.25 seconds within the current take.');return}
  begin(file,{source:take,start,end:Math.min(end,take.frames.at(-1).time)});
}
$('redoCamera').onclick=()=>repair(null);
$('redoFile').onchange=e=>{const file=e.target.files[0];e.target.value='';if(file)repair(file)};
$('undoPatch').onclick=()=>{if(!previousTake||session)return;const restored=previousTake;previousTake=null;setTake(restored,false);void saveDraft(restored);controls()};
$('camera').onclick=()=>begin(null);
$('clip').onchange=e=>{const f=e.target.files[0];e.target.value='';if(f)begin(f)};
$('record').onclick=()=>{if(session?.phase!=='ready')return;session.phase='countdown';session.start=performance.now()+Number($('delay').value)*1000;$('count').textContent=$('delay').value;session.clock=0;controls()};
$('stop').onclick=()=>finish();
$('orbit').onclick=()=>{side=!side;controls()};
$('play').onclick=()=>{playing=!playing;playStart=performance.now()-seek*1000;controls()};
$('time').oninput=e=>{seek=+e.target.value;playing=false;controls()};
let selectionVersion=0;
function localScanId(){return new URLSearchParams(location.hash.slice(1)).get('scan')}
function detachLocalScan(){
  const id=localScanId();
  if(!id)return;
  history.replaceState(history.state,'',location.pathname+location.search);
  transferredScan(id,true).catch(()=>{});
}
async function selectCharacter(file,name,version){
  if(file.size>48*1024*1024)throw Error('Choose a Flint scan smaller than 48 MB.');
  const next=readScan(await file.arrayBuffer());
  if(version!==selectionVersion)return false;
  maroon=null;scan=next;updateRetarget();$('character').textContent=name;controls();
  return true;
}
async function restoreLocalScan(){
  const id=localScanId();if(!id)return;
  const version=++selectionVersion;characterLoading=true;controls();
  try{
    const file=await transferredScan(id);
    if(version!==selectionVersion)return;
    if(!file)throw Error('This scan is no longer saved in this browser. Choose its GLB or open it again from the scanner.');
    await selectCharacter(file,'Your person scan',version);
  }catch(error){if(version===selectionVersion)status(error.message)}
  finally{if(version===selectionVersion){characterLoading=false;controls()}}
}
$('mesh').onchange=async e=>{
  const file=e.target.files[0];e.target.value='';if(!file)return;
  const version=++selectionVersion;characterLoading=true;controls();
  try{
    if(await selectCharacter(file,file.name,version)){detachLocalScan();status('Human scan selected for export.')}
  }catch(error){if(version===selectionVersion)status(error.message)}
  finally{if(version===selectionVersion){characterLoading=false;controls()}}
};
$('maroon').onclick=async()=>{
  const version=++selectionVersion;characterLoading=true;controls();
  try{
    const response=await fetch('./deepsong-assets/Base.glb');if(!response.ok)throw Error('Maroon could not be loaded.');
    const rig=maroonRig(await response.arrayBuffer());if(version!==selectionVersion)return;
    detachLocalScan();scan=null;maroon=rig;updateRetarget();$('character').textContent='Maroon';
  }catch(err){if(version===selectionVersion)status(err.message)}finally{if(version===selectionVersion){characterLoading=false;controls()}}
};
$('remove').onclick=()=>{
  selectionVersion++;characterLoading=false;detachLocalScan();maroon=null;scan=null;updateRetarget();$('character').textContent='Studio mannequin';controls();
};
restoreLocalScan();
$('openGlade').onclick=()=>finishExport(true);
$('export').onclick=()=>finishExport(false);
async function finishExport(playInGlade){
  if(!take||exporting||characterLoading)return;exporting=true;controls();status('Binding the character and writing the animation…');
  try{await new Promise(resolve=>setTimeout(resolve,30));
    const file=actingFile();
    if(playInGlade){
      try{await openInGlade(file)}
      catch{status('Could not open this take in the game. Download the animated GLB and choose Add GLB in Maroon’s Glade.')}
      return;
    }
    const url=URL.createObjectURL(file);
    const a=document.createElement('a');a.href=url;a.download=file.name;document.body.append(a);a.click();a.remove();
    setTimeout(()=>URL.revokeObjectURL(url),30000);status('Animated GLB ready. The animation clip is named Acting.');
  }catch(error){status(error.message)}finally{exporting=false;controls()}
}
document.addEventListener('visibilitychange',()=>{if(document.hidden&&session)finish('Capture interrupted.');});
addEventListener('pagehide',()=>{if(session)finish('Capture interrupted.');});
restoreDraft();
controls();requestAnimationFrame(repaint);
