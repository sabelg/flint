import {framingChange,drawLandmarks,frameAdvice,frameInspector,reportText} from './video-guide.mjs';
import {prepareOrbitMotion} from './orbit-motion.mjs';
import {canvas} from './asset.mjs';

const viewCount=16;
const $=id=>document.getElementById(id);

export function framePlan(markers,left=false){
  if(markers.length!==5||markers.some((v,i)=>!Number.isFinite(v)||v<0||(i&&v-markers[i-1]<.2))){
    throw Error('Set the five turn positions in order, at least 0.2 seconds apart.');
  }
  return Array.from({length:viewCount},(_,i)=>{
    const quarter=Math.floor(i/4),fraction=(i%4)/4;
    return {slot:left?(viewCount-i)%viewCount:i,time:markers[quarter]+fraction*(markers[quarter+1]-markers[quarter])};
  });
}

function mediaEvent(video,name,signal,timeout=15000){
  return new Promise((resolve,reject)=>{
    const timer=setTimeout(()=>end(Error('Video decoding timed out. Try a shorter MP4 or WebM.')),timeout);
    const ready=()=>end(),failed=()=>end(Error('This video could not be decoded. Try MP4 or WebM.'));
    const abort=()=>end(new DOMException('Cancelled','AbortError'));
    function end(error){
      clearTimeout(timer);video.removeEventListener(name,ready);video.removeEventListener('error',failed);signal.removeEventListener('abort',abort);
      if(error)reject(error);else resolve();
    }
    video.addEventListener(name,ready,{once:true});video.addEventListener('error',failed,{once:true});
    signal.addEventListener('abort',abort,{once:true});if(signal.aborted)abort();
  });
}
async function seek(video,time,signal){
  if(Math.abs(video.currentTime-time)<.0005&&video.readyState>=2)return;
  const done=mediaEvent(video,'seeked',signal);video.currentTime=time;await done;
}
function snapshot(video){
  const scale=Math.min(1,640/Math.max(video.videoWidth,video.videoHeight));
  const c=canvas(Math.max(1,Math.round(video.videoWidth*scale)),Math.max(1,Math.round(video.videoHeight*scale)));
  c.getContext('2d').drawImage(video,0,0,c.width,c.height);
  return c;
}

// MediaRecorder WebM may omit the seek index. Decode those takes in playback order.
async function readInOrder(video,plan,signal,onFrame,motion){
  if(video.currentTime>.015)await seek(video,0,signal);
  const frames=[];let next=0,lastTime=-1,lastProgress=performance.now();
  video.playbackRate=motion?.observe ? .65 : 1;
  try{
    await video.play();
    while(next<plan.length || (motion?.observe && video.currentTime<motion.end && !video.ended)){
      signal.throwIfAborted();
      const target=plan[next],now=video.currentTime;
      if(now!==lastTime){lastProgress=performance.now();lastTime=now}
      if(performance.now()-lastProgress>15000)throw Error('Video playback stalled. Reopen the video and try again.');
      motion?.observe?.(video,now);
      if(target && now>=target.time){
        if(next+1<plan.length&&now>=plan[next+1].time)throw Error('Playback skipped an angle. Try a slower walkaround or import a seekable MP4.');
        frames[target.slot]=snapshot(video);next++;onFrame(next);continue;
      }
      if(video.ended&&!target)break;
      if(video.ended||video.error)throw Error('The recording ends before the final view. Adjust the finish marker.');
      await new Promise(resolve=>setTimeout(resolve,16));
    }
  }finally{video.pause();video.playbackRate=1}
  return frames;
}

// Interleave orbit snapshots and pose samples along one decoded timeline.
async function readSeekable(video,plan,signal,onFrame,motion,progress){
  const frames=[];
  let viewIndex=0,sampleIndex=0;
  while(true){
    signal.throwIfAborted();
    const view=plan[viewIndex];
    const nextSample=motion?.observe?motion.start+sampleIndex/12:Infinity;
    const track=motion?.observe && nextSample<motion.end;
    if(!view&&!track)break;
    if(view&&(!track||view.time<=nextSample)){
      await seek(video,view.time,signal);signal.throwIfAborted();
      frames[view.slot]=snapshot(video);onFrame(++viewIndex);
    }else{
      await seek(video,nextSample,signal);signal.throwIfAborted();
      motion.observe(video,nextSample);sampleIndex++;
      progress('Tracking body motion · '+(nextSample-motion.start).toFixed(1)+' s');
    }
  }
  return frames;
}

export function setupOrbitVideo({hasViews,accept}){
  const dialog=$('orbitDialog'),video=$('orbitVideo'),message=text=>{$('orbitStatus').textContent=text};
  let session=null;
  const active=s=>session===s&&!s.controller.signal.aborted;
  function stopChecks(s){
    clearTimeout(s.guideTimer);s.guideTimer=null;
    s.inspector?.close();s.inspector=null;
    s.review?.abort();s.review=null;
  }
  function showCoverage(s){
    const mode=$('orbitMotion').value,end=s.markers[4];
    const marked=s.recorded&&s.checkpoints.length?s.checkpoints.length+' of 3 side and back positions marked. ':'';
    const turn=marked+'Scrub through the turn to confirm both sides and the back.';
    let act='';
    if(mode==='after'){
      if(s.duration-end<.5)act=' Set where acting starts before extracting.';
      else{
        const segment=s.checks.filter(f=>f.time>=end);
        act=segment.length?' Acting section. '+reportText(segment):' Replay the acting section to check the full body stays visible.';
      }
    }
    $('qualityCoverage').textContent=turn+act;
  }
  function showReport(s){
    const samples=s.checks;
    $('qualitySummary').textContent=reportText(samples);showCoverage(s);
    const times=$('qualityTimes');times.replaceChildren();
    // Show the first time each problem appeared, keeping recovery actions short.
    const shown=new Set();
    for(const {code,time} of samples){
      if(['ready','loading','offline'].includes(code)||shown.has(code))continue;
      shown.add(code);
      const button=document.createElement('button');
      button.textContent=time.toFixed(1)+' s · '+frameAdvice(code);
      button.onclick=()=>{video.pause();video.currentTime=Math.min(time,s.duration-.001)};
      times.append(button);
    }
  }
  function guideCamera(s){
    const inspector=frameInspector();s.inspector=inspector;
    let previous=null;
    function tick(){
      if(!active(s)||s.inspector!==inspector||!['camera','recording'].includes(s.phase))return;
      const result=inspector.inspect(video);
      if(result){
        const {points}=result;let code=result.code;
        if(code==='ready'&&(s.phase==='camera'||s.split==null)){
          const {current,drift}=framingChange(points,performance.now(),previous);
          previous=current;if(drift)code='drifting';
        }else previous=null;
        const feedback=$('guideFeedback'),text=frameAdvice(code);
        if(feedback.textContent!==text)feedback.textContent=text;
        feedback.dataset.good=String(code==='ready');
        drawLandmarks($('guideOverlay'),video,points);
        if(s.phase==='recording')s.checks.push({time:(performance.now()-s.started)/1000,code,tracker:result.tracker});
      }
      s.guideTimer=setTimeout(tick,550);
    }
    tick();
  }
  async function checkImported(s){
    const control=new AbortController(),signal=control.signal;
    s.review=control;
    const reader=document.createElement('video'),inspector=frameInspector();
    reader.muted=true;reader.playsInline=true;
    control.signal.addEventListener('abort',()=>{inspector.close();reader.removeAttribute('src');reader.load()},{once:true});
    $('qualitySummary').textContent='Checking frames from the video…';
    try{
      const ready=mediaEvent(reader,'loadeddata',signal);
      reader.src=s.url;reader.load();await ready;
      await inspector.ready;
      for(let i=0;i<16;i++){
        signal.throwIfAborted();
        const time=s.duration*i/16;
        await seek(reader,time,signal);signal.throwIfAborted();
        const result=inspector.inspect(reader);
        if(result)s.checks.push({time,code:result.code,tracker:result.tracker});
      }
      showReport(s);
    }catch{
      if(!signal.aborted)$('qualitySummary').textContent='The video check could not finish. Review the clip or try another recording.';
    }finally{
      inspector.close();reader.removeAttribute('src');reader.load();
      if(s.review===control)s.review=null;
    }
  }
  const checkpoints=['Mark first side','Mark back','Mark other side'];
  function checkpointButton(s){
    const button=$('orbitCheckpoint'),index=s.checkpoints.length;
    button.hidden=s.phase!=='recording'||s.split!=null||index>=3;
    button.textContent=checkpoints[index]??'';
  }
  function phase(s,value){
    s.phase=value;
    $('orbitMotion').disabled=!['source','camera','preview'].includes(value);
    $('orbitSplit').hidden=value!=='recording'||$('orbitMotion').value!=='after'||s.split!=null;
    const mode=$('orbitMotion').value;
    $('orbitSetSplit').hidden=mode!=='after';
    $('orbitUse').textContent=mode==='none'?'Extract 16 views':'Extract views and animation';
    $('orbitMotionHint').textContent=mode==='during'?'Keep feet planted and arms slightly apart. Small gestures work best while the camera circles.':mode==='after'?'Hold a pose for the circle. At the front, tap Start acting, hold the phone steady, and keep recording the performance. For an imported video, scrub to the end of the circle and tap Start acting here.':'Hold one pose with arms slightly apart throughout the circle.';
    $('orbitSource').hidden=!['source','preview'].includes(value);
    $('orbitSetup').hidden=value!=='preview';
    $('orbitRecord').hidden=value!=='camera';$('orbitFinish').hidden=value!=='recording';
    $('orbitClose').disabled=value==='saving';
    video.hidden=!['camera','recording','preview','extract'].includes(value);
    video.controls=value==='preview';
    const live=value==='camera'||value==='recording';
    dialog.dataset.phase=value;$('viewfinder').hidden=video.hidden;
    $('orbitIntro').hidden=value!=='source';
    $('guideFeedback').hidden=$('guideOverlay').hidden=$('cameraBadge').hidden=!live;
    $('orbitOptions').hidden=!['source','camera','preview'].includes(value);
    if(value==='camera')$('cameraBadge').textContent='Camera preview';
    checkpointButton(s);
  }
  function releaseCamera(s){
    stopChecks(s);if(s.timer)clearInterval(s.timer);
    if(s.recorder?.state==='recording')s.recorder.stop();
    s.stream?.getTracks().forEach(track=>track.stop());s.stream=null;video.srcObject=null;
  }
  function cleanup(){
    const s=session;if(!s)return;
    session=null;s.controller.abort();releaseCamera(s);
    video.pause();video.removeAttribute('src');video.load();if(s.url)URL.revokeObjectURL(s.url);
    $('orbitDownload').removeAttribute('href');
  }
  function close(){cleanup();if(dialog.open)dialog.close()}
  function open(source){
    if(session)return;
    const s={controller:new AbortController(),markers:[],checkpoints:[],checks:[],split:null};session=s;
    $('orbitDownload').hidden=true;$('orbitMotion').value='during';
    $('orbitFile').value='';$('orbitDirection').value='right';phase(s,'source');
    message('Use a steady, level circle with a little space above the head and below the feet.');
    $('qualityTimes').replaceChildren();$('qualitySummary').textContent='';
    dialog.showModal();
    if(source==='camera')$('orbitCamera').click();
    else $('orbitFile').click();
  }
  $('openOrbit').onclick=()=>open('camera');
  $('importOrbit').onclick=()=>open('file');
  $('orbitCheckpoint').onclick=()=>{
    const s=session;if(s?.phase!=='recording'||s.split!=null||s.checkpoints.length>=3)return;
    const time=(performance.now()-s.started)/1000;
    if(time-(s.checkpoints.at(-1)??0)<.2)return;
    s.checkpoints.push(time);checkpointButton(s);
  };
  $('orbitClose').onclick=close;
  dialog.oncancel=e=>{e.preventDefault();if(session?.phase!=='saving')close()};
  dialog.onclose=()=>{if(!dialog.open)cleanup()};
  function markerText(s){
    $('orbitTimes').textContent=s.markers.map(t=>t.toFixed(1)+' s').join(' · ');
  }
  function setSplit(s,time){
    if(time<1||time>s.duration-.5)throw Error('Choose the moment you returned to the front, before the acting starts.');
    const [start]=s.markers,scale=(time-start)/(s.markers[4]-start);
    const marks=s.markers.map(t=>start+(t-start)*scale);
    framePlan(marks);s.split=time;s.markers=marks;markerText(s);showCoverage(s);
    message('Walkaround ends at '+time.toFixed(1)+' s. The following movement becomes the animation.');
  }
  $('orbitMotion').onchange=()=>{
    if(session){phase(session,session.phase);if(session.phase==='preview')showCoverage(session)}
  };
  $('orbitSplit').onclick=()=>{
    const s=session;if(s?.phase!=='recording')return;
    const t=(performance.now()-s.started)/1000;
    if(t<1){message('Complete the circle before starting the performance.');return}
    s.split=t;phase(s,'recording');
  };
  $('orbitSetSplit').onclick=()=>{
    try{setSplit(session,video.currentTime)}catch(error){message(error.message)}
  };
  async function preview(s,blob,elapsed=0){
    stopChecks(s);phase(s,'loading');message('Opening video…');
    if(!elapsed){s.checks=[];s.checkpoints=[]}
    $('qualityTimes').replaceChildren();
    if(s.url)URL.revokeObjectURL(s.url);
    s.url=URL.createObjectURL(blob);s.recorded=elapsed>0;if(!s.recorded)s.split=null;
    const download=$('orbitDownload');
    download.hidden=!s.recorded;
    if(s.recorded){
      download.href=s.url;
      download.download='flint-walkaround.'+(blob.type.includes('mp4')?'mp4':'webm');
    }else download.removeAttribute('href');
    try{
      const signal=s.controller.signal,ready=mediaEvent(video,'loadeddata',signal);
      video.src=s.url;video.load();await ready;
      let duration=video.duration;
      if(!Number.isFinite(duration)&&!elapsed){
        await seek(video,1e8,signal);duration=video.duration;await seek(video,0,signal);
      }
      if(!Number.isFinite(duration))duration=elapsed;
      if(!(duration>=2))throw Error('Choose a video at least two seconds long with one complete turn.');
      s.duration=duration;
      if(s.split!=null && duration-s.split<.5)s.split=null;
      s.markers=[0,1,2,3,4].map(i=>(s.split??duration)*i/4);
      if(s.recorded){
        // Anchor each quarter the operator marked and interpolate the rest.
        const end=s.markers[4],marks=s.checkpoints.filter(t=>t<end-.2);
        const last=marks.at(-1)??0,remaining=4-marks.length;
        const proposed=[0,...marks,...Array.from({length:remaining},(_,i)=>last+(end-last)*(i+1)/remaining)];
        try{framePlan(proposed);s.markers=proposed}catch{/* Use evenly spaced angles for very short recordings. */}
      }
      $('orbitMarker').selectedIndex=0;markerText(s);phase(s,'preview');
      message('Review the video, then extract your scan views.');
      showCoverage(s);if(s.recorded)showReport(s);else void checkImported(s);
    }catch(error){if(active(s)){phase(s,'source');message(error.message)}}
  }
  $('orbitFile').onchange=e=>{
    const file=e.target.files[0];e.target.value='';if(file&&session)void preview(session,file);
  };
  $('orbitCamera').onclick=async()=>{
    const s=session;if(!s)return;
    stopChecks(s);video.pause();video.removeAttribute('src');video.load();phase(s,'loading');message('Opening rear camera…');
    try{
      if(!window.MediaRecorder||!navigator.mediaDevices?.getUserMedia)throw Error('Use the phone camera to record a video, then choose it here.');
      const stream=await navigator.mediaDevices.getUserMedia({audio:false,video:{facingMode:{ideal:'environment'},height:{ideal:720},width:{ideal:1280}}});
      if(!active(s)){stream.getTracks().forEach(t=>t.stop());return}
      s.stream=stream;video.srcObject=stream;await video.play();
      if(active(s)){
        $('guideFeedback').textContent='Checking the camera…';
        phase(s,'camera');message('Face the person from the front. Start when the whole body is in view.');
        guideCamera(s);
      }
    }catch(error){if(active(s)){releaseCamera(s);phase(s,'source');message('Camera unavailable. '+error.message+' You can choose an existing video.')}}
  };
  $('orbitRecord').onclick=()=>{
    const s=session;if(s?.phase!=='camera')return;
    try{
      const mime=['video/webm;codecs=vp8','video/mp4','video/webm'].find(t=>MediaRecorder.isTypeSupported(t));
      const recorder=new MediaRecorder(s.stream,mime?{mimeType:mime}:undefined),chunks=[];
      s.recorder=recorder;
      recorder.ondataavailable=e=>{if(e.data.size)chunks.push(e.data)};
      recorder.onstop=()=>{
        if(!active(s)||s.recorder!==recorder)return;
        const seconds=(performance.now()-s.started)/1000;
        s.recorder=null;releaseCamera(s);
        if(!chunks.length){phase(s,'source');message('Camera produced no video. Try again.');return}
        void preview(s,new Blob(chunks,{type:recorder.mimeType}),seconds);
      };
      recorder.onerror=()=>{
        if(!active(s))return;
        s.recorder=null;releaseCamera(s);phase(s,'source');message('Recording failed. Try again or choose a saved video.');
      };
      s.split=null;s.checkpoints=[];s.checks=[];s.started=performance.now();recorder.start(1000);phase(s,'recording');
      const tick=()=>{
        const seconds=Math.floor((performance.now()-s.started)/1000);
        $('cameraBadge').textContent='Recording · '+Math.floor(seconds/60)+':'+String(seconds%60).padStart(2,'0');
        const guide=s.split!=null?'Keep the phone steady while the actor performs.':
          s.checkpoints.length<3?'Walk around the person. Tap each side or back marker when you reach it.':
          $('orbitMotion').value==='after'?'Return to the front and tap Start acting.':'Return to the front and finish recording.';
        if($('orbitStatus').textContent!==guide)message(guide);
        if(seconds>=120&&recorder.state==='recording')recorder.stop();
      };
      tick();s.timer=setInterval(tick,500);
    }catch(error){releaseCamera(s);phase(s,'source');message(error.message)}
  };
  $('orbitFinish').onclick=()=>{
    const s=session;if(s?.recorder?.state==='recording'){phase(s,'loading');s.recorder.stop()}
  };
  $('orbitMarker').onchange=()=>{const s=session;if(s)video.currentTime=Math.min(s.markers[$('orbitMarker').selectedIndex],s.duration-.001)};
  $('orbitMark').onclick=()=>{
    const s=session;if(!s)return;
    const marks=s.markers.slice();marks[$('orbitMarker').selectedIndex]=Math.min(s.duration,video.currentTime);
    try{framePlan(marks);s.markers=marks;markerText(s);showCoverage(s);message('Turn position updated.')}
    catch(error){message(error.message)}
  };
  $('orbitUse').onclick=async()=>{
    const s=session;if(s?.phase!=='preview')return;
    if(hasViews()&&!confirm('Replace the current scan views with frames from this video?'))return;
    const plan=framePlan(s.markers,$('orbitDirection').value==='left'),signal=s.controller.signal;
    const progress=n=>message('Reading video frame '+n+' of '+viewCount+'…');
    let motion;
    if(s.review)showReport(s);
    stopChecks(s);phase(s,'extract');video.pause();
    try{
      motion=await prepareOrbitMotion($('orbitMotion').value,s.markers,$('orbitDirection').value==='left',s.duration,signal,message);
      signal.throwIfAborted();
      let frames=[];
      if(s.recorded)frames=await readInOrder(video,plan,signal,progress,motion);
      else frames=await readSeekable(video,plan,signal,progress,motion,message);
      const performance=motion?.finish?motion.finish():motion;
      motion?.close?.();motion=null;
      await accept(frames,$('orbitMasks').checked,signal,message,()=>phase(s,'saving'),performance);
      if(active(s))close();
    }catch(error){if(active(s)){phase(s,'preview');message(error.message)}}
    finally{motion?.close?.()}
  };
  document.addEventListener('visibilitychange',()=>{
    if(document.hidden&&session&&['camera','recording'].includes(session.phase)){
      if(session.phase==='recording')$('orbitFinish').click();else close();
    }
  });
  window.addEventListener('pagehide',close);
}
