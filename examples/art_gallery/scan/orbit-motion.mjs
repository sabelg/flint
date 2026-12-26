import {loadPoseModel} from './pose-model.mjs';
import {solveFrame,makeTake,product} from './rig.mjs';

export function cameraYaw(time,markers,left){
  const quarter=markers.slice(1).findIndex(end=>time<=end);
  const turns=quarter<0?4:quarter+Math.max(0,(time-markers[quarter])/(markers[quarter+1]-markers[quarter]));
  return (left?-1:1)*turns*Math.PI/2;
}

export function stabilizeOrbitFrame(frame,yaw){
  // Only the root is camera-relative. Child rotations already use parent space.
  const root=product([0,Math.sin(yaw/2),0,Math.cos(yaw/2)],frame.rotations[0]);
  // The actor is planted. A back/profile view can flip the tracker's inferred
  // facing direction, so keep only the world-space lean of the pelvis.
  const [x,y,z,w]=root;
  const heading=Math.atan2(2*(w*y+x*z),1-2*(x*x+y*y));
  frame.rotations[0]=product([0,-Math.sin(heading/2),0,Math.cos(heading/2)],root);
  // With a moving monocular camera, image-plane translation mixes camera
  // movement with the actor's movement. Keep the performance in place.
  frame.center=[0,0,0];
  return frame;
}

export async function prepareOrbitMotion(mode,markers,left,duration,signal,progress){
  if(mode==='none')return null;
  const after=mode==='after';
  const start=after?markers[4]:markers[0],end=after?duration:markers[4];
  if(end-start<.5)throw Error('Mark where the circle ends, leaving at least half a second of acting after it.');
  progress('Loading the body tracker for this video…');
  let tracker;
  try{tracker=await loadPoseModel('lite','VIDEO')}
  catch{return {issue:'Body tracking could not load. These views can still build a static scan.'}}
  if(signal.aborted){tracker.close();signal.throwIfAborted()}
  let previous=-Infinity,issue='';
  const samples=[];
  return {
    start,end,
    observe(video,time){
      if(issue||time<start-.00001||time>=end||time-previous<1/12-.00001)return;
      previous=time;
      try{
        const pose=tracker.detectForVideo(video,time*1000);
        const frame=solveFrame(pose.worldLandmarks[0],pose.landmarks[0],video.videoWidth/video.videoHeight);
        if(frame){
          if(!after)stabilizeOrbitFrame(frame,cameraYaw(time,markers,left));
          samples.push({...frame,time});
        }
      }catch{issue='Body tracking stopped during this clip.'}
    },
    finish(){
      try{
        const take=makeTake(samples);
        take.poseModel='lite';take.captureMode=after?'fixed-camera acting':'walkaround';
        const partial=issue||take.dropped||take.frames.at(-1).time<.85*(end-start);
        return {take,issue:partial?'The clip uses the continuous section with reliable tracking.':''};
      }catch{return {issue:issue||'Too little body motion was trackable. You can build the static scan and record another take.'}}
    },
    close(){tracker.close()}
  };
}
