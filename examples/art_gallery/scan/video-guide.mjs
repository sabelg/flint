// Pixel and landmark checks are advisory. The operator confirms camera angles.
import {loadPoseModel} from './pose-model.mjs';

const advice={
  dark:'Add light in front of the person.',
  bright:'Move away from glare or lower the exposure.',
  missing:'Point the camera at one person, head to toe.',
  edge:'Step back and leave space around the head, hands and shoes.',
  small:'Move closer while keeping both feet in view.',
  joints:'Keep shoulders, hips, hands and feet visible.',
  drifting:'Slow down. Keep the person centered and stay the same distance away.',
  ready:'Full body in frame. Keep the phone level.',
  loading:'Checking light. Body tracking is loading…',
  offline:'Check the head and feet yourself. Body tracking is unavailable.'
};
export function assessFrame(light,points,state){
  if(light<38)return 'dark';
  if(light>235)return 'bright';
  if(state!=='loaded')return state;
  if(!points?.length)return 'missing';
  const anchors=[0,11,12,23,24,27,28,15,16];
  const visible=i=>points[i]&&(points[i].visibility??1)>.45;
  if(anchors.some(i=>visible(i)&&(points[i].x<.035||points[i].x>.965||points[i].y<.035||points[i].y>.965)))return 'edge';
  if(anchors.some(i=>!visible(i)))return 'joints';
  const span=Math.max(points[27].y,points[28].y)-points[0].y;
  return span<.42?'small':'ready';
}
export function framingChange(points,time,previous){
  const chest=(points[11].y+points[12].y)/2,hips=(points[23].y+points[24].y)/2;
  const current={x:(points[23].x+points[24].x)/2,y:(chest+hips)/2,size:Math.abs(hips-chest),time};
  const dt=previous?(time-previous.time)/1000:0;
  const drift=dt>.15&&dt<1.8&&(Math.hypot(current.x-previous.x,current.y-previous.y)>.26*dt||
    Math.abs(Math.log(Math.max(.01,current.size)/Math.max(.01,previous.size)))>.42*dt);
  return {current,drift};
}
export const frameAdvice=code=>advice[code];

// Keep inference small and infrequent so video recording has priority on phones.
export function frameInspector(){
  const input=document.createElement('canvas'),ctx=input.getContext('2d',{willReadFrequently:true});
  let model=null,state='loading',closed=false;
  const ready=loadPoseModel('lite','IMAGE').then(loaded=>{
    if(closed){loaded.close();return}
    model=loaded;state='loaded';
  },()=>{state='offline'});
  return {
    ready,
    inspect(video){
      if(!video.videoWidth||video.readyState<2)return null;
      const scale=Math.min(1,320/Math.max(video.videoWidth,video.videoHeight));
      const w=Math.max(1,Math.round(video.videoWidth*scale)),h=Math.max(1,Math.round(video.videoHeight*scale));
      if(input.width!==w||input.height!==h){input.width=w;input.height=h}
      ctx.drawImage(video,0,0,w,h);
      let points;
      if(model){
        try{points=model.detect(input).landmarks[0]}catch{model.close();model=null;state='offline'}
      }
      const data=ctx.getImageData(0,0,w,h).data;
      // Meter the torso when tracked, otherwise the middle of the picture.
      const hips=points?.[23],shoulder=points?.[12];
      const cx=hips&&shoulder?(hips.x+shoulder.x)/2:.5,cy=hips&&shoulder?(hips.y+shoulder.y)/2:.5;
      const midX=Math.floor(Math.max(.1,Math.min(.9,cx))*w),midY=Math.floor(Math.max(.1,Math.min(.9,cy))*h);
      let sum=0,n=0;
      for(let y=Math.max(0,midY-Math.ceil(h*.07));y<Math.min(h,midY+Math.ceil(h*.07));y+=3){
        for(let x=Math.max(0,midX-Math.ceil(w*.07));x<Math.min(w,midX+Math.ceil(w*.07));x+=3){
          const i=(y*w+x)*4;sum+=(data[i]*.21+data[i+1]*.72+data[i+2]*.07);n++;
        }
      }
      return {code:assessFrame(sum/n,points,state),points,tracker:state};
    },
    close(){closed=true;model?.close();model=null}
  };
}
export function drawLandmarks(canvas,video,points){
  const ctx=canvas.getContext('2d');
  if(canvas.width!==video.videoWidth||canvas.height!==video.videoHeight){
    canvas.width=video.videoWidth;canvas.height=video.videoHeight;
  }
  ctx.clearRect(0,0,canvas.width,canvas.height);
  if(!points)return;
  const visible=i=>(points[i]?.visibility??0)>.5;
  ctx.strokeStyle='rgba(212,255,144,.83)';ctx.lineWidth=Math.max(2,canvas.height/230);ctx.lineCap='round';
  ctx.beginPath();
  for(const [a,b] of [[11,12],[11,23],[12,24],[23,24],[11,13],[13,15],[12,14],[14,16],[23,25],[25,27],[24,26],[26,28]]){
    if(!visible(a)||!visible(b))continue;
    ctx.moveTo(points[a].x*canvas.width,points[a].y*canvas.height);
    ctx.lineTo(points[b].x*canvas.width,points[b].y*canvas.height);
  }
  ctx.stroke();
}
export function reportText(samples){
  if(!samples.length)return 'No frames checked yet.';
  const good=samples.filter(s=>s.code==='ready').length;
  const unavailable=samples.every(s=>['loading','offline'].includes(s.tracker??s.code));
  return unavailable?'Body tracking was unavailable for these checks. Review the video before building.':
    good+' of '+samples.length+' sampled frames had usable lighting and full-body tracking.';
}
