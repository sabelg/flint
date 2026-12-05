// Follow ordinary player input and wait for the corresponding game state before continuing.
export const routeId = "glade-creek-mill-v1";
export const frameGoalMs = 33;
const beforeSwitch = [
  {x:-4,z:3.3}, {x:-2.45,z:3.3,action:"Lift"}, {x:-2,z:6.35,action:"Set weight"},
  {waitFor:"bridge"}, {x:0,z:6.7}, {x:0,z:13}, {x:0,z:15,action:"Ring bell"},
  {x:-6.4,z:14.5,action:"Release ball"}, {waitFor:"mill"}, {x:-6.4,z:19.7}
];
const afterSwitch = [{x:-6.4,z:15}, {x:0,z:12.8}, {x:6.4,z:13}, {x:6.4,z:17.5}];

export function followRoute(canvas, resumed, record) {
  const player=canvas.flintRoutePlayer;
  if(!player)throw Error("Export the Glade with the release route controls.");
  const use=canvas.ownerDocument.querySelector("#glade .use");
  const legs=resumed?afterSwitch:beforeSwitch;
  let leg=0;
  return {
    get done(){return leg===legs.length},
    step(){
      if(leg>=legs.length)return;
      const waypoint=legs[leg];
      if(waypoint.waitFor){
        if(waypoint.waitFor==="bridge" && player.bridge()<1)return;
        if(waypoint.waitFor==="mill" && player.mill()<2)return;
      }else{
        const [x,z]=player.position(),dx=waypoint.x-x,dz=waypoint.z-z,distance=Math.hypot(dx,dz);
        if(distance>.17){
          // Slow down when close so long render intervals do not overshoot the target.
          const scale=Math.max(.8,distance);
          player.move(dx/scale,dz/scale);
          return;
        }
        player.move(0,0);
        if(waypoint.action){
          if(use.disabled||use.textContent.trim()!==waypoint.action)return;
          use.click();
        }
      }
      record(waypoint.action??waypoint.waitFor??[waypoint.x,waypoint.z]);
      leg++;
    }
  };
}

// Sample the composited image on black, including partially transparent pixels.
export function classifyFrame(data){
  let dark=0,empty=0;
  for(let i=0;i<data.length;i+=4){
    const alpha=data[i+3];
    if(alpha<8)empty++;
    else if(Math.max(data[i],data[i+1],data[i+2])*alpha/255<12)dark++;
  }
  const total=data.length/4;
  if(!total || empty>total*.99)return 'empty';
  return dark+empty>total*.99?'dark':'visible';
}

function validLeg(s,legs){
  const expected=legs.map(p=>p.action??p.waitFor??[p.x,p.z]);
  return s?.state==='complete' && !s.sampleError && s.walkObserved===true &&
    s.contextLosses===0 && s.nearBlackSamples===0 && s.emptySamples===0 &&
    Number.isInteger(s.pixelSamples) && s.pixelSamples>0 && Number.isInteger(s.changedSamples) &&
    s.changedSamples>0 && s.changedSamples<=s.pixelSamples &&
    Number.isFinite(s.firstMovementMs) && s.firstMovementMs>0 &&
    Number.isFinite(s.p95RenderIntervalMs) && s.p95RenderIntervalMs>0 &&
    Number.isInteger(s.frameIntervals) && s.frameIntervals>0 &&
    Number.isInteger(s.framesOver33Ms) && s.framesOver33Ms>=0 && s.framesOver33Ms<=s.frameIntervals &&
    s.slowFramePercent===Number((100*s.framesOver33Ms/s.frameIntervals).toFixed(2)) &&
    JSON.stringify(s.waypoints)===JSON.stringify(expected);
}

export function summaryOf(report){
  if(report?.route!==routeId || !Array.isArray(report.stages) || report.stages.length!==2 ||
      !Array.isArray(report.events) || report.userSawBlack!==false)return null;
  const transitions=report.events.filter(e=>e?.event==="hidden"||e?.event==="visible");
  if(transitions.length!==2 || transitions[0].event!=="hidden" || transitions[1].event!=="visible")return null;
  const [walk,resume]=report.stages;
  if(!validLeg(walk,beforeSwitch)||!validLeg(resume,afterSwitch)||
      !Number.isFinite(resume.firstVisibleSampleMs)||resume.firstVisibleSampleMs<0)return null;
  return {
    firstMovementMs:walk.firstMovementMs,p95RenderIntervalMs:walk.p95RenderIntervalMs,
    slowFramePercent:walk.slowFramePercent,resumeImageMs:resume.firstVisibleSampleMs,
    resumeMovementMs:resume.firstMovementMs,resumeP95Ms:resume.p95RenderIntervalMs
  };
}

export function comparable(a,b){
  return a?.route===b?.route && a.userAgent===b.userAgent && a.gpu===b.gpu
    && a.pixelRatio===b.pixelRatio && Array.isArray(a.viewport) && Array.isArray(b.viewport) && a.viewport.join(",")===b.viewport.join(",");
}
