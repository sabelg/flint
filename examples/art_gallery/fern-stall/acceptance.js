const get=id=>document.getElementById(id);
async function read(path){
  const res=await fetch("review/"+path);
  if(!res.ok)throw Error("Could not load "+path);
  return res.json();
}
async function imageData(path){
  const image=new Image();image.src="review/"+path;await image.decode();
  const canvas=document.createElement("canvas");canvas.width=image.width;canvas.height=image.height;
  const ctx=canvas.getContext("2d");ctx.drawImage(image,0,0);
  return ctx.getImageData(0,0,canvas.width,canvas.height);
}
async function setup(){
  const [marks,reference,before,after,refMask,beforeMask,afterMask,lights,aligned,displaced,subtle]=await Promise.all([
    read("regions.json"),imageData("approved/front.png"),imageData("rail-repair/before/candidate.png"),
    imageData("rail-repair/after/candidate.png"),imageData("approved/front-mask.png"),
    imageData("rail-repair/before/mask.png"),imageData("rail-repair/after/mask.png"),
    read("light-study/report.json"),read("holdout/reconstruction/report.json"),read("holdout/depth-error/report.json"),read("holdout/subtle-error/report.json")
  ]);
  const canvas=get("mark"),ctx=canvas.getContext("2d"),other=get("pixels").getContext("2d");
  for(const r of marks.regions)get("region").add(new Option(r.name,r.name));
  const active=()=>marks.regions[get("region").selectedIndex];
  function paint(){
    ctx.putImageData(reference,0,0);
    const repaired=get("repairState").value==="after",frame=repaired?after:before,mask=repaired?afterMask:beforeMask;
    const out=new ImageData(new Uint8ClampedArray(frame.data),frame.width,frame.height);
    let summary,all=true;
    for(const r of marks.regions){
      const [x,y,right,bottom]=r.box;let changed=0,union=0,inter=0;
      for(let j=y;j<bottom;j++)for(let i=x;i<right;i++){
        const n=4*(j*frame.width+i),a=refMask.data[n]>0,b=mask.data[n]>0;
        inter+=Number(a&&b);union+=Number(a||b);
        if(Math.max(...[0,1,2].map(k=>Math.abs(frame.data[n+k]-reference.data[n+k])))<=marks.channelTolerance)continue;
        changed++;out.data.set([255,65,70],n);
      }
      const fraction=changed/((right-x)*(bottom-y)),iou=union?100*inter/union:100;
      const pass=fraction<=r.maxChangedFraction && iou>=(r.minimumIoUPct??96);
      all=all&&pass;
      if(r===active())summary=r.name+" · "+(pass?"Pass":"Fail")+" · "+changed+" changed pixels ("+(100*fraction).toFixed(1)+"%) · "+iou.toFixed(1)+"% silhouette overlap.";
      ctx.strokeStyle=r===active()?"#ffdf66":"#a6d1b6";ctx.lineWidth=r===active()?3:1;
      ctx.strokeRect(x,y,right-x,bottom-y);
    }
    other.putImageData(out,0,0);get("partResult").textContent=summary;
    get("verdict").textContent=all?"All marked parts pass":"Part check failed";
  }
  get("region").onchange=get("repairState").onchange=paint;
  const point=e=>{const r=canvas.getBoundingClientRect();return [
    Math.max(0,Math.min(canvas.width,Math.round((e.clientX-r.x)/r.width*canvas.width))),
    Math.max(0,Math.min(canvas.height,Math.round((e.clientY-r.y)/r.height*canvas.height)))];};
  let start=null;
  canvas.onpointerdown=e=>{start=point(e);canvas.setPointerCapture(e.pointerId);};
  canvas.onpointermove=e=>{if(!start)return;const end=point(e);
    if(Math.abs(start[0]-end[0])<2||Math.abs(start[1]-end[1])<2)return;
    active().box=[Math.min(start[0],end[0]),Math.min(start[1],end[1]),Math.max(start[0],end[0]),Math.max(start[1],end[1])];paint();};
  canvas.onpointerup=canvas.onpointercancel=()=>{start=null;};
  get("exportRegions").onclick=()=>{
    const a=document.createElement("a"),url=URL.createObjectURL(new Blob([JSON.stringify(marks,null,2)],{type:"application/json"}));
    a.href=url;a.download="fern-regions.json";a.click();setTimeout(()=>URL.revokeObjectURL(url),3000);
  };
  function light(){
    const rig=get("rig").value,name=get("finishStudy").value;
    get("stillPair").hidden=rig==="sweep";get("movingPair").hidden=rig!=="sweep";
    if(rig==="sweep")get("sweepFrame").src="review/light-study/sweep-pair-"+name+".webp";
    else{
      get("lightOriginal").src="review/light-study/"+rig+"-authored.webp";
      get("lightEdit").src="review/light-study/"+rig+"-"+name+".webp";
    }
    const rows=lights.records.filter(r=>r.rig===rig&&r.finish===name);
    get("lightScore").textContent="Maximum mean RGB change on the control: "+Math.max(...rows.map(r=>r.controlMeanDelta)).toFixed(2)+" / 255 across "+rows.length+" matched light position"+(rows.length===1?".":"s.");
  }
  function held(){
    const mode=get("holdout").value,report=({"reconstruction":aligned,"depth-error":displaced,"subtle-error":subtle})[mode],crate=report.objects.find(o=>o.id==="crate-2");
    if(get("holdCamera").value==="front"){
      const obs=report.sourceView.find(o=>o.id==="crate-2");
      get("heldImage").src="review/holdout/"+mode+"/front.webp";
      get("heldResult").textContent="Original view · Crate box overlap "+(obs.boxIoU*100).toFixed(1)+"% (minimum "+(report.sourceMinIoU*100).toFixed(0)+"%).";
      return;
    }
    get("heldImage").src="review/holdout/"+mode+"/overlay.webp";
    get("heldResult").textContent=(report.passed?"Pass":"Fail")+" · Crate centre error "+crate.centreErrorPx.toFixed(1)+" px (limit "+report.maxCentreErrorPx+" px) · "+(crate.boxIoU*100).toFixed(1)+"% box overlap.";
  }
  get("rig").onchange=get("finishStudy").onchange=light;get("holdCamera").onchange=get("holdout").onchange=held;
  get("region").value="cage";paint();light();held();
}
setup().catch(error=>get("status").textContent=error.message);
