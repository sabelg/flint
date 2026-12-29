const get=id=>document.getElementById(id);
const base="review/";
async function read(path){
  const response=await fetch(base+path);
  if(!response.ok)throw Error("Could not load "+path);
  return response.json();
}
async function start(){
  const [identity,report,room]=await Promise.all([
    read("approved/identity.json"),read("comparison/report.json"),read("herbarium/evidence.json")]);
  const labels={fine:"Full-detail mesh",lean:"Lower-detail mesh",polished:"Polished brass"};
  const percent=n=>(100*n).toFixed(1)+"%";
  get("size").textContent=identity.dimensionsMetres.map(x=>(x*100).toFixed(1)).join(" × ")+" cm";
  function compare(){
    const camera=get("camera").value,name=get("candidate").value;
    get("anchor").src=base+(camera==="mobile"?"approved/mobile.png":"approved/"+camera+".png");
    get("revision").src=base+"comparison/"+name+"-"+camera+".webp";
    get("variant").textContent=labels[name];
  }
  get("camera").onchange=get("candidate").onchange=compare;
  for(const row of report.candidates){
    const views=Object.values(row.views),tr=get("rows").insertRow();
    const metrics=[labels[row.name]??row.name,(row.bytes/1024).toFixed(1)+" KiB",
      (row.acquisitionSeconds*1000).toFixed(1)+" ms",row.quotedCredits+" credits",
      percent(Math.min(...views.map(v=>v.silhouetteIoU))),percent(Math.min(...views.map(v=>v.appearance))),
      row.mobileFrameMedianMs+" ms",row.passed?"Pass":"Review"];
    metrics.forEach(value=>tr.insertCell().textContent=value);
  }
  for(const [i,o] of room.objects.entries())get("object").add(new Option(o.asset,i));
  function show(){
    const mode=get("photo").value,o=room.objects[get("object").selectedIndex],box=get("box");
    get("roomImage").src=base+"herbarium/"+(mode==="rebuilt"?"reconstruction.webp":room[mode]);
    box.hidden=mode==="cleanPlate";
    const [x,y,r,b]=mode==="rebuilt"?o.predictedBoundsPx:o.boundsPx,[w,h]=room.viewport;
    Object.assign(box.style,{left:percent(x/w),top:percent(y/h),width:percent((r-x)/w),height:percent((b-y)/h)});
    get("detail").textContent=o.support.split("/").pop()+" · "+o.materials.join(", ")+". Visible: "+o.observed+". Inferred: "+o.inferred+". Projected box overlap: "+percent(o.boxIoU)+".";
  }
  get("photo").onchange=get("object").onchange=show;
  compare();show();
}
start().catch(error=>get("status").textContent=error.message);
