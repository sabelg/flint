// Deterministic asset requests shared by the browser preview and the agent CLI.
const numbers={a:1,an:1,one:1,two:2,three:3,four:4,five:5,six:6,seven:7,eight:8,nine:9,ten:10};
const singular=s=>s.endsWith("es")&&/(boxes|benches)$/.test(s)?s.slice(0,-2):s.endsWith("s")?s.slice(0,-1):s;
const key=s=>s.trim().toLowerCase().replaceAll(" ","-");
export function parseBrief(input){
  if(typeof input!=="string")return input;
  let text=input.toLowerCase().trim().replace(/[.!]$/,"");
  const corridor=/(?:,?\s*(?:and )?(?:keep|leave) the aisle (?:clear|open|walkable))$/.exec(text);
  if(corridor)text=text.slice(0,corridor.index);
  const requests=text.split(/\s*,\s*|\s+and\s+(?=(?:put|set|place|add) )/).filter(Boolean).map(line=>{
    const m=/^(?:and )?(?:put|set|place|add) (?:(a|an|one|two|three|four|five|six|seven|eight|nine|ten|\d+) )?(?:(matching|identical|different|distinct) )?([a-z][a-z -]*?) (under|on top of|on|onto) (?:the )?([a-z][a-z -]*)$/.exec(line.trim());
    if(!m)throw Error("Use a count, an asset, and a support, or supply a structured furnishing brief.");
    return {asset:key(singular(m[3].replace(/^the /,""))),count:m[1]?(numbers[m[1]]??Number(m[1])):1,
      distinct:["different","distinct"].includes(m[2]),relation:m[4]==="under"?"under":"on",target:key(m[5])};
  });
  return {requests,keepAisle:!!corridor};
}

function aisleProblem(project,p,rules){
  const aisle=project.aisle;
  if(!aisle)throw Error("This project has no measured aisle.");
  const a=aisle.start,b=aisle.end,dx=b[0]-a[0],dz=b[2]-a[2];
  const t=Math.max(0,Math.min(1,((p.position[0]-a[0])*dx+(p.position[2]-a[2])*dz)/(dx*dx+dz*dz||1)));
  return Math.hypot(p.position[0]-a[0]-dx*t,p.position[2]-a[2]-dz*t)<aisle.width/2+rules.assets.get(p.asset).footprint;
}

export function validateAisle(project,list,rules){
  if(list.some(p=>aisleProblem(project,p,rules)))throw Error("A prop blocks the requested aisle.");
}

export function furnish(input,current,rules,selected){
  const brief=parseBrief(input),project=rules.project;
  if(!Array.isArray(brief?.requests)||!brief.requests.length||brief.requests.length>24)throw Error("Supply 1–24 asset requests.");
  let list=structuredClone(current);
  const jobs=new Map(),used=new Set(),changed=[];
  for(const request of brief.requests){
    const {asset,count=1,distinct=false,relation="on",target}=request;
    if(typeof asset!=="string"||!/^[a-z][a-z0-9-]{0,30}$/.test(asset)||!Number.isInteger(count)||count<1||count>24||
      !["on","under"].includes(relation)||typeof target!=="string")throw Error("Invalid asset request.");
    const active=current.find(p=>p.id===selected)??current[0];
    const local=rules.surfaces.get(active?.surface)?.stall;
    const destKey=relation==="under"?"under-"+target:target;
    const support=[...rules.surfaces.values()].find(s=>(!local||s.stall===local)&&
      [s.id,s.kind,key(s.label)].includes(destKey));
    if(!support)throw Error("No measured support for "+relation+" "+target+".");
    const variants=[...rules.assets.values()].filter(a=>a.id===asset||a.family===asset||key(a.label)===asset);
    variants.sort((a,b)=>(a.variant??0)-(b.variant??0));
    const localVariants=variants.filter(a=>!a.variant);
    for(let i=0;i<count;i++){
      const candidate=distinct?(localVariants[i]??variants.find(a=>a.variant===i+1)):variants[0];
      const id=candidate?.id??(distinct?asset+"-variant-"+(i+1):asset);
      if(!jobs.has(id))jobs.set(id,{id,asset,variant:distinct?i+1:null,source:candidate?(candidate.source??"catalog"):"generate",count:0,
        ...(candidate?{mesh:candidate.mesh}:{}),...(request.prompt?{prompt:request.prompt}:{})});
      if(!candidate && jobs.get(id).prompt!==request.prompt)throw Error("Use different asset names for different generation prompts.");
      jobs.get(id).count++;
      if(!candidate)continue;
      const available=list.filter(p=>p.asset===id&&!used.has(p.id)&&(!local||rules.surfaces.get(p.surface)?.stall===local));
      let p=available.find(p=>p.surface===support.id)??available[0];
      const fresh=!p;
      if(fresh){
        let n=2;
        while(list.some(q=>q.id===id+"-"+n))n++;
        p={id:id+"-"+n,asset:id,physics:"static",position:[(support.x[0]+support.x[1])/2,support.y,(support.z[0]+support.z[1])/2],yaw:0,surface:support.id};
      }
      const xs=(support.x[1]-support.x[0])/(count+1);
      const preferred=[support.x[0]+(i+1)*xs,(support.z[0]+support.z[1])/2];
      const accepts=q=>{
        if(brief.keepAisle && aisleProblem(project,q,rules))return false;
        const radius=candidate.footprint;
        return list.every(other=>{
          if(other.id===q.id || other.surface!==q.surface)return true;
          const clearance=radius+rules.assets.get(other.asset).footprint;
          return Math.abs(q.position[0]-other.position[0])>=clearance ||
            Math.abs(q.position[2]-other.position[2])>=clearance;
        });
      };
      const preferredPoint=p.surface===support.id&&!fresh?[p.position[0],p.position[2]]:preferred;
      const proposed=rules.place(p,support.id,list,preferredPoint,accepts);
      if(fresh)list.push(proposed);else list[list.indexOf(p)]=proposed;
      used.add(p.id);changed.push(p.id);
    }
  }
  const assets=[...jobs.values()];
  if(brief.keepAisle)validateAisle(project,list,rules);
  list=rules.read(rules.file(list));
  const pending=assets.filter(a=>a.source==="generate");
  return {assets,ready:!pending.length,credits:pending.length?null:0,changed,
    keepAisle:!!brief.keepAisle,layout:pending.length?null:rules.file(list)};
}
