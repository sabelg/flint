// Pure layout operations shared by the editor, file importer and agent preview.
export function finishChoices(p,asset){
  const catalog=asset.finishes??{};
  if(p.finish!==undefined){
    if(p.finishes!==undefined || typeof p.finish!=="string" || !Object.hasOwn(catalog,p.finish))
      throw Error("Unknown finish for this prop.");
    return {[catalog[p.finish].material]:p.finish};
  }
  if(p.finishes===undefined)return {};
  if(!p.finishes || typeof p.finishes!=="object" || Array.isArray(p.finishes))throw Error("Invalid material finishes.");
  for(const [material,key] of Object.entries(p.finishes)){
    if(typeof key!=="string" || !Object.hasOwn(catalog,key) || catalog[key].material!==material)
      throw Error("Unknown finish for "+material+".");
  }
  return {...p.finishes};
}

export function finishFields(choices){
  const keys=Object.values(choices);
  if(keys.length===0)return {};
  return keys.length===1?{finish:keys[0]}:{finishes:choices};
}

export function placementRules(project) {
  const assets = new Map(project.assets.map(a => [a.id,a]));
  const surfaces = new Map(project.surfaces.map(s => [s.id,s]));
  const originals = new Map(project.placements.map(p => [p.id,p.asset]));
  const limit = project.stalls ? 48 : 24;
  const kind=s=>s.kind??s.id;
  function supportFor(p,id){
    if(surfaces.has(id))return id;
    return (surfaces.get(p.surface)?.stall??"")+"/"+id;
  }
  function problem(p, list) {
    const s = surfaces.get(p.surface), r = assets.get(p.asset)?.footprint;
    if (!s || !r) return "Unknown asset or surface.";
    const [x,y,z] = p.position;
    if (Math.abs(y-s.y)>.001 || x-r<s.x[0]-.00001 || x+r>s.x[1]+.00001 ||
        z-r<s.z[0]-.00001 || z+r>s.z[1]+.00001) return "The base extends past the edge.";
    if(s.ceiling!==undefined && (assets.get(p.asset).height??Infinity)+y>s.ceiling)return "The prop is too tall for this bay.";
    const top = surfaces.get(supportFor(p,"counter"));
    if (top && kind(s)==="floor" && x+r>top.x[0] && x-r<top.x[1] && z+r>top.z[0] && z-r<top.z[1])
      return "The counter occupies that floor space.";
    if (list.some(q=>q.id!==p.id && q.surface===p.surface &&
        Math.hypot(x-q.position[0],z-q.position[2])<r+assets.get(q.asset).footprint))
      return "That placement overlaps another prop.";
    return "";
  }
  function read(layout) {
    if (layout?.project!==project.id || !(project.stalls ? [3] : [1,2]).includes(layout.version) || !Array.isArray(layout.placements) ||
        layout.placements.length < originals.size || layout.placements.length > limit)
      throw Error(`Choose a ${project.title} layout with ${originals.size}–${limit} props.`);
    const ids=new Set();
    const result=layout.placements.map(p=>{
      if(!p || typeof p.id!=="string" || !/^[a-z][a-z0-9-]{0,47}$/.test(p.id) || ids.has(p.id) ||
          !assets.has(p.asset) || (!originals.has(p.id) && !(p.id.startsWith(p.asset+"-") && /^(?:[2-9]|[1-9][0-9]+)$/.test(p.id.slice(p.asset.length+1)))) || p.physics!=="static" || (originals.has(p.id)&&originals.get(p.id)!==p.asset) ||
          !Array.isArray(p.position)||p.position.length!==3||!p.position.every(Number.isFinite)||
          !Number.isFinite(p.yaw)||Math.abs(p.yaw)>180) throw Error("Invalid prop or transform.");
      if(p.revision!==undefined && (typeof p.revision!=="string" || !Object.hasOwn(assets.get(p.asset).revisions??{},p.revision)))throw Error("Unknown mesh revision.");
      const finishes=finishFields(finishChoices(p,assets.get(p.asset)));
      ids.add(p.id);
      return {id:p.id,asset:p.asset,physics:"static",position:[...p.position],yaw:p.yaw,
        ...finishes,...(p.revision?{revision:p.revision}:{}),surface:layout.version===1?"counter":p.surface};
    });
    if([...originals.keys()].some(id=>!ids.has(id))) throw Error("Missing original prop.");
    for(const p of result) {const why=problem(p,result);if(why) throw Error(why);}
    return result;
  }
  function place(p, surface, list, preferred, accepts=()=>true) {
    surface=supportFor(p,surface);
    const s=surfaces.get(surface);
    if(!s) throw Error("Unknown surface.");
    const z=(s.z[0]+s.z[1])/2, candidates=[preferred,[p.position[0],z],[(s.x[0]+s.x[1])/2,z]];
    for(let depth=s.z[0]+assets.get(p.asset).footprint;depth<=s.z[1];depth+=.22)
      for(let x=s.x[0]+assets.get(p.asset).footprint;x<=s.x[1];x+=.22) candidates.push([x,depth]);
    for(const pt of candidates) {
      if(!pt)continue;
      const candidate={...p,surface,position:[pt[0],s.y,pt[1]]};
      if(!problem(candidate,list)&&accepts(candidate))return candidate;
    }
    throw Error("There is no free space on the "+s.label.toLowerCase()+".");
  }
  function duplicate(list,id,surface) {
    if(list.length>=limit)throw Error(`This layout holds up to ${limit} props.`);
    const source=list.find(p=>p.id===id);
    if(!source) throw Error("Select a prop first.");
    let n=2;
    while(list.some(p=>p.id===source.asset+"-"+n))n++;
    const copy={...source,id:source.asset+"-"+n};
    const preferred=[source.position[0]-.5,source.position[2]];
    return place(copy,surface??source.surface,list,preferred);
  }
  const file=list=>({version:project.stalls?3:2,project:project.id,placements:structuredClone(list)});
  return {project,assets,surfaces,problem,read,place,duplicate,file,supportFor};
}
