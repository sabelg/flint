// Translate supported layout instructions into the same operations used by the UI.
export function planArrangement(input, current, rules, selected) {
  let list=structuredClone(current);
  const find=name=>{
    const ident=String(name).toLowerCase().trim().replace(/^the /,"");
    const exact=list.find(p=>p.id===ident);
    if(exact)return exact;
    const candidates=list.filter(p=>p.asset===ident||rules.assets.get(p.asset).label.toLowerCase()===ident);
    const found=candidates.find(p=>p.id===selected)||candidates.find(p=>rules.surfaces.get(p.surface)?.stall===rules.surfaces.get(list.find(q=>q.id===selected)?.surface)?.stall)||candidates[0];
    if(!found)throw Error("Unknown prop: "+name);
    return found;
  };
  let ops=input;
  if(typeof input==="string"){
    const text=input.trim().toLowerCase().replace(/[.!]$/,"");
    const lookup={ "upper shelf":"shelf",shelf:"shelf",counter:"counter","walnut counter":"counter",floor:"floor","flagstone floor":"floor" };
    const adjacent=text.match(/^(?:put|move|place) (.+?) (?:beside|next to) (.+?)( and (?:leave|keep) the (?:middle|center) clear)?$/);
    const on=text.match(/^(duplicate|copy|move|put|place) (.+?)(?: and (?:put|place|move) (?:it|the copy))? (?:on|onto|to) (?:the )?(upper shelf|shelf|counter|walnut counter|floor|flagstone floor)$/);
    if(adjacent)ops=[{action:"beside",id:find(adjacent[1]).id,target:find(adjacent[2]).id,clearMiddle:!!adjacent[3]}];
    else if(on)ops=[{action:/duplicate|copy/.test(on[1])?"duplicate":"move",id:find(on[2]).id,surface:lookup[on[3]]}];
    else throw Error("Try “Duplicate the lantern on the upper shelf” or “Put the lantern beside the fern and leave the middle clear”.");
  }
  if(!Array.isArray(ops)||!ops.length||ops.length>24)throw Error("Expected 1–24 layout operations.");
  for(const op of ops){
    const p=find(op.id);
    if(op.action==="duplicate") {list.push(rules.duplicate(list,p.id,op.surface));continue;}
    if(op.action==="move"){
      const s=rules.surfaces.get(rules.supportFor(p,op.surface));
      if(!s)throw Error("Unknown surface.");
      const next=op.x===undefined && op.z===undefined ? rules.place(p,s.id,list) :
        {...p,surface:s.id,position:[op.x,s.y,op.z]};
      list[list.indexOf(p)]=next;
    }else if(op.action==="beside"){
      const q=find(op.target);
      if(p===q)throw Error("Choose two different props.");
      const gap=rules.assets.get(p.asset).footprint+rules.assets.get(q.asset).footprint+.08;
      const support=rules.surfaces.get(q.surface),center=(support.x[0]+support.x[1])/2;
      const signs=[1,-1]; if(q.position[0]<center) signs.reverse();
      const next=signs.map(sign=>({...p,surface:q.surface,position:[q.position[0]+sign*gap,q.position[1],q.position[2]]}))
        .find(v=>!rules.problem(v,list));
      if(!next)throw Error("There is no room beside that prop.");
      list[list.indexOf(p)]=next;
      if(op.clearMiddle){
        for(const v of list.filter(v=>v.surface===q.surface && Math.abs(v.position[0]-center)<.46)){
          const s=rules.surfaces.get(v.surface), r=rules.assets.get(v.asset).footprint;
          let target=null;
          for(let x=s.x[1]-r;x>center+.52;x-=.18){
            const candidate={...v,position:[x,s.y,v.position[2]]};
            if(!rules.problem(candidate,list)){target=candidate;break;}
          }
          if(!target || v.id===q.id || v.id===p.id)throw Error("Clearing the middle conflicts with the requested pair.");
          list[list.indexOf(v)]=target;
        }
      }
    }else throw Error("Unknown layout operation.");
    list=rules.read(rules.file(list));
  }
  return rules.read(rules.file(list));
}
