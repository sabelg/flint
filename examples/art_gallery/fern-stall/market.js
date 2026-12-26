// World-space supports follow the twelve merchant bays in market_plate.mojo.
export function marketProject(seed) {
  const stalls=[], surfaces=[], placements=[];
  const names=[
    ["Seed Merchant","Fern Nursery"],["Herbarium","Glasshouse Supplies"],["Seed Library","Botanical Exchange"],
    ["Brass Factors","Scale Merchant"],["Copper Wares","Cable Merchant"],["Lamp Merchant","Gear Merchant"]
  ];
  for(const [column,pair] of names.entries())for(const [row,label] of pair.entries()){
    const x=column*5.2, facing=1-2*row, z=-3.4*facing;
    const id=label.toLowerCase().replaceAll(" ","-");
    const stall={id,label,x,z,facing,district:column<3?"Exchange Hall":"Copper Bazaar"};
    stalls.push(stall);
    for(const support of seed.surfaces){
      if(support.id==="under-counter" && stalls.length!==1)continue;
      const xs=support.id==="floor"?[-2.59,2.59]:support.x;
      const zs=support.id==="floor"?[-1.48,3.38]:support.z;
      surfaces.push({...support,id:id+"/"+support.id,kind:support.id,stall:id,
        x:xs.map(v=>x+v),z:zs.map(v=>z+facing*v).sort((a,b)=>a-b)});
    }
    const stock=stalls.length===1?seed.placements:[seed.placements[(column+row)%3]];
    for(const p of stock)placements.push({...p,id:stalls.length===1?p.id:id+"-stock",
      surface:id+"/counter",position:[x+facing*p.position[0],p.position[1],z+facing*p.position[2]]});
  }
  const view=(eye,target,image)=>({camera:{eye,target,verticalFov:44},image});
  const plate={page:"market-plate.html"};
  return {...seed,id:"fern-exchange-market",title:"Fern Exchange Market",stalls,surfaces,placements,
    aisle:{start:[-2.6,0,0],end:[28.6,0,0],width:1.2},
    environment:{desktop:plate,mobile:plate},reference:{...view([-2,2.45,.85],[6,1.35,-1.05],"market-front.webp"),
      cleanPlate:"market-clean.webp",aisle:view([27.6,2.25,.48],[17,1.25,-1.30],"market-aisle.webp")}};
}

export function seedToMarket(seedPlaces,market) {
  const home=market.stalls[0];
  return [...seedPlaces.map(p=>({...p,surface:home.id+"/"+p.surface,
    position:[home.x+p.position[0],p.position[1],home.z+p.position[2]]})),
    ...market.placements.filter(p=>p.surface!==home.id+"/counter")];
}

export function marketControls(project,rules,viewer,select,transfer,visitCamera) {
  const get=id=>document.getElementById(id), stalls=new Map(project.stalls.map(s=>[s.id,s]));
  const stallOf=p=>stalls.get(rules.surfaces.get(p.surface).stall);
  function options(select,options){
    select.replaceChildren();
    for(const [group,items] of options){
      const holder=document.createElement("optgroup");holder.label=group;
      for(const [name,id] of items)holder.append(new Option(name,id));
      select.append(holder);
    }
  }
  const groups=["Exchange Hall","Copper Bazaar"].map(d=>[d,project.stalls.filter(s=>s.district===d).map(s=>[s.label,s.id])]);
  options(get("visit"),groups);options(get("destination"),groups);
  const focus=id=>{
    const s=stalls.get(id), wide=Math.max(1,1.12/(get("view").clientWidth/get("view").clientHeight));
    get("visit").value=id;visitCamera(s);
    viewer.setView([s.x+.42*s.facing*wide,1.36+.78*wide,s.z+s.facing*3.5*wide],[s.x,1.36,s.z-.23*s.facing]);
  };
  get("visit").onchange=()=>{
    const id=get("visit").value;
    const first=[...get("stock").options].find(o=>o.parentElement.label===stalls.get(id).label);
    if(first)select(first.value);
    focus(id);
  };
  get("stock").onchange=()=>focus(stallOf(select(get("stock").value)).id);
  get("transfer").onclick=()=>transfer(stalls.get(get("destination").value));
  get("destination").value=project.stalls[1].id;
  function inventory(list,active){
    const groups=[];
    for(const s of project.stalls){
      const stock=list.filter(p=>stallOf(p)===s);
      if(stock.length)groups.push([s.label,stock.map(p=>[rules.assets.get(p.asset).label+" · "+p.id,p.id])]);
    }
    options(get("stock"),groups);get("stock").value=active;
  }
  function propose(input){
    if(typeof input!=="string")return input;
    const m=input.trim().match(/^(move|put|place|duplicate|copy) (.+?) (?:to|on|onto) (?:the )?(.+?) (upper shelf|shelf|counter|floor)[.!]?$/i);
    if(!m)return input;
    const stall=project.stalls.find(s=>s.label.toLowerCase()===m[3].toLowerCase());
    if(!stall)return input;
    return [{action:/duplicate|copy/i.test(m[1])?"duplicate":"move",id:m[2].replace(/^the /i,""),
      surface:stall.id+"/"+(m[4].toLowerCase()==="upper shelf"?"shelf":m[4].toLowerCase())}];
  }
  return {stallOf,focus,inventory,propose};
}

// Keep shared links short enough for messaging while preserving exact transforms.
// All strings in a validated placement are stable ASCII manifest identifiers.
export function marketLink(layout) {
  const rows=layout.placements.map(p=>[p.id,p.asset,p.surface,...p.position,p.yaw,...(p.revision?[p.finish??p.finishes??null,p.revision]:(p.finish||p.finishes)?[p.finish??p.finishes]:[])]);
  return btoa(JSON.stringify([1,rows])).replaceAll("+","-").replaceAll("/","_").replace(/=+$/,"");
}
export function marketFromLink(token,project) {
  if(token.length>24000)throw Error("The market link is too large.");
  const [version,rows]=JSON.parse(atob(token.replaceAll("-","+").replaceAll("_","/")));
  if(version!==1 || !Array.isArray(rows) || rows.length>48)throw Error("Unknown market link format.");
  const placements=rows.map(row=>{
    if(!Array.isArray(row)||![7,8,9].includes(row.length))throw Error("Invalid market prop.");
    const [id,asset,surface,x,y,z,yaw,finish,revision]=row;
    return {id,asset,surface,position:[x,y,z],yaw,...(finish && typeof finish==="object"?{finishes:finish}:finish!=null?{finish}:{}),...(revision!==undefined?{revision}:{}),physics:"static"};
  });
  return {project:project.id,version:3,placements};
}
