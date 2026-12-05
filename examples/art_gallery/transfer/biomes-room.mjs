import {gardenTick,tend,isPlanted,protectedSoil} from './biomes-garden.mjs';
// Invite-only, four-player river crossing. R2 ETags serialize competing block edits.
const regionSize=64*64*48, day=86400000, roomPrefix="biomes-v1/";
const jsonReply=(body,status=200)=>Response.json(body,{status,headers:{"Cache-Control":"no-store"}});
const tokenPattern=/^[0-9a-f]{8}(?:-[0-9a-f]{4}){3}-[0-9a-f]{12}$/;
let regionPromise;
async function initialRegion(request,assets){
  if(!regionPromise)regionPromise=(async()=>{
    const res=await assets.fetch(new Request(new URL("/biomes.region",request.url)));
    const bytes=new Uint8Array(await res.arrayBuffer());
    if(!res.ok||bytes.length!==regionSize)throw Error("Region data unavailable.");
    return bytes;
  })().catch(e=>{regionPromise=null;throw e});
  return regionPromise;
}
function snapshot(room,me){
  return {message:room.players[me].feedback,version:room.version,edits:room.edits,bag:room.players[me].bag,last:room.players[me].last,
    station:room.station,plots:room.plots,players:Object.entries(room.players).filter(([key,p])=>key!==me&&Date.now()-p.seen<20000)
      .map(([,p])=>({slot:p.slot,pose:p.pose}))};
}
function validPose(p){
  return Array.isArray(p)&&p.length===5&&p.every(Number.isFinite)&&p[0]>=0&&p[0]<=64&&p[2]>=0&&p[2]<=64&&p[1]>=-.1&&p[1]<=52;
}
function interact(room,player,op,base){
  const {cell,kind,material}=op;
  if(!Number.isInteger(cell)||cell<0||cell>=regionSize)return "Aim at a block within reach.";
  const get=i=>(room.edits[i]??base[i])%256;
  const px=player.pose[0],py=player.pose[1],pz=player.pose[2];
  const x=cell%64,z=(cell>>6)%64,y=cell>>12;
  if(Math.hypot(x+.5-px,y+.5-(py+1.52),z+.5-pz)>6.9)return "Move closer to that block.";
  const canFill=i=>(get(i)===0||get(i)===192)&&!(px+.25>x&&px-.25<x+1&&py+1.70>y&&py+.004<y+1&&pz+.25>((i>>6)%64)&&pz-.25<((i>>6)%64)+1);
  const bag=player.bag,b=get(cell),adjust=(id,n)=>bag[id]=(bag[id]||0)+n;
  const put=(i,id)=>room.edits[i]=256+id;
  if(Object.keys(room.edits).length>=12000 && !Object.hasOwn(room.edits,cell))return "This shared crossing is full.";
  if(kind===5 || (kind===1&&(b===132||isPlanted(b)))){
    try{player.feedback=tend(room.plots,cell,get,put,bag,Date.now());return ""}catch(e){return e.message}
  }
  if(kind===1){
    if(protectedSoil(room.plots,cell))return "Harvest the wheat before digging its soil.";
    if(b===0||b===6||b===192||op.expected!==b)return "That block has changed.";
    if(b>=200){
      if(cell-(b-200)*64!==room.station)return "That station has moved.";
      for(let j=0;j<3;j++)put(room.station+j*64,0);
      room.station=-1;adjust(3,3);
    }else{put(cell,0);adjust(b,1)}
  }else if(kind===2){
    if(!Number.isInteger(material)||material<=0||material>=192||!bag[material]||!canFill(cell))return "Choose a collected block and an empty space.";
    put(cell,material);adjust(material,-1);
  }else if(kind===3){
    if(room.station>=0)return "A Workbench is already standing.";
    if((bag[3]||0)<3)return "Collect three oak logs.";
    if(z>61||y<1)return "Find three clear, level spaces.";
    for(let j=0;j<3;j++){
      const i=cell+j*64,support=get(i-4096);
      if(!canFill(i)||!(support>=1&&support<=84||[129,130,131,155,191].includes(support)))return "Find three clear, level spaces.";
    }
    for(let j=0;j<3;j++)put(cell+j*64,200+j);
    room.station=cell;adjust(3,-3);
  }else if(kind===4){
    const plank=({3:31,12:16,14:34,78:83})[material];
    if(!plank||!bag[material]||b<200||cell-(b-200)*64!==room.station)return "Aim at the Workbench with a log selected.";
    adjust(material,-1);adjust(plank,4);
  }else return "Unknown action.";
  return "";
}

export async function biomesRequest(request,env){
  const url=new URL(request.url),bucket=env.BUCKET;
  if(request.method!=="POST"||!bucket)return jsonReply({error:"Room service unavailable."},405);
  if(!request.headers.get("Content-Type")?.startsWith("application/json"))return jsonReply({error:"Send JSON."},415);
  const size=Number(request.headers.get("Content-Length"));
  if(!size||size>2048)return jsonReply({error:"Invalid update size."},413);
  let input;try{input=await request.json()}catch{return jsonReply({error:"Invalid update."},400)}
  if(!input||!tokenPattern.test(input.player||"")||!validPose(input.pose))return jsonReply({error:"Invalid player update."},400);
  const me=input.player,now=Date.now();
  if(url.pathname==="/api/biomes"){
    const listing=await bucket.list({prefix:roomPrefix,limit:128});
    const stale=listing.objects.filter(o=>now-o.uploaded.getTime()>14*day);
    if(stale.length)await bucket.delete(stale.map(o=>o.key));
    if(listing.objects.length-stale.length>=128)return jsonReply({error:"Shared worlds are full."},429);
    const id=crypto.randomUUID(),room={version:0,station:-1,edits:{},plots:{},players:{[me]:{slot:0,bag:{},last:0,seen:now,pose:input.pose}}};
    await bucket.put(roomPrefix+id,JSON.stringify(room));
    return jsonReply({id,...snapshot(room,me)},201);
  }
  const id=url.pathname.slice("/api/biomes/".length);
  if(!tokenPattern.test(id))return jsonReply({error:"Unknown crossing."},404);
  const key=roomPrefix+id;
  for(let attempt=0;attempt<5;attempt++){
    const object=await bucket.get(key);
    if(!object||now-object.uploaded.getTime()>14*day)return jsonReply({error:"This invitation has expired."},410);
    const room=await object.json();
    if(!room.players[me]){
      const occupied=new Set(Object.values(room.players).map(p=>p.slot));
      const slot=[0,1,2,3].find(i=>!occupied.has(i));
      if(slot===undefined)return jsonReply({error:"This crossing has four players."},409);
      room.players[me]={slot,bag:{},last:0,seen:now,pose:input.pose};
    }
    room.plots??={};
    let base;
    const grow=async()=>{
      if(!Object.keys(room.plots).length)return;
      base??=await initialRegion(request,env.ASSETS);
      if(gardenTick(room.plots,i=>(room.edits[i]??base[i])%256,(i,b)=>room.edits[i]=256+b,now))room.version++;
    };
    await grow();
    const p=room.players[me];p.pose=input.pose;p.seen=now;
    if(input.op && input.op.seq>p.last){
      if(!Number.isSafeInteger(input.op.seq)||input.op.seq!==p.last+1)return jsonReply({error:"Refresh your inventory.",...snapshot(room,me)},409);
      p.feedback="";
      const err=interact(room,p,input.op,base??await initialRegion(request,env.ASSETS));
      if(err)return jsonReply({error:err,...snapshot(room,me)},409);
      p.last=input.op.seq;room.version++;await grow();
    }
    if(await bucket.put(key,JSON.stringify(room),{onlyIf:{etagMatches:object.etag}}))return jsonReply(snapshot(room,me));
  }
  return jsonReply({error:"Another player is building. Try again."},409);
}
