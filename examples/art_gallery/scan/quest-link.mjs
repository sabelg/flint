const limit=16*1024*1024;
const encode64=b=>btoa(String.fromCharCode(...b)).replaceAll('+','-').replaceAll('/','_').replaceAll('=','');
const decode64=s=>Uint8Array.from(atob(s.replaceAll('-','+').replaceAll('_','/')),v=>v.charCodeAt(0));
export async function packQuest(recipe){
  const files=[],meta={version:1,bell:recipe.bell,props:[]};
  let total=0;
  function append(file,settings){
    if(!file)return null;
    total+=file.size;
    if(total>limit)throw Error('Choose smaller models to share this quest (16 MiB total).');
    files.push(file);
    return {name:file.name.slice(0,160),size:file.size,settings};
  }
  meta.weight=append(recipe.file,recipe.settings);
  for(const prop of recipe.props||[])meta.props.push(append(prop.file,prop.settings));
  const json=new TextEncoder().encode(JSON.stringify(meta)),header=new DataView(new ArrayBuffer(4));
  header.setUint32(0,json.length,true);
  const bundle=new Blob([header.buffer,json,...files]);
  if(bundle.size+28>limit)throw Error('The shared quest exceeds 16 MiB.');
  return bundle.arrayBuffer();
}
export function unpackQuest(bytes){
  if(bytes.byteLength<5||bytes.byteLength>limit)throw Error('Invalid quest size.');
  const n=new DataView(bytes).getUint32(0,true);
  if(n>65536||n+4>bytes.byteLength)throw Error('Incomplete quest header.');
  const m=JSON.parse(new TextDecoder().decode(bytes.slice(4,n+4)));
  if(m.version!==1||!['left','right','center'].includes(m.bell)||!Array.isArray(m.props)||m.props.length>8)throw Error('Unsupported quest layout.');
  let offset=n+4;
  function asset(info){
    if(!info || typeof info.name!=='string'||!Number.isInteger(info.size)||info.size<20||offset+info.size>bytes.byteLength)throw Error('Incomplete quest model.');
    const file=new File([bytes.slice(offset,offset+info.size)],info.name,{type:'model/gltf-binary'});
    offset+=info.size;
    return {file,settings:info.settings};
  }
  const weight=m.weight?asset(m.weight):{},props=m.props.map(asset);
  if(offset!==bytes.byteLength)throw Error('Unexpected quest data.');
  return {...weight,bell:m.bell,props};
}
export async function publishQuest(recipe){
  const bytes=await packQuest(recipe),key=await crypto.subtle.generateKey({name:'AES-GCM',length:256},true,['encrypt']),iv=crypto.getRandomValues(new Uint8Array(12));
  const sealed=await crypto.subtle.encrypt({name:'AES-GCM',iv},key,bytes);
  const response=await fetch('/api/quests',{method:'POST',headers:{'Content-Type':'application/octet-stream'},body:new Blob([iv,sealed])});
  if(!response.ok)throw Error('Could not share the quest ('+response.status+').');
  const id=await response.text();
  if(!/^\d{13}-[0-9a-f-]{36}$/.test(id))throw Error('Quest sharing requires the hosted gallery.');
  const url=new URL(location.pathname,location.origin);
  url.searchParams.set('shared',id);
  url.hash='key='+encode64(new Uint8Array(await crypto.subtle.exportKey('raw',key)));
  return url.href;
}
export async function fetchQuest(url){
  const id=url.searchParams.get('shared'),secret=new URLSearchParams(url.hash.slice(1)).get('key')||'';
  if(!/^\d{13}-[0-9a-f-]{36}$/.test(id)||!/^[A-Za-z0-9_-]{43}$/.test(secret))throw Error('This quest link is incomplete.');
  const res=await fetch('/api/quests/'+id);
  if(!res.ok)throw Error(res.status===410?'This quest link expired.':'The shared quest is unavailable.');
  const bytes=await res.arrayBuffer();if(bytes.byteLength<32||bytes.byteLength>limit)throw Error('Invalid shared quest.');
  const key=await crypto.subtle.importKey('raw',decode64(secret),'AES-GCM',false,['decrypt']);
  return unpackQuest(await crypto.subtle.decrypt({name:'AES-GCM',iv:bytes.slice(0,12)},key,bytes.slice(12)));
}
