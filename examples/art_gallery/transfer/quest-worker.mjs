// Unlisted, encrypted bundles. Keys travel only in the shared URL fragment.
const maxBytes=16*1024*1024, lifetime=30*86400000, prefix='quest-v1/';
const reply=(status,msg)=>new Response(msg,{status,headers:{'Cache-Control':'no-store'}});
export async function questRequest(request,bucket){
  const path=new URL(request.url).pathname;
  if(path==='/api/quests' && request.method==='POST'){
    const size=Number(request.headers.get('Content-Length'));
    if(!Number.isSafeInteger(size)||size<32||size>maxBytes)return reply(413,'A shared quest can contain up to 16 MiB.');
    if(request.headers.get('Content-Type')!=='application/octet-stream')return reply(415,'Expected an encrypted quest.');
    const {objects}=await bucket.list({prefix,limit:256});
    const now=Date.now(),expired=objects.filter(o=>Number(o.key.slice(prefix.length).split('-')[0])+lifetime<now);
    if(expired.length)await bucket.delete(expired.map(o=>o.key));
    if(objects.length-expired.length>=256)return reply(429,'Shared quest storage is full.');
    const bytes=await request.arrayBuffer();
    if(bytes.byteLength!==size)return reply(400,'Incomplete quest.');
    const id=now+'-'+crypto.randomUUID();
    await bucket.put(prefix+id,bytes);
    return reply(201,id);
  }
  const match=/^\/api\/quests\/(\d{13}-[0-9a-f-]{36})$/.exec(path);
  if(!match||request.method!=='GET')return reply(404,'Unknown quest.');
  const key=prefix+match[1];
  if(Number(match[1].slice(0,13))+lifetime<Date.now()){await bucket.delete(key);return reply(410,'This quest link has expired.')}
  const file=await bucket.get(key);
  return file?new Response(file.body,{headers:{'Content-Type':'application/octet-stream','Cache-Control':'no-store','X-Content-Type-Options':'nosniff'}}):reply(404,'Quest unavailable.');
}
