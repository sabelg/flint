import {biomesRequest} from './biomes-room.mjs';
import {questRequest} from './quest-worker.mjs';
// Private GLB spool. Upload invitations and workstation credentials are independent.
const prefix='incoming/', limit=16*1024*1024;
const reply=(status,message)=>new Response(message,{status,headers:{'Cache-Control':'no-store','Content-Type':'text/plain; charset=utf-8'}});
async function receive(request,bucket){
  const size=Number(request.headers.get('Content-Length'));
  if(!Number.isInteger(size)||size<28||size>limit)return reply(413,'Choose a GLB up to 16 MB.');
  const pending=await bucket.list({prefix,limit:128});
  if(pending.objects.length>=128)return reply(429,'The ThinkStation inbox is full. Keep the file and retry later.');
  const bytes=await request.arrayBuffer(),d=new DataView(bytes);
  if(bytes.byteLength!==size||d.getUint32(0,true)!==0x46546c67||d.getUint32(4,true)!==2||
     d.getUint32(8,true)!==size||d.getUint32(16,true)!==0x4e4f534a)return reply(422,'Choose a binary glTF model (.glb).');
  const n=d.getUint32(12,true);
  if(n>size-28||n>4*1024*1024)return reply(422,'Invalid GLB metadata.');
  try{
    const doc=JSON.parse(new TextDecoder().decode(new Uint8Array(bytes,20,n)));
    if(doc.asset?.version!=='2.0'||!doc.meshes?.length)return reply(422,'The GLB must contain a model.');
  }catch{return reply(422,'Invalid GLB metadata.')}
  const digest=new Uint8Array(await crypto.subtle.digest('SHA-256',bytes));
  const id=Array.from(digest,b=>b.toString(16).padStart(2,'0')).join('');
  const label=(request.headers.get('X-Flint-Name')||'model').replace(/[^a-zA-Z0-9 _-]/g,'').slice(0,60).trim()||'model';
  await bucket.put(prefix+id,bytes,{onlyIf:{etagDoesNotMatch:'*'},customMetadata:{label}});
  return reply(202,id);
}
export default {async fetch(request,env){
  const url=new URL(request.url),path=url.pathname;
  if(path==='/api/biomes'||path.startsWith('/api/biomes/'))return biomesRequest(request,env);
  if(path==='/api/quests'||path.startsWith('/api/quests/'))return questRequest(request,env.BUCKET);
  if(!path.startsWith('/api/inbox')){
    if(env.ASSETS)return env.ASSETS.fetch(request);
    return reply(404,'Page not found.');
  }
  const upload=path==='/api/inbox'&&request.method==='POST';
  const secret=upload?env.FLINT_INVITE:env.FLINT_RECEIVER;
  if(!secret||request.headers.get('X-Flint-Key')!==secret)return reply(403,'Open the invitation link from the ThinkStation owner.');
  const bucket=env.BUCKET;
  if(upload)return receive(request,bucket);
  if(path==='/api/inbox'&&request.method==='GET'){
    const {objects}=await bucket.list({prefix,limit:16,include:['customMetadata']});
    return Response.json(objects.map(o=>({id:o.key.slice(prefix.length),size:o.size,label:o.customMetadata?.label??'model'})),{headers:{'Cache-Control':'no-store'}});
  }
  const id=path.match(/^\/api\/inbox\/([0-9a-f]{64})$/)?.[1];
  if(!id)return reply(404,'Unknown transfer.');
  if(request.method==='GET'){
    const o=await bucket.get(prefix+id);return o?new Response(o.body,{headers:{'Cache-Control':'no-store','Content-Type':'model/gltf-binary'}}):reply(404,'Already collected.');
  }
  if(request.method==='DELETE'){await bucket.delete(prefix+id);return reply(200,'Collected.')}
  return reply(405,'Unsupported method.');
}};
