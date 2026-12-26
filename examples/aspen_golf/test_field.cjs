// Exercise true range responses and the offline, non-range and error paths
// without a network connection or a WebGPU device.
const fs=require('node:fs'),path=require('node:path'),vm=require('node:vm');
const assert=require('node:assert/strict');
const get=name=>fs.readFileSync(path.join(__dirname,name));
const binary=name=>new Uint8Array(get('art/'+name+'.bin')).buffer;
const index=binary('field'),detail=binary('detail');
async function run(kind){
 const [tag,n,base,fine]=new Uint32Array(index,0,4),stride=fine*12;
 assert.equal(detail.byteLength,n*stride);
 const env=vm.createContext({performance,GPUBufferUsage:{COPY_DST:2,VERTEX:1},
   async fetch(name,options){
     if(kind==='offline'||kind==='full')return new Response(detail,{status:200});
     const [,start,end]=options.headers.Range.match(/bytes=(\d+)-(\d+)/).map(Number);
     assert.equal(name,'detail.bin');assert.equal(end-start+1,stride);
     return new Response(detail.slice(start,end+1),{status:206,headers:{
       'Content-Range':'bytes '+start+'-'+end+'/'+(detail.byteLength+Number(kind==='invalid'))}});
   }});
 if(kind==='offline')env.embedded={'detail.bin':'data:application/octet-stream;base64,'};
 vm.runInContext(get('field_tiles.js').toString(),env);
 const writes=[],buffers=[];
 const dev={createBuffer({size}){const b=new Uint8Array(size);buffers.push(b);return b},
   queue:{writeBuffer(buf,pos,data,off=0,size=data.byteLength){buf.set(new Uint8Array(data,off,size),pos);if(size===stride)writes.push(new Uint8Array(data,off,size))}}};
 const pass={setVertexBuffer(){},setPipeline(){},draw(){}};
 const layer=env.fieldTiles(dev,index,true);
 assert.equal(buffers.length,7);
 for(const i of [0,12,29,0]){
   const [x,z]=new Float32Array(index,16+i*(base*12+8),2);
   for(let frame=0;frame<7;frame++){
     layer.draw(pass,[{},{}],x,z,()=>true);
     await new Promise(resolve=>setImmediate(resolve));
   }
   assert(layer.stats.coarse>0);
   const expected=new Uint8Array(detail,i*stride,stride);
   if(kind==='invalid'){
     assert.equal(layer.stats.fine,0);assert(layer.stats.errors>0);
   }else{
     assert(layer.stats.fine>0);
     assert(buffers.slice(0,6).some(b=>Buffer.compare(b,expected)===0));
   }
 }
 if(['offline','full'].includes(kind))assert.equal(layer.stats.requests,1);
 if(kind==='range'){assert.equal(layer.stats.full,0);assert.equal(layer.stats.bytes,layer.stats.requests*stride)}
 if(kind!=='invalid')assert.equal(layer.stats.errors,0);
 console.log('PASS',kind,layer.stats.requests,'request(s),',writes.length,'valid uploads');
}
(async()=>{for(const k of ['range','full','offline','invalid'])await run(k)})().catch(e=>{console.error(e);process.exitCode=1});
