// Offline experiment for the v6 stream, using the exact retained Mojo source offsets.
module.exports=html=>{
 const insert=(a,b)=>{if(html.split(a).length!==2)throw Error(a);html=html.replace(a,()=>b)};
 function pool(gpu,batches,draws,packed){
  const d=gpu.device,U=GPUBufferUsage;
  let input=0,output=0;
  for(const b of batches){b.base=input;if(b.far)b.far.base=input;input+=b.src.length}
  for(const b of draws){b.buffer.offset=output*4;output+=b.dst.length}
  const create=(size,extra=0)=>d.createBuffer({size,usage:U.STORAGE|U.COPY_DST|extra});
  const src=create(input*4),dst=create(output*4,U.VERTEX);
  const pairs=new Uint32Array(2+2*output/15),ids=create(pairs.byteLength);
  for(const b of batches)d.queue.writeBuffer(src,4*b.base,b.src);
  for(const b of draws){b.buffer.handle.destroy();b.buffer.handle=dst}
  const module=d.createShaderModule({code:`
    @group(0) @binding(0) var<storage,read> ids:array<vec2u>;
    @group(0) @binding(1) var<storage,read> records:array<u32>;
    @group(0) @binding(2) var<storage,read_write> packed:array<u32>;
    @compute @workgroup_size(128)
    fn gather(@builtin(global_invocation_id) gid:vec3u){
      let index=gid.x/15u;
      if(index>=ids[0].x){return;}
      let field=gid.x%15u;
      let pair=ids[index+1u];
      packed[pair.y+field]=records[pair.x+field];
    }`});
  const pipe=d.createComputePipeline({layout:'auto',compute:{module}});
  const group=d.createBindGroup({layout:pipe.getBindGroupLayout(0),entries:[ids,src,dst].map((buffer,binding)=>({binding,resource:{buffer}}))});
  let size=2,last=0;
  return {
    edit(b,j){d.queue.writeBuffer(src,4*(b.base+j+9),b.src,j+9,6)},
    append(b){
      const span=b.ranges;
      for(let k=0;k<span[0];k++)for(let j=span[1+2*k];j<span[2+2*k];j++){
        pairs[size++]=b.base+b.previous[j];pairs[size++]=b.buffer.offset/4+j*15;
      }
    },
    flush(){
      if(size===2)return;
      if(last===gpu.epoch)gpu.submit();
      last=gpu.epoch;pairs[0]=(size-2)/2;
      d.queue.writeBuffer(ids,0,pairs,0,size);
      packed.stats.writes++;packed.stats.changedBytes+=4*size;
      gpu.endPass();
      const pass=gpu.commands().beginComputePass();
      pass.setPipeline(pipe);pass.setBindGroup(0,group);
      pass.dispatchWorkgroups(Math.ceil(pairs[0]*15/128));pass.end();
      size=2;
    }
  };
 }
 insert('const clock60=new FlintFrameClock();','const gpuPool=('+pool.toString()+')(gpu,batches,draws,packed);\nconst clock60=new FlintFrameClock();');
 insert('else b.src.set([q.id,i,0,-1,0,0],j+9);','else b.src.set([q.id,i,0,-1,0,0],j+9);gpuPool.edit(b,j);');
 insert('    packed.upload(gl,b);','    gpuPool.append(b);');
 insert('    triangles+=b.ni*b.count/3;\n  }','    triangles+=b.ni*b.count/3;\n  }gpuPool.flush();');
 insert('pass.setVertexBuffer(i,b.handle);','pass.setVertexBuffer(i,b.handle,b.offset||0);');
 return html;
};
