// Optional WebGPU record indirection for FlintInstanceStream (five vec3s).
// Each instanced uint32 attribute is a word offset in the immutable-order
// source, separate from the draw ordinal used by the visibility attachment.
// The normal vertex path remains available for transient lamps and fallback.
function compileInstanceIds(cache){
  // Offline only. Leave fragment shaders, vertex transforms, builtins and
  // interpolation unchanged. In storage five vec3f fields would pad to 80
  // bytes, so read the same contiguous 15 floats as the native packer.
  for(const [name,p] of Object.entries(cache)){
    const entry=/@vertex\s+fn main\(([^\n]*)\) -> ([^\n{]+)\{/.exec(p.vs);
    if(!entry||!entry[1].includes('@location(6)'))continue;
    const inputs=[],loads=[],fields=new Set();
    for(const parameter of entry[1].split(/,\s*/)){
      const attr=/^@location\(([2-6])\) (\w+): vec3<f32>$/.exec(parameter);
      if(!attr){inputs.push(parameter);continue}
      const n=Number(attr[1]),k=3*(n-2);
      fields.add(n);
      const triple=[0,1,2].map(i=>'flintRecords[flintWord+'+(k+i)+'u]').join(',');
      loads.push('    let '+attr[2]+' = vec3<f32>('+triple+');');
    }
    if(fields.size!==5||loads.length!==5){
      if(name==='stage')throw Error('Invalid instance vertex layout');
      continue;
    }
    if(p.vs.includes('@group(2)'))throw Error('Occupied instance group in '+name);
    inputs.push('@location(2) flintWord: u32');
    const header='@group(2) @binding(0) var<storage,read> flintRecords: array<f32>;\n';
    p.instanceVS=p.vs.replace(entry[0],header+'@vertex\nfn main('+inputs.join(', ')+') -> '+entry[2]+'{\n'+loads.join('\n'));
  }
}

// One persistent table per geometry batch. Both detailed and distant
// instance lists index it. Record changes are marked before the caller
// writes into the Wasm source, and flushed lazily on the next visible use.
class FlintInstanceIds {
  static async attach(gpu,packed,batches,draws){
    const device=gpu.device,limits=device.limits;
    const stats=packed.stats;
    stats.instanceMode='packed';
    const fallback=reason=>{stats.instanceFallback=reason;return false};
    if(packed.stride!==15||limits.maxBindGroups<3||limits.maxStorageBuffersPerShaderStage<1||
       limits.maxStorageBuffersInVertexStage===0)return fallback('Unsupported vertex storage layout');
    if(batches.some(b=>!b.src.byteLength||b.src.byteLength>limits.maxStorageBufferBindingSize||
                        b.src.byteLength>limits.maxBufferSize))return fallback('Instance table exceeds device limits');
    const programs=Object.values(gpu.programs).filter(p=>p.instanceVS);
    if(!programs.length)return fallback('Missing indexed shaders');
    if(draws.some(b=>b.vao.attributes.filter(a=>a.stepMode==='instance').length!==1||
                     b.buffer.epoch!==undefined||b.instanceRecords))return fallback('Expected fresh instance buffers');

    // Prepare everything before replacing any VAO. On adapter limits or a
    // rejected shader, keep the original renderer and all its resources.
    const allocated=[],variants=[],tables=[],streams=[];
    let error=null;
    device.pushErrorScope('validation');device.pushErrorScope('out-of-memory');
    try{
      const layout=device.createBindGroupLayout({entries:[
        {binding:0,visibility:GPUShaderStage.VERTEX,buffer:{type:'read-only-storage',minBindingSize:60}}
      ]});
      for(const p of programs){
        const vs=device.createShaderModule({label:p.name+' source IDs',code:p.instanceVS});
        const pipeline=device.createPipelineLayout({bindGroupLayouts:[gpu.uniformLayout,p.textureLayout,layout]});
        variants.push([p,{layout:pipeline,vs,variantCache:new Map()}]);
      }
      const diagnostics=await Promise.all(variants.map(([,v])=>v.vs.getCompilationInfo()));
      for(const result of diagnostics){
        const bad=result.messages.find(m=>m.type==='error');
        if(bad)throw Error(bad.message);
      }
      for(const b of batches){
        const buffer=device.createBuffer({label:'Persistent instances',size:b.src.byteLength,
          usage:GPUBufferUsage.STORAGE|GPUBufferUsage.COPY_DST});
        allocated.push(buffer);
        const group=device.createBindGroup({layout,entries:[{binding:0,resource:{buffer}}]});
        const table=new FlintInstanceIds(b,buffer,stats);
        tables.push(table);
        for(const draw of [b,b.far])if(draw){
          const ids=device.createBuffer({label:'Visible source offsets',size:draw.previous.byteLength,
            usage:GPUBufferUsage.VERTEX|GPUBufferUsage.COPY_DST|GPUBufferUsage.STORAGE});
          allocated.push(ids);
          streams.push({draw,table,group,ids});
        }
      }
      if(streams.length!==draws.length||streams.some(s=>!draws.includes(s.draw)))throw Error('Unexpected instance draws');
    }catch(e){error=e}
    finally{
      const oom=await device.popErrorScope(),invalid=await device.popErrorScope();
      error=error||invalid||oom;
    }
    if(error){
      for(const b of allocated)b.destroy();
      return fallback(error.message);
    }
    stats.instanceMode='ids';stats.sourceBytes=0;stats.sourceWrites=0;stats.idBytes=0;stats.initialSourceBytes=0;
    for(const [p,v] of variants)p.instanceVariant=v;
    for(const t of tables){
      device.queue.writeBuffer(t.buffer,0,t.batch.src);
      stats.initialSourceBytes+=t.batch.src.byteLength;
    }
    for(const {draw,table,group,ids} of streams){
      draw.buffer.handle.destroy();draw.buffer.handle=ids;
      draw.instanceRecords=table;draw.vao.instanceGroup=group;
      draw.vao.attributes=draw.vao.attributes.map(a=>a.stepMode!=='instance'?a:{
        arrayStride:4,buffer:draw.buffer,stepMode:'instance',
        attributes:[{shaderLocation:2,offset:0,format:'uint32'}]
      });
    }
    return true;
  }
  constructor(batch,buffer,stats){
    this.batch=batch;this.buffer=buffer;this.stats=stats;this.changes=new Set();this.full=false;
  }
  invalidate(offsets){
    if(!offsets){this.full=true;this.changes.clear()}
    else if(!this.full)for(const offset of offsets)this.changes.add(offset);
  }
  flush(gpu){
    if(!this.full&&!this.changes.size)return;
    const b=this.batch,src=b.src,stats=this.stats;
    // Queue writes must not overtake recorded draws using the old version.
    if(b.buffer.epoch===gpu.epoch||b.far?.buffer.epoch===gpu.epoch)gpu.submit();
    const write=(start,end)=>{
      gpu.device.queue.writeBuffer(this.buffer,start*4,src,start,end-start);
      stats.sourceBytes+=(end-start)*4;stats.sourceWrites++;
      stats.changedBytes+=(end-start)*4;stats.writes++;
    };
    if(this.full)write(0,src.length);
    else{
      const sorted=Array.from(this.changes).sort((a,b)=>a-b);
      let first=sorted[0],end=first+15;
      for(let j=1;j<sorted.length;j++){
        if(sorted[j]-end>16*15){write(first,end);first=sorted[j]}
        end=sorted[j]+15;
      }
      write(first,end);
    }
    this.full=false;this.changes.clear();
  }
}

if(typeof module!=='undefined'&&module.exports){
  module.exports.compileInstanceIds=compileInstanceIds;
  module.exports.FlintInstanceIds=FlintInstanceIds;
}
