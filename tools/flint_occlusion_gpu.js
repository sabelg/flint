// Same-frame hierarchical depth for ordered, indexed FlintInstanceIds draws.
// Only depth already written by an opaque prefix can reject a later instance.
// No CPU readback, no dependence on a previous camera, no atomic append order.
class FlintOcclusionGPU {
  // The caller identifies the opaque prefix, any animated material tags
  // and eligible remaining batches. Static geometry must supply a local
  // radius about its origin, before the instance's nonuniform scale.
  constructor(gpu,draws,{seedLength=1,animated=[],eligible=b=>!b.glass}={}){
    if(!Number.isInteger(seedLength)||seedLength<1||seedLength>=draws.length||
       !animated.every(id=>Number.isInteger(id)&&id>=0&&id<65536))throw Error('Invalid occlusion policy');
    const moving=animated.map(id=>'t=='+id+'.').join('||')||'false';
    this.gpu=gpu;this.eligible=eligible;
    this.seed=draws.slice(0,seedLength);this.rest=draws.slice(seedLength);
    const d=gpu.device;
    const align=d.limits.minUniformBufferOffsetAlignment;
    this.stride=align*Math.ceil(96/align);
    this.data=new Float32Array(this.stride/4*this.rest.length);
    this.params=d.createBuffer({size:this.data.byteLength,usage:GPUBufferUsage.UNIFORM|GPUBufferUsage.COPY_DST});
    this.groups=new WeakMap();
    this.depth=d.createComputePipeline({layout:'auto',compute:{module:d.createShaderModule({label:'Flint depth tiles',code:`
      @group(0) @binding(0) var src:texture_depth_2d;
      @group(0) @binding(1) var dst:texture_storage_2d<r32float,write>;
      var<workgroup> farthest:array<f32,64>;
      @compute @workgroup_size(8,8)
      fn tile(@builtin(global_invocation_id) p:vec3u,@builtin(local_invocation_index) lane:u32,
              @builtin(workgroup_id) block:vec3u){
        let size=textureDimensions(src);
        farthest[lane]=textureLoad(src,min(size-1u,p.xy),0);
        workgroupBarrier();
        for(var k=32u;k>0u;k>>=1u){
          if(lane<k){farthest[lane]=max(farthest[lane],farthest[lane+k]);}
          workgroupBarrier();
        }
        if(lane==0u){textureStore(dst,block.xy,vec4f(farthest[0]));}
      }`}),entryPoint:'tile'}});
    const layout=d.createBindGroupLayout({entries:[
      {binding:0,visibility:GPUShaderStage.COMPUTE,texture:{sampleType:'unfilterable-float'}},
      ...['read-only-storage','read-only-storage','storage','storage','uniform'].map((type,i)=>
        ({binding:i+1,visibility:GPUShaderStage.COMPUTE,buffer:{type}}))
    ]});
    this.cull=d.createComputePipeline({layout:d.createPipelineLayout({bindGroupLayouts:[layout]}),compute:{
      module:d.createShaderModule({label:'Flint conservative ID compaction',code:`
      struct View { eye:vec4f, right:vec4f, up:vec4f, forward:vec4f, size:vec4f, draw:vec4f }
      @group(0) @binding(0) var zmax:texture_2d<f32>;
      @group(0) @binding(1) var<storage,read> records:array<f32>;
      @group(0) @binding(2) var<storage,read> ids:array<u32>;
      @group(0) @binding(3) var<storage,read_write> kept:array<u32>;
      @group(0) @binding(4) var<storage,read_write> args:array<u32,5>;
      @group(0) @binding(5) var<uniform> v:View;
      fn visible(j:u32)->bool{
        let t=records[j+12u];
        if(${moving}){return true;}
        let c=vec3f(records[j],records[j+1u],records[j+2u])-v.eye.xyz;
        let s=abs(vec3f(records[j+3u],records[j+4u],records[j+5u]));
        let radius=v.draw.w*max(max(s.x,s.y),s.z)+0.025;
        let z=dot(c,v.forward.xyz);
        let front=z-radius;
        let near=v.eye.w;let far=v.forward.w;
        if(!(front>near && z<far+radius)){return true;}
        let lens=vec2f(v.right.w,v.up.w);
        let center=vec2f(dot(c,v.right.xyz),dot(c,v.up.xyz))/(z*lens);
        // Naga negates the offscreen projection Y. Its texture row
        // therefore grows in the direction of the camera up vector.
        let pixel=(center+v.size.zw+1.)*0.5*v.size.xy;
        let pad=0.5*v.size.xy*radius*(abs(center)+1./lens)/front+2.;
        let lo=pixel-pad;let hi=pixel+pad;
        if(any(lo<vec2f(0.))||any(hi>=v.size.xy)||any(hi-lo>vec2f(120.))){return true;}
        let bound=far/(far-near)*(1.-near/front)-0.00001;
        let a=vec2u(lo)/8u;let b=vec2u(hi)/8u;
        for(var y=a.y;y<=b.y;y++){
          for(var x=a.x;x<=b.x;x++){
            if(!(textureLoad(zmax,vec2u(x,y),0).r<bound)){return true;}
          }
        }
        return false;
      }
      var<workgroup> prefix:array<u32,128>;
      var<workgroup> base:u32;
      @compute @workgroup_size(128)
      fn compact(@builtin(local_invocation_index) lane:u32){
        let n=u32(v.draw.x);
        if(lane==0u){base=0u;}
        for(var chunk=0u;chunk<n;chunk+=128u){
          let i=chunk+lane;
          var keep=false;
          if(i<n){keep=visible(ids[i]);}
          prefix[lane]=select(0u,1u,keep);
          workgroupBarrier();
          for(var step=1u;step<128u;step*=2u){
            var prev=0u;
            if(lane>=step){prev=prefix[lane-step];}
            workgroupBarrier();
            prefix[lane]+=prev;
            workgroupBarrier();
          }
          if(keep){kept[base+prefix[lane]-1u]=ids[i];}
          workgroupBarrier();
          if(lane==0u){base+=prefix[127];}
          workgroupBarrier();
        }
        if(lane==0u){
          args[0]=u32(v.draw.y);args[1]=base;args[2]=u32(v.draw.z);args[3]=0u;args[4]=0u;
        }
      }`}),entryPoint:'compact'}});
  }
  filter(dest,eye,right,up,forward,hw,hh,dx,dy,near,far){
    const g=this.gpu,d=g.device;
    let pass=null,index=-1,used=0;
    for(const b of this.rest){
      index++;b.filteredVAO=null;
      if(!b.instanceRecords||!this.eligible(b)||b.count<32||!(b.geometry.bound>0)||
         b.ni>=16777216||(b.offset||0)/4>=16777216)continue;
      if(!pass){
        // A second view in one submission must not overwrite the first
        // camera's uniforms or compacted IDs before it has been consumed.
        if(this.lastEpoch===g.epoch)g.submit();
        this.lastEpoch=g.epoch;g.endPass();
        const w=Math.ceil(dest.w/8),h=Math.ceil(dest.h/8);
        if(this.source!==dest.F.depth){
          if(this.map)g.disposal.push(this.map);
          this.map=d.createTexture({size:[w,h],format:'r32float',usage:GPUTextureUsage.STORAGE_BINDING|GPUTextureUsage.TEXTURE_BINDING});
          this.view=this.map.createView();this.source=dest.F.depth;
          this.groups=new WeakMap();
          this.tile=d.createBindGroup({layout:this.depth.getBindGroupLayout(0),
            entries:[{binding:0,resource:this.source},{binding:1,resource:this.view}]});
        }
        pass=g.commands().beginComputePass({label:'Prefix depth'});
        pass.setPipeline(this.depth);pass.setBindGroup(0,this.tile);pass.dispatchWorkgroups(w,h);pass.end();
        pass=g.commands().beginComputePass({label:'Conservative visibility'});
        pass.setPipeline(this.cull);
      }
      let entry=this.groups.get(b);
      const offset=index*this.stride;
      if(!entry){
        const buffer=b.keptIds??=d.createBuffer({size:b.previous.byteLength,usage:GPUBufferUsage.STORAGE|GPUBufferUsage.VERTEX|GPUBufferUsage.COPY_SRC});
        const args=b.visibilityArgs??=d.createBuffer({size:20,usage:GPUBufferUsage.STORAGE|GPUBufferUsage.INDIRECT|GPUBufferUsage.COPY_SRC});
        const vao={...b.vao,indirectArgs:args,attributes:b.vao.attributes.map(a=>
          a.stepMode==='instance'?{...a,buffer:{handle:buffer}}:a)};
        const group=d.createBindGroup({layout:this.cull.getBindGroupLayout(0),entries:[
          {binding:0,resource:this.view},
          ...[b.instanceRecords.buffer,b.buffer.handle,buffer,args].map((buffer,i)=>({binding:i+1,resource:{buffer}})),
          {binding:5,resource:{buffer:this.params,offset,size:96}}
        ]});
        entry={group,vao};this.groups.set(b,entry);
      }
      this.data.set([...eye,near,...right,hw,...up,hh,...forward,far,dest.w,dest.h,dx,dy,
        b.count,b.ni,(b.offset||0)/4,b.geometry.bound],offset/4);
      used=offset/4+24;b.filteredVAO=entry.vao;b.buffer.epoch=g.epoch;
      pass.setBindGroup(0,entry.group);pass.dispatchWorkgroups(1);
      g.stats.occlusionCandidates=(g.stats.occlusionCandidates||0)+b.count;
    }
    if(pass){pass.end();d.queue.writeBuffer(this.params,0,this.data,0,used)}
  }
}
