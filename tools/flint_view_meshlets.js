// Static, indexed triangle meshes in world coordinates. Each 64-triangle
// block gets a conservative AABB. Preserve the source vertex and index data.
class FlintViewMeshlets {
  constructor(gpu,positions,indices,source,offset=0,count=indices.length-offset){
    if(count%3||offset%3||count+offset>indices.length||!count)throw Error('Invalid meshlet span');
    const d=gpu.device,usage=GPUBufferUsage;
    this.gpu=gpu;
    this.blocks=Math.ceil(count/192);
    const bounds=new Float32Array(this.blocks*8);
    for(let j=0;j<this.blocks;j++){
      const i=j*8,start=offset+j*192,end=Math.min(offset+count,start+192);
      bounds.set([Infinity,Infinity,Infinity,start,-Infinity,-Infinity,-Infinity,end-start],i);
      for(let k=start;k<end;k++){
        const v=indices[k]*3;
        for(let c=0;c<3;c++){
          bounds[i+c]=Math.min(bounds[i+c],positions[v+c]);
          bounds[i+c+4]=Math.max(bounds[i+c+4],positions[v+c]);
        }
      }
    }
    const storage=(size,flags=0)=>d.createBuffer({size,usage:usage.STORAGE|usage.COPY_DST|flags});
    const boxes=storage(bounds.byteLength);
    d.queue.writeBuffer(boxes,0,bounds);
    this.args=storage(20,usage.INDIRECT);this.visible=storage(count*4,usage.INDEX);
    d.queue.writeBuffer(this.args,0,new Uint32Array([0,1,0,0,0]));
    if(!gpu.meshletPipeline){
      const module=d.createShaderModule({code:`
        struct Box { lo:vec4f, hi:vec4f }
        struct View { eye:vec4f, right:vec4f, up:vec4f, forward:vec4f }
        @group(0) @binding(0) var<storage,read> boxes:array<Box>;
        @group(0) @binding(1) var<storage,read> src:array<u32>;
        @group(0) @binding(2) var<storage,read_write> outIndices:array<u32>;
        @group(0) @binding(3) var<storage,read_write> args:array<atomic<u32>>;
        @group(0) @binding(4) var<uniform> view:View;
        var<workgroup> dest:u32;
        fn outside(center:vec3f,extent:vec3f,n:vec3f,clip:f32)->bool{
          return dot(center,n)+dot(extent,abs(n))<clip-0.05;
        }
        @compute @workgroup_size(64)
        fn compact(@builtin(workgroup_id) group:vec3u,@builtin(local_invocation_index) lane:u32){
          let box=boxes[group.x];
          let center=(box.hi.xyz+box.lo.xyz)*0.5-view.eye.xyz;
          let extent=(box.hi.xyz-box.lo.xyz)*0.5;
          let f=view.forward.xyz;
          let x=f*view.right.w;
          let y=f*view.up.w;
          if(outside(center,extent,f,view.eye.w) || outside(center,extent,-f,-view.forward.w) ||
             outside(center,extent,x+view.right.xyz,0.) || outside(center,extent,x-view.right.xyz,0.) ||
             outside(center,extent,y+view.up.xyz,0.) || outside(center,extent,y-view.up.xyz,0.)){return;}
          let size=u32(box.hi.w);
          if(lane==0u){dest=atomicAdd(&args[0],size);}
          workgroupBarrier();
          let srcBase=u32(box.lo.w);
          for(var i=lane;i<size;i+=64u){outIndices[dest+i]=src[srcBase+i];}
        }`});
      gpu.meshletPipeline=d.createComputePipeline({layout:'auto',compute:{module,entryPoint:'compact'}});
    }
    this.views=new Map();
    this.group=slot=>{
      if(!this.views.has(slot)){
        const params=d.createBuffer({size:64,usage:usage.UNIFORM|usage.COPY_DST});
        const entries=[boxes,source.handle,this.visible,this.args,params].map((buffer,binding)=>({binding,resource:{buffer}}));
        const group=d.createBindGroup({layout:gpu.meshletPipeline.getBindGroupLayout(0),entries});
        this.views.set(slot,{params,group});
      }
      return this.views.get(slot);
    };
  }
  cull(slot,eye,right,up,forward,lens,near,far){
    const gpu=this.gpu,{params,group}=this.group(slot);
    gpu.device.queue.writeBuffer(params,0,new Float32Array([...eye,near,...right,lens[0],...up,lens[1],...forward,far]));
    gpu.endPass();
    const encoder=gpu.commands();
    encoder.clearBuffer(this.args,0,4);
    const pass=encoder.beginComputePass();
    pass.setPipeline(gpu.meshletPipeline);pass.setBindGroup(0,group);
    pass.dispatchWorkgroups(this.blocks);pass.end();
    gpu.stats.meshletViews=(gpu.stats.meshletViews||0)+1;
    return this;
  }
}
