'use strict';
// Linear memory is owned by this module. No per-frame copies of scene data.
// Changing the pond reuses the variable-size tail and refreshes all views.
async function loadGolfRuntime(response){
 const bytes=await (await response).arrayBuffer();
 const {instance}=await WebAssembly.instantiate(bytes,{env:Math});
 return instance.exports;
}

function golfRuntime(wasm,scene,red,grid,batches,tiles){
 const {memory}=wasm;
 let cursor=wasm.__heap_base.value;
 function alloc(Type,length,values){
   cursor=Math.ceil(cursor/8)*8;
   const addr=cursor;
   cursor+=length*Type.BYTES_PER_ELEMENT;
   if(cursor>memory.buffer.byteLength)memory.grow(Math.ceil((cursor-memory.buffer.byteLength)/65536));
   if(values)new Type(memory.buffer,addr,length).set(values);
   return addr;
 }
 const doubles=a=>alloc(Float64Array,a.length,a);
 const h=alloc(Uint16Array,scene.h.length),wet=alloc(Uint8Array,red.length/8);
 // Fixed 12 m grid, with offsets into a contiguous list of box references.
 const side=112,indices=new Int32Array(side*side+1),cells=[],unique=new Map(),boxes=[];
 for(let i=0;i<side*side;i++){
   indices[i]=indices.length+cells.length;
   for(const b of grid.get(i%side-25+(Math.floor(i/side)-47)*10000)||[]){
     if(!unique.has(b)){
       unique.set(b,boxes.length);
       boxes.push(b.x,b.y,b.z,b.w,b.h,b.d,b.c,b.s,b.type);
     }
     cells.push(unique.get(b));
   }
 }
 indices[side*side]=indices.length+cells.length;
 const gridPtr=alloc(Int32Array,indices.length+cells.length,[...indices,...cells]);
 const world=alloc(Int32Array,4,[h,wet,gridPtr,doubles(boxes)]),state=alloc(Float64Array,7);
 const spans=[],records=[],layout=[];
 for(const batch of batches)for(const c of batch.spans){
   layout.push(batches.indexOf(batch),c.first,c.count);
   spans.push({batch,first:c.first,count:c.count});
   records.push(c.x,c.z,c.r,(c.far+c.r)**2,Number(c.glass));
 }
 const objects=doubles(records),ground=doubles(tiles.flat()),stride=spans.length+1;
 const desc=alloc(Int32Array,layout.length,layout),runStride=2*spans.length+1;
 const packed=alloc(Int32Array,4*runStride);
 const stats={source:0,submitted:0};
 const length=4*stride+1+tiles.length*2,commands=alloc(Int32Array,length),tail=cursor;
 let pose,draws,runs,waterCull;
 function water(groups,nearby,water){
   cursor=tail;
   new Uint16Array(memory.buffer,h,scene.h.length).set(scene.h);
   const mask=new Uint8Array(memory.buffer,wet,red.length/8);
   mask.fill(0);
   for(let i=0;i<red.length;i++)if(red[i]===180)mask[i>>3]|=1<<(i&7);
   const patches=[];
   for(const {hull,cells} of groups){
     patches.push(...hull,cells.length,0);
     for(const c of cells)patches.push(...c);
   }
   const hulls=doubles(patches),wallCells=new Map(),walls=[];
   let capacity=0;
   for(const [id,list] of nearby){
     wallCells.set(id,{offset:walls.length*8,count:list.length});
     capacity=Math.max(capacity,list.length);
     for(const w of list)walls.push(w.x,w.y,w.z,...w.axes[0],...w.axes[1],...w.axes[2]);
   }
   const wallBase=doubles(walls),scratch=alloc(Float64Array,16+20*capacity);
   const n=water.length/4,levels=doubles(Array.from({length:n},(_,i)=>water[i*4+2]));
   const output=alloc(Float64Array,6*n),out=new Float64Array(memory.buffer,output,n*6);
   pose=new Float64Array(memory.buffer,state,7);
   draws=new Int32Array(memory.buffer,commands,length);
   runs=new Int32Array(memory.buffer,packed,4*runStride);
   const size=patches.length;
   waterCull=(x,y,z,fx,fz,sp,cp,sx,sy,planes)=>{
     const list=wallCells.get(Math.floor(x/16)+65536*Math.floor(z/16));
     wasm.aspen_water(hulls,size,wallBase+(list?.offset||0),list?.count||0,scratch,output,levels,n,x,y,z,fx,fz,sp,cp,sx,sy);
     planes.length=0;
     for(let i=0;i<n;i++){
       const k=i*6;
       if(out[k])planes.push({id:i+1,level:water[i*4+2],area:out[k+1],rect:[out[k+2],out[k+3],out[k+4],out[k+5]]});
     }
   };
 }
 return {
   water,stats,batching:true,get visibleWater(){return waterCull},get bytes(){return memory.buffer.byteLength},
   support(x,z,y,check){
     const value=wasm.aspen_support(world,x,z,y,check);
     return value===-1e30?NaN:value;
   },
   move(loc,yaw,pitch,feet,walkTime,dt,f,r,v,turn,tilt,speed,fly){
     pose[0]=loc[0];pose[1]=loc[1];pose[2]=loc[2];pose[3]=yaw;pose[4]=pitch;pose[5]=feet;pose[6]=walkTime;
     wasm.aspen_move(world,state,dt,f,r,v,turn,tilt,speed,fly);
     return pose;
   },
   view(x,z,fx,fz,cone,cx,cz,shadow,fine){
     stats.source=stats.submitted=0;
     if(wasm.aspen_view(objects,spans.length,ground,tiles.length,commands,x,z,fx,fz,cone,cx,cz,
                        shadow,fine,desc,this.batching?packed:0)!==0)throw Error('Invalid visible draw range');
   },
   objects(pass,stream){
     const merged=this.batching,src=merged?runs:draws,base=stream*(merged?runStride:stride);
     const step=merged?2:1,end=base+src[base]*step;
     stats.source+=draws[stream*stride];stats.submitted+=src[base];
     let bound=null;
     for(let i=base+1;i<=end;i+=step){
       const c=spans[src[i]],b=c.batch;
       if(b!==bound){
         pass.setVertexBuffer(0,b.v);pass.setVertexBuffer(1,b.instances);pass.setIndexBuffer(b.i,'uint32');
         bound=b;
       }
       pass.drawIndexed(b.count,merged?src[i+1]:c.count,0,0,c.first);
     }
   },
   terrain(pass){
     const base=4*stride,end=base+draws[base];
     for(let i=base+1;i<end;i+=2)pass.drawIndexed(draws[i+1]-draws[i],1,draws[i]);
   }
 };
}
