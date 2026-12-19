// Static, position-only triangle lists such as coverage or depth passes.
// The vertex shader must take all other inputs from the draw/instance, not
// from vertex_index. Shaded meshes with per-vertex attributes need weldPage.
import {layout} from './renderer.mjs';

export function gpuCoverageGeometry(scene,g=layout(scene),{narrow=true}={}){
  // Each of the three unsigned 16-bit lanes fits exactly into a 48-bit key.
  // Mapping in first-use order drops unreferenced vertices and keeps the
  // working set local even for triangle soup. No triangle is moved or removed.
  const dictionary=new Map();
  const positions=new Float32Array(3*g.vertices);
  const indices=new Uint32Array(g.indices);
  let vertices=0;
  g.pages.forEach(({first,count,vertices:localCount},id)=>{
    const page=scene.pages[id];
    if(!page||!(page.pos instanceof Uint16Array)||page.pos.length!==3*localCount||
       !(page.index instanceof Uint16Array||page.index instanceof Uint32Array)||page.index.length!==count)
      throw Error('Expected a resident packed mesh page at '+id);
    const {pos,index}=page;
    // One-based IDs let zero denote an unseen local vertex. Index ranges
    // remain exactly those produced by gpuDraws, including coarse/fine LOD.
    const remap=new Uint32Array(localCount);
    for(let i=0;i<count;i++){
      const local=index[i];
      if(local>=localCount)throw Error('Mesh index outside page '+id);
      let mapped=remap[local];
      if(!mapped){
        const j=3*local,x=pos[j],y=pos[j+1],z=pos[j+2];
        const key=(x*65536+y)*65536+z;
        mapped=dictionary.get(key);
        if(!mapped){
          const p=3*vertices;
          positions[p]=x/65535;positions[p+1]=y/65535;positions[p+2]=z/65535;
          mapped=++vertices;
          // Bound auxiliary hash storage for unusually large scenes. A
          // forgotten duplicate only costs an extra vertex, never a bad ID.
          if(dictionary.size===1048576)dictionary.clear();
          dictionary.set(key,mapped);
        }
        remap[local]=mapped;
      }
      indices[first+i]=mapped-1;
    }
  });
  // Avoid 0xffff, which can be interpreted as a primitive-restart sentinel.
  // The caller pads WebGPU uploads to four bytes, never the draw ranges.
  const small=narrow&&vertices<=65535;
  return {
    pos:positions.subarray(0,3*vertices),
    idx:small?new Uint16Array(indices):indices,
    indexFormat:small?'uint16':'uint32',
    stats:{verticesBefore:g.vertices,verticesAfter:vertices,indexCount:g.indices}
  };
}
