// Check the wire layout before reserving storage or fetching any detail pages.
// The content hash identifies bytes, so a reused URL must have one layout.
// v1 emitters used this order implicitly. Never use a JSON object's key
// order as a byte offset, including after a proxy canonicalizes its keys.
const columns=['pos','normal','color','uvs','index','rgba'];
export function orderedColumns(layout){
  const keys=columns.filter(k=>Object.hasOwn(layout,k));
  if(keys.length!==Object.keys(layout).length)throw Error('Unknown column');
  return keys;
}
export function validateScene(scene) {
  const {view,draws,meshes,layers,textureSize}=scene;
  const vec=(v,n)=>Array.isArray(v)&&v.length===n&&v.every(Number.isFinite);
  const integer=v=>Number.isSafeInteger(v)&&v>0;
  if(![1,2].includes(scene.version)||!Array.isArray(draws)||!draws.length||!Array.isArray(meshes)||
    !meshes.length||!Array.isArray(layers)||!integer(textureSize)||textureSize>4096)
    throw Error('Unsupported scene');
  if(!['eye','right','up','forward','sun'].every(k=>vec(view?.[k],3))||
    ![view.slope,view.aspect,view.far,view.halfHeight].every(Number.isFinite)||
    view.aspect<=0||view.far<=.01||view.halfHeight<0||!(view.halfHeight||view.slope>0))
    throw Error('Invalid camera');
  if(view.clip!=null){
    const {fps,matrices}=view.clip;
    if(!Number.isFinite(fps)||fps<=0||!Array.isArray(matrices)||!matrices.length||
      matrices.some(frame=>!Array.isArray(frame)||frame.length!==draws.length||
      frame.some(m=>!vec(m,16)||m[3]||m[7]||m[11]||m[15]!==1)))
      throw Error('Invalid animation clip');
  }
  const seen=new Map(),sizes=new Map();
  function page(p,image=false){
    if(!p?.layout||typeof p.url!=='string'||!p.url||!integer(p.bytes)||p.bytes>536870912)
      throw Error('Invalid page');
    const start=p.offset??0,total=p.bundleBytes??p.bytes;
    if(!Number.isSafeInteger(start)||start<0||!integer(total)||total>536870912||p.bytes>total-start||
       (sizes.has(p.url)&&sizes.get(p.url)!==total))throw Error('Invalid bundle range');
    sizes.set(p.url,total);
    const key=p.url+'#'+start,layout=JSON.stringify(orderedColumns(p.layout).map(k=>[k,p.layout[k]]));
    if(seen.has(key)&&seen.get(key)!==layout)throw Error('Conflicting page layouts');
    seen.set(key,layout);
    const {pos,normal,color,uvs,index,rgba}=p.layout;
    if(image){
      if(Object.keys(p.layout).length!==1||rgba?.[0]!=='Uint8Array'||rgba[1]!==4*textureSize**2||p.bytes!==rgba[1])
        throw Error('Invalid texture page');
      return;
    }
    const n=pos?.[1]/3,w=index?.[0]==='Uint16Array'?2:4;
    if(Object.keys(p.layout).length!==5||!integer(n)||pos[0]!=='Uint16Array'||
       normal?.[0]!=='Int8Array'||normal[1]!==3*n||color?.[0]!=='Uint8Array'||color[1]!==4*n||
       uvs?.[0]!=='Int16Array'||uvs[1]!==2*n||!['Uint16Array','Uint32Array'].includes(index?.[0])||
       !integer(index[1])||index[1]%3||p.bytes!==17*n+w*index[1])
      throw Error('Invalid geometry page');
  }
  for(const m of meshes){
    if(!vec(m.lo,3)||!vec(m.span,3)||m.span.some(v=>v<0)||!vec(m.uvMax,2)||
      !Number.isFinite(m.error)||m.error<0)throw Error('Invalid mesh descriptor');
    page(m.base);if(m.fine)page(m.fine);
  }
  for(const layer of layers)page(layer,true);
  for(const d of draws){
    if(!Number.isInteger(d.mesh)||!meshes[d.mesh]||!Number.isInteger(d.layer)||d.layer<0||d.layer>layers.length||
      !vec(d.color,3)||!vec(d.emission,3)||!vec(d.uvScale,2)||!vec(d.matrix,16)||
      d.matrix[3]||d.matrix[7]||d.matrix[11]||d.matrix[15]!==1)
      throw Error('Invalid affine draw');
  }
  return scene;
}
