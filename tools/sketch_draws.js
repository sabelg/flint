// The clip planes match the asymmetric handedness and depth ranges of the vertex shader.
function flintClipPlanes(eye, forward, right, up, slope, aspect, halfHeight, far) {
  const plane = (normal, offset) => [...normal, offset - normal.reduce((v, n, i) => v + n * eye[i], 0)];
  const planes = [plane(forward, halfHeight > 0 ? 0 : -.01), plane(forward.map(v => -v), far)];
  for (const [axis, scale] of [[right, aspect], [up, 1]]) {
    for (const sign of [-1, 1]) {
      const normal = axis.map((v, i) => sign * v + (halfHeight > 0 ? 0 : forward[i] * slope * scale));
      planes.push(plane(normal, halfHeight > 0 ? halfHeight * scale : 0));
    }
  }
  return planes;
}

// Backend-agnostic AABB frustum visibility test (shared by WebGPU Tier-1 and WebGL2 Tier-0).
function flintVisibleInFrustum(planes, mesh, matrix) {
  if (!planes || !planes.length || !mesh?.source?.positions?.length) return true;
  const box = flintMeshBounds(mesh);
  const [x,y,z] = box.center, [ex,ey,ez] = box.extent, m = matrix;
  const cx = m[0]*x+m[4]*y+m[8]*z+m[12], cy = m[1]*x+m[5]*y+m[9]*z+m[13];
  const cz = m[2]*x+m[6]*y+m[10]*z+m[14];
  for (const [a,b,c,d] of planes) {
    // Project the transformed local box, including nonuniform scales and shears.
    const radius = ex*Math.abs(a*m[0]+b*m[1]+c*m[2]) + ey*Math.abs(a*m[4]+b*m[5]+c*m[6]) +
                   ez*Math.abs(a*m[8]+b*m[9]+c*m[10]);
    const distance = a*cx+b*cy+c*cz+d;
    const epsilon = .0001 + 1e-6*(Math.abs(a*cx)+Math.abs(b*cy)+Math.abs(c*cz)+Math.abs(d)+radius);
    if (distance + radius < -epsilon) return false;
  }
  return true;
}

function createFlintDrawPlanner(gl, cacheBounds=true) {
  let instanceBuffer = null, configured = new WeakSet(), staging = new Float32Array(0);
  function restore() {
    instanceBuffer = gl ? gl.createBuffer() : null;
    configured = new WeakSet();
    staging = new Float32Array(0);
  }
  restore();
  // The live viewer can reuse transformed axes across camera changes. A
  // mutable transform is compared by value, never just by object identity.
  const records=new WeakMap();
  let current=null,epoch=0;
  const planeData=new Float64Array(24);
  function classify(planes,mesh,m){
    if(!planes||!planes.length||!mesh?.source?.positions?.length)return 1;
    if(planes!==current){
      let rotated=!current;
      for(let j=0;j<6;j++){
        const p=planes[j],b=j*4;
        for(let k=0;k<3;k++)if(planeData[b+k]!==p[k])rotated=true;
        planeData.set(p,b);
      }
      if(rotated)epoch++;
      current=planes;
    }
    let rec=records.get(m);
    if(!rec){
      rec={values:new Float64Array(16),axes:new Float64Array(12),r:new Float64Array(6)};
      records.set(m,rec);
    }
    const a=rec.axes;
    let dirty=!cacheBounds||rec.mesh!==mesh||rec.revision!==mesh.positionRevision||rec.positions!==mesh.source.positions;
    for(let j=0;j<16&&!dirty;j++)dirty=rec.values[j]!==m[j];
    if(dirty){
      const box=flintMeshBounds(mesh);
      rec.mesh=mesh;rec.positions=mesh.source.positions;rec.revision=mesh.positionRevision;
      rec.values.set(m);rec.epoch=-1;
      for(let j=0;j<3;j++){
        a[j]=m[j]*box.center[0]+m[4+j]*box.center[1]+m[8+j]*box.center[2]+m[12+j];
        for(let k=0;k<3;k++)a[j+3+3*k]=m[4*k+j]*box.extent[k];
      }
    }
    if(rec.epoch!==epoch){rec.mask=0;rec.epoch=epoch;}
    let state=2;
    for(let j=0;j<6;j++){
      const b=4*j,u=planeData[b],v=planeData[b+1],w=planeData[b+2],off=planeData[b+3];
      if(!(rec.mask&(1<<j))){
        rec.r[j]=Math.abs(u*a[3]+v*a[4]+w*a[5])+Math.abs(u*a[6]+v*a[7]+w*a[8])+Math.abs(u*a[9]+v*a[10]+w*a[11]);
        rec.mask|=1<<j;
      }
      const x=u*a[0],y=v*a[1],z=w*a[2],d=x+y+z+off,r=rec.r[j];
      const margin=.0001+1e-6*(Math.abs(x)+Math.abs(y)+Math.abs(z)+Math.abs(off)+r);
      if(d+r < -margin)return 0;
      if(d-r <= margin)state=1;
    }
    return state;
  }
  function visible(planes, mesh, matrix) {
    return flintVisibleInFrustum(planes, mesh, matrix);
  }
  function same(a,b) {
    if (a === b) return true;
    if (!a || !b || a.length !== b.length) return false;
    for (let i=0; i<a.length; i++) if (a[i] !== b[i]) return false;
    return true;
  }
  function compatible(a,b) {
    return a.id === b.id && !a.wire && !b.wire && !a.blend && !b.blend && a.uvMask === b.uvMask && a.occlusionStrength === b.occlusionStrength &&
      (a.customShaderId ?? -1) === (b.customShaderId ?? -1) && Boolean(a.isWater) === Boolean(b.isWater) &&
      (a.detailMap || 0) === (b.detailMap || 0) &&
      same(a.color,b.color) && same(a.emission,b.emission) && same(a.surface,b.surface) &&
      same(a.uvScale,b.uvScale) && same(a.coat,b.coat) && a.specular===b.specular && same(a.sheen,b.sheen) && same(a.maps,b.maps);
  }
  function instances(mesh, draws, start, end) {
    if (!gl) return;
    const count = end-start, floats = count*16;
    gl.bindBuffer(gl.ARRAY_BUFFER, instanceBuffer);
    if (floats > staging.length) {
      staging = new Float32Array(2 ** Math.ceil(Math.log2(floats)));
      gl.bufferData(gl.ARRAY_BUFFER, staging.byteLength, gl.DYNAMIC_DRAW);
    }
    for (let i=start; i<end; i++) staging.set(draws[i].matrix, (i-start)*16);
    gl.bufferSubData(gl.ARRAY_BUFFER, 0, staging, 0, floats);
    if (!configured.has(mesh.vao)) {
      for (let column=0; column<4; column++) {
        const location = 4+column;
        gl.enableVertexAttribArray(location);
        gl.vertexAttribPointer(location, 4, gl.FLOAT, false, 64, column*16);
        gl.vertexAttribDivisor(location, 1);
      }
      configured.add(mesh.vao);
    }
    if (mesh.indices) gl.drawElementsInstanced(gl.TRIANGLES, mesh.indices, gl.UNSIGNED_INT, 0, count);
    else gl.drawArraysInstanced(gl.TRIANGLES, 0, mesh.vertices, count);
  }
  return {visible, classify, compatible, instances, restore};
}

// Change the backing resolution only after sustained pressure or sustained headroom.
// Idle gaps and interrupted animation frames are excluded from the moving-frame sample.
function flintAdaptiveResolution(enabled) {
  let scale=1, sum=0, count=0, slow=0, quick=0;
  function reset(){sum=0;count=0;slow=0;quick=0}
  return {
    sample(ms){
      if(!enabled)return 1;
      if(ms<=0||ms>250){reset();return scale}
      sum+=ms;count++;
      if(sum<1100 || count<8)return scale;
      const mean=sum/count;sum=0;count=0;
      slow=mean>35?slow+1:0;quick=mean<24?quick+1:0;
      if(slow>=2){scale=Math.max(.625,scale-.125);reset()}
      else if(quick>=4){scale=Math.min(1,scale+.0625);reset()}
      return scale;
    },
    reset,
  };
}

// Collapse nearby corners for the colour pass of explicitly opted-in static scenery.
// Queries, vertex edits, silhouettes in the shadow map, and all close views retain the source.
function flintDistantMesh(mesh) {
  const src=mesh.source,pos=src.positions,idx=src.indices;
  if(!idx || idx.length<300 || mesh.mutable)return null;
  const bounds=flintMeshBounds(mesh), cell=Math.max(...bounds.extent)*2/(idx.length<3000?10:18);
  if(!(cell>0))return null;
  const cells=new Map(),corners=new Map(),representatives=[],remap=new Uint32Array(mesh.vertices),triangles=[];
  const spatial=new Uint32Array(mesh.vertices),centers=[];
  for(let i=0;i<mesh.vertices;i++){
    const grid=[0,1,2].map(k=>Math.round((pos[i*3+k]-bounds.center[k])/cell));
    const positionKey=grid.join(',');
    if(!cells.has(positionKey)){cells.set(positionKey,centers.length);centers.push([0,0,0,0])}
    const id=spatial[i]=cells.get(positionKey),center=centers[id];
    for(let k=0;k<3;k++)center[k]+=pos[i*3+k];
    center[3]++;
    // Separate broad UV chart regions and opposing faces to preserve sampled materials.
    if(src.uvs?.length)grid.push(Math.floor(src.uvs[2*i]*8),Math.floor(src.uvs[2*i+1]*8));
    if(src.normals?.length)for(let k=0;k<3;k++)grid.push(Math.round(src.normals[i*3+k]));
    const key=grid.join(',');
    if(!corners.has(key)){corners.set(key,representatives.length);representatives.push(i)}
    remap[i]=corners.get(key);
  }
  for(let i=0;i<idx.length;i+=3){
    const a=idx[i],b=idx[i+1],c=idx[i+2];
    if(spatial[a]!==spatial[b] && spatial[b]!==spatial[c] && spatial[c]!==spatial[a])triangles.push(remap[a],remap[b],remap[c]);
  }
  if(!triangles.length || triangles.length>=idx.length*.96)return null;
  function column(data,n){
    if(!data?.length)return data;
    const result=new data.constructor(representatives.length*n);
    representatives.forEach((v,i)=>result.set(data.subarray(v*n,(v+1)*n),i*n));return result;
  }
  const positions=new Float32Array(3*representatives.length);
  representatives.forEach((v,i)=>{
    const center=centers[spatial[v]];
    for(let k=0;k<3;k++)positions[3*i+k]=center[k]/center[3];
  });
  return {vertices:representatives.length,indices:triangles.length,source:{
    positions,normals:column(src.normals,3),uvs:column(src.uvs,2),
    uvs1:column(src.uvs1,2),colors:column(src.colors,4),indices:new Uint32Array(triangles)}};
}

function flintSceneryDetail(rules,geometry,upload) {
  const alternatives=new WeakMap(),thresholds=new WeakMap(),levels=new Map();
  return (draw,eye)=>{
    if(!rules?.length || !draw.names || draw.wire || draw.handle>=0x40000000)return draw;
    if(!thresholds.has(draw.names)){
      const r=rules.find(r=>Number.isFinite(r.distance) && r.distance>0 &&
        draw.names.some(n=>n===r.name||(r.prefix && n.startsWith(r.prefix))));
      thresholds.set(draw.names,r?.distance||0);
    }
    const threshold=thresholds.get(draw.names),mesh=geometry[draw.id];
    if(!threshold || !mesh || mesh.mutable)return draw;
    const m=draw.matrix, key=draw.owner??draw.handle;
    const distance=Math.hypot(m[12]-eye[0],m[13]-eye[1],m[14]-eye[2]);
    const far=distance>threshold*(levels.get(key) ? .90 : 1.10);
    levels.set(key,far);
    if(!far)return draw;
    if(!alternatives.has(mesh)){
      const low=flintDistantMesh(mesh);
      if(low){upload(low);alternatives.set(mesh,geometry.push(low)-1)}
      else alternatives.set(mesh,-1);
    }
    const id=alternatives.get(mesh);
    return id<0?draw:{...draw,id};
  };
}
