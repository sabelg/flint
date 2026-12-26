// Preserve all original translation traces. Two additional paths exercise the
// camera basis and projection. Derive a focus distance per scene, avoiding
// absolute translations that move beyond a small scene in a single step.
export function cameraPath(scene,tag,offsets){
  const {view,draws,meshes}=scene,{eye,forward,right,up}=view;
  const depths=draws.map(d=>{
    const m=d.matrix,mesh=meshes[d.mesh];
    let depth=0;
    for(let k=0;k<3;k++){
      let x=m[12+k]-eye[k];
      for(let j=0;j<3;j++)x+=m[4*j+k]*(mesh.lo[j]+.5*mesh.span[j]);
      depth+=x*forward[k];
    }
    return depth;
  }).filter(x=>x>.01&&x<view.far).sort((a,b)=>a-b);
  const radius=depths[depths.length>>1]||1;
  return offsets.map((delta,j)=>{
    const e=eye.map((x,k)=>x+delta[k]);
    e.camera=view;
    if(tag==='look-at'||tag==='turn-zoom'){
      const a=2*Math.PI*j/offsets.length,yaw=.4*Math.sin(a),pitch=.15*Math.sin(2*a);
      const y=forward.map((v,k)=>v*Math.cos(yaw)+right[k]*Math.sin(yaw));
      const r=right.map((v,k)=>v*Math.cos(yaw)-forward[k]*Math.sin(yaw));
      const f=y.map((v,k)=>v*Math.cos(pitch)+up[k]*Math.sin(pitch));
      const u=up.map((v,k)=>v*Math.cos(pitch)-y[k]*Math.sin(pitch));
      const zoom=tag==='turn-zoom'?1+.25*Math.sin(3*a):1;
      if(tag==='look-at')for(let k=0;k<3;k++)e[k]+=radius*(forward[k]-f[k]);
      e.camera={...view,forward:f,right:r,up:u,slope:view.slope*zoom,halfHeight:view.halfHeight*zoom};
    }
    return e;
  });
}
