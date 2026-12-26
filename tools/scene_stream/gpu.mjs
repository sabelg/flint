// Native and WebGPU backend ABI. Geometry is immutable and indices are rebased.
// Use only after both referenced pages are resident. A missing fine page
// falls back to the base page, just as it does in the streaming planner.
import {layout} from './renderer.mjs';

export function gpuDraws(scene){
  const {pages}=layout(scene),data=new Float32Array(20*scene.draws.length);
  const ids=new Uint32Array(data.buffer);
  for(const [id,{mesh,matrix:m}] of scene.draws.entries()){
    const {lo,span,error}=scene.meshes[mesh],at=20*id;
    for(let k=0;k<3;k++){
      let x=m[12+k];
      for(let j=0;j<3;j++){
        x+=m[4*j+k]*(lo[j]+span[j]*.5);
        data[at+4+4*j+k]=m[4*j+k]*span[j]*.5;
      }
      data[at+k]=x;
    }
    data[at+3]=error*Math.hypot(m[0],m[1],m[2],m[4],m[5],m[6],m[8],m[9],m[10]);
    const base=pages[2*mesh],fine=scene.pages[2*mesh+1]&&pages[2*mesh+1];
    if(!scene.pages[2*mesh])throw Error('Missing base geometry');
    ids.set([base.first,base.count,fine?.first??0,fine?.count??0],at+16);
  }
  return data;
}

export function gpuCamera(eye,view,height=450,pixelError=2,out=new Float32Array(32)){
  const {forward,right,up,slope,aspect,halfHeight,far}=view,ortho=halfHeight>0;
  if(!(height>0&&pixelError>=0&&Number.isFinite(pixelError)))throw Error('Invalid projection');
  out.set(eye,0);out[3]=height/(2*(ortho?halfHeight:slope));
  for(let k=0;k<3;k++){
    const y=ortho?0:forward[k]*slope,x=y*aspect;
    out[4+k]=forward[k];out[8+k]=-forward[k];
    out[12+k]=x-right[k];out[16+k]=x+right[k];
    out[20+k]=y-up[k];out[24+k]=y+up[k];
  }
  out[7]=ortho?0:-.01;out[11]=far;
  out[15]=out[19]=ortho?halfHeight*aspect:0;
  out[23]=out[27]=ortho?halfHeight:0;
  out[28]=Number(ortho);out[29]=pixelError;
  return out;
}

// One dispatch and one encoder for a set of cameras known together. Supply
// separate attachments per view to retain the images, or reuse a target for
// depth/occlusion tests. Queue writes must precede submission of this encoder.
// afterView can record a copy or another consumer of a completed view.
export function recordCoverageViews(encoder,plan,coverage,matrices,targets,compute={},afterView=null){
  const count=matrices.length/16;
  if(!Number.isInteger(count)||count<1||count>plan.capacity)throw RangeError('Invalid camera batch');
  coverage.setViews(matrices);
  plan.encode(encoder,count,compute);
  for(let i=0;i<count;i++){
    const pass=encoder.beginRenderPass(typeof targets==='function'?targets(i):targets);
    coverage.bind(pass,i);
    plan.draw(pass,i);
    pass.end();
    if(afterView)afterView(encoder,i);
  }
}
