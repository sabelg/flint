// The capture host samples Flint's native bone transforms at 24 Hz. Each model
// instance has its own clock and transition. Vertices and lighting normals use
// the same four joint weights as the headless native renderer.
async function createFlintClips(element, draws, geometry) {
  const packed = Uint8Array.from(atob(element.textContent), c => c.charCodeAt(0));
  const buffer = await new Response(new Blob([packed]).stream().pipeThrough(new DecompressionStream("deflate"))).arrayBuffer();
  const view = new DataView(buffer), decoder = new TextDecoder();
  let offset = 0;
  function uint() { const v = view.getUint32(offset,true); offset += 4; return v; }
  function float() { const v = view.getFloat32(offset,true); offset += 4; return v; }
  function array(Type, n) {
    const start = offset;
    offset += n * 4;
    return start % 4 ? new Type(buffer.slice(start,offset)) : new Type(buffer,start,n);
  }
  function text() {
    const size = uint(), data = new Uint8Array(buffer,offset,size);
    offset += size;
    return decoder.decode(data);
  }
  const version = uint();
  if (version !== 1 && version !== 2) throw Error("Unsupported animation capture");
  const byOwner = new Map(draws.map(d => [d.owner,d.handle]));
  const byDraw = new Map(), ownerDepth = new Map(), transforms = new Map(), instances = [];
  function bind(handle, instance, depth) {
    if (handle === undefined || depth >= (ownerDepth.get(handle) ?? Infinity)) return;
    ownerDepth.set(handle,depth);
    byDraw.set(handle,instance);
  }
  for (let i=0, count=uint(); i<count; i++) {
    const parts = [], clips = new Map();
    const instance = {parts, clips, matrices:[], active:null, time:0, rate:1, previous:null};
    let stride = 0;
    if(version===2){
      const depthByOwner = new Map();
      for(let n=uint();n>0;n--){
        const owner=uint(), depth=uint();
        depthByOwner.set(owner,depth);
        bind(byOwner.get(owner),instance,depth);
      }
      for(let n=uint();n>0;n--){
        const owner=uint(),handle=byOwner.get(owner);
        if(handle!==undefined){
          let entry=transforms.get(handle);
          if(!entry)transforms.set(handle,entry={tracks:[],matrix:new Float32Array(16)});
          entry.tracks.push({instance,offset:stride,depth:depthByOwner.get(owner)});
        }
        instance.matrices.push(stride);
        stride+=12;
      }
    }
    for (let j=0, size=uint(); j<size; j++) {
      const handle=byOwner.get(uint()), bones=uint(), vertices=uint();
      const morphs=version===2?uint():0;
      const positions=array(Float32Array,3*vertices), normals=array(Float32Array,3*vertices);
      const influences=bones?4*vertices:0;
      const joints=array(Uint32Array,influences), weights=array(Float32Array,influences);
      const dp=array(Float32Array,3*vertices*morphs), dn=array(Float32Array,3*vertices*morphs);
      if (handle !== undefined) {
        parts.push({positions,normals,joints,weights,dp,dn,bones,morphs,offset:stride,handle,vertices});
        if(version===1)byDraw.set(handle,instance);
      }
      for(let bone=0;bone<bones;bone++)instance.matrices.push(stride+bone*12);
      stride += bones*12+morphs;
    }
    for(let j=0,size=uint(); j<size; j++){
      const name=text(), duration=float(), samples=uint();
      clips.set(name,{duration,samples,frames:array(Float32Array,samples*stride)});
    }
    instance.palette = new Float32Array(stride);
    instances.push(instance);
  }
  for(const entry of transforms.values())entry.tracks.sort((a,b)=>b.depth-a.depth);
  if(offset!==buffer.byteLength)throw Error("Invalid skeleton capture");
  function skin(part,palette) {
    const {positions:p,normals:n,joints,weights,offset} = part;
    const target=part.target ??= geometry.skinTarget(part.handle,part.vertices);
    for(let v=0;v<part.vertices;v++){
      const i=v*3;
      let x=p[i], y=p[i+1], z=p[i+2], nx=n[i], ny=n[i+1], nz=n[i+2];
      for(let k=0;k<part.morphs;k++){
        const w=palette[offset+part.bones*12+k], j=k*part.vertices*3+i;
        x+=w*part.dp[j];y+=w*part.dp[j+1];z+=w*part.dp[j+2];
        nx+=w*part.dn[j];ny+=w*part.dn[j+1];nz+=w*part.dn[j+2];
      }
      let px=0,py=0,pz=0,ax=0,ay=0,az=0,sum=0;
      for(let k=v*4;part.bones && k<v*4+4;k++){
        const w=weights[k]; if(!w)continue;
        const b=offset+joints[k]*12;
        px+=w*(palette[b]*x+palette[b+3]*y+palette[b+6]*z+palette[b+9]);
        py+=w*(palette[b+1]*x+palette[b+4]*y+palette[b+7]*z+palette[b+10]);
        pz+=w*(palette[b+2]*x+palette[b+5]*y+palette[b+8]*z+palette[b+11]);
        ax+=w*(palette[b]*nx+palette[b+3]*ny+palette[b+6]*nz);
        ay+=w*(palette[b+1]*nx+palette[b+4]*ny+palette[b+7]*nz);
        az+=w*(palette[b+2]*nx+palette[b+5]*ny+palette[b+8]*nz);
        sum+=w;
      }
      const position=target.positions, normal=target.normals;
      position[i]=sum?px/sum:x;position[i+1]=sum?py/sum:y;position[i+2]=sum?pz/sum:z;
      normal[i]=sum?ax:nx;normal[i+1]=sum?ay:ny;normal[i+2]=sum?az:nz;
    }
    target.commit();
  }
  function sample(clip, seconds, loop, output) {
    const t=loop&&clip.duration ? ((seconds%clip.duration)+clip.duration)%clip.duration : Math.max(0,Math.min(clip.duration,seconds));
    const frame=clip.duration?t/clip.duration*(clip.samples-1):0;
    const left=Math.floor(frame), frac=frame-left;
    const a=left*output.length,b=Math.min(left+1,clip.samples-1)*output.length;
    for(let k=0;k<output.length;k++)output[k]=clip.frames[a+k]+(clip.frames[b+k]-clip.frames[a+k])*frac;
  }
  // Capture stores affine matrices, including scale and shear from parent nodes.
  // Factor each basis into rotation times an upper-triangular stretch matrix.
  // Keeping the handedness in sz also preserves mirrored poses.
  function decomposeBasis(m, i, result) {
    const sx=Math.hypot(m[i],m[i+1],m[i+2]);
    if(sx<1e-8)return false;
    const xx=m[i]/sx, xy=m[i+1]/sx, xz=m[i+2]/sx;
    const shearXY=xx*m[i+3]+xy*m[i+4]+xz*m[i+5];
    let yx=m[i+3]-xx*shearXY, yy=m[i+4]-xy*shearXY, yz=m[i+5]-xz*shearXY;
    const sy=Math.hypot(yx,yy,yz);
    if(sy<1e-8)return false;
    yx/=sy;yy/=sy;yz/=sy;
    const zx=xy*yz-xz*yy, zy=xz*yx-xx*yz, zz=xx*yy-xy*yx;
    // Choose the largest quaternion component for a stable division even at a half turn.
    const trace=xx+yy+zz;
    if(trace>0){
      const q=Math.sqrt(1+trace)*2;
      result[0]=(yz-zy)/q;result[1]=(zx-xz)/q;result[2]=(xy-yx)/q;result[3]=q/4;
    }else if(xx>=yy && xx>=zz){
      const q=Math.sqrt(1+xx-yy-zz)*2;
      result[0]=q/4;result[1]=(yx+xy)/q;result[2]=(zx+xz)/q;result[3]=(yz-zy)/q;
    }else if(yy>=zz){
      const q=Math.sqrt(1-xx+yy-zz)*2;
      result[0]=(yx+xy)/q;result[1]=q/4;result[2]=(zy+yz)/q;result[3]=(zx-xz)/q;
    }else{
      const q=Math.sqrt(1-xx-yy+zz)*2;
      result[0]=(zx+xz)/q;result[1]=(zy+yz)/q;result[2]=q/4;result[3]=(xy-yx)/q;
    }
    result[4]=sx;result[5]=sy;result[6]=zx*m[i+6]+zy*m[i+7]+zz*m[i+8];
    result[7]=shearXY;result[8]=xx*m[i+6]+xy*m[i+7]+xz*m[i+8];
    result[9]=yx*m[i+6]+yy*m[i+7]+yz*m[i+8];
    return true;
  }
  const fromBasis=new Float64Array(10), toBasis=new Float64Array(10);
  function blendBasis(from, to, i, t) {
    if(t===0){to.set(from.subarray(i,i+9),i);return}
    let same=true;
    for(let k=i;k<i+9;k++)if(from[k]!==to[k]){same=false;break}
    if(same)return;
    if(!decomposeBasis(from,i,fromBasis) || !decomposeBasis(to,i,toBasis)){
      // Singular endpoints do not determine an orientation.
      for(let k=i;k<i+9;k++)to[k]=from[k]+t*(to[k]-from[k]);
      return;
    }
    let dot=0;
    for(let k=0;k<4;k++)dot+=fromBasis[k]*toBasis[k];
    let a=1-t,b=t;
    if(Math.abs(dot)<.9995){
      const angle=Math.acos(Math.abs(dot)), divisor=Math.sin(angle);
      a=Math.sin((1-t)*angle)/divisor;b=Math.sin(t*angle)/divisor;
    }
    if(dot<0)b=-b;
    const x=a*fromBasis[0]+b*toBasis[0], y=a*fromBasis[1]+b*toBasis[1];
    const z=a*fromBasis[2]+b*toBasis[2], w=a*fromBasis[3]+b*toBasis[3];
    const unit=2/(x*x+y*y+z*z+w*w);
    const xx=1-unit*(y*y+z*z), xy=unit*(x*y+w*z), xz=unit*(x*z-w*y);
    const yx=unit*(x*y-w*z), yy=1-unit*(x*x+z*z), yz=unit*(y*z+w*x);
    const zx=unit*(x*z+w*y), zy=unit*(y*z-w*x), zz=1-unit*(x*x+y*y);
    for(let k=4;k<10;k++)toBasis[k]=fromBasis[k]+t*(toBasis[k]-fromBasis[k]);
    const sx=toBasis[4],sy=toBasis[5],sz=toBasis[6];
    const shearXY=toBasis[7],shearXZ=toBasis[8],shearYZ=toBasis[9];
    to[i]=xx*sx;to[i+1]=xy*sx;to[i+2]=xz*sx;
    to[i+3]=xx*shearXY+yx*sy;to[i+4]=xy*shearXY+yy*sy;to[i+5]=xz*shearXY+yz*sy;
    to[i+6]=xx*shearXZ+yx*shearYZ+zx*sz;
    to[i+7]=xy*shearXZ+yy*shearYZ+zy*sz;
    to[i+8]=xz*shearXZ+yz*shearYZ+zz*sz;
  }
  function crossfade(model, t) {
    const out=model.palette, from=model.previous;
    // Translation and morph weights are scalar channels between the 3x3 bases.
    let k=0;
    for(const start of model.matrices){
      for(;k<start;k++)out[k]=from[k]+t*(out[k]-from[k]);
      blendBasis(from,out,start,t);
      k=start+9;
    }
    for(;k<out.length;k++)out[k]=from[k]+t*(out[k]-from[k]);
  }
  return {
    resolve(draw) {
      const entry=transforms.get(draw.handle);
      if(!entry)return draw;
      let source=draw.matrix;
      for(const {instance,offset} of entry.tracks){
        if(!instance.sampled)continue;
        // Start with the authored (or guest-positioned) transform. Postmultiply
        // each animated local delta from the outermost model to the innermost.
        const out=entry.matrix, delta=instance.palette;
        for(let r=0;r<4;r++){
          const a=source[r],b=source[4+r],c=source[8+r],d=source[12+r];
          for(let col=0;col<4;col++){
            const j=offset+col*3;
            out[col*4+r]=a*delta[j]+b*delta[j+1]+c*delta[j+2]+(col===3?d:0);
          }
        }
        source=out;
      }
      return source===draw.matrix?draw:{...draw,matrix:source};
    },
    seek(draw,seconds) {
      const model=byDraw.get(draw);
      if (!model?.active || !Number.isFinite(seconds) || seconds<0) return false;
      model.time=seconds;
      model.finished=false;
      return true;
    },
    setRate(draw,rate) {
      const model=byDraw.get(draw);
      if(!model||!Number.isFinite(rate))return false;
      model.rate=rate;
      return true;
    },
    play(draw,name,seconds,loop) {
      const model=byDraw.get(draw),clip=model?.clips.get(name);
      if(!clip||!Number.isFinite(seconds)||seconds<0)return false;
      // Only an interrupted transition needs a frozen copy of the visible pose.
      model.outgoing=model.active&&!model.previous&&seconds>0?
        {clip:model.active,time:model.time,loop:model.loop}:null;
      model.previous=model.active&&seconds>0?model.palette.slice():null;
      model.fade=seconds;model.fadeElapsed=0;model.active=clip;model.time=0;model.loop=loop;model.finished=false;
      return true;
    },
    advance(dt) {
      for(const model of instances) {
        const {active:clip,palette}=model;
        if(!clip||model.finished)continue;
        model.time+=dt*model.rate;
        model.fadeElapsed+=dt;
        sample(clip,model.time,model.loop,palette);
        const blend=model.previous?Math.min(1,model.fadeElapsed/model.fade):1;
        if(blend<1){
          if(model.outgoing){
            model.outgoing.time+=dt*model.rate;
            sample(model.outgoing.clip,model.outgoing.time,model.outgoing.loop,model.previous);
          }
          crossfade(model,blend);
        }else{model.previous=null;model.outgoing=null}
        model.sampled=true;
        model.finished=!model.loop&&blend===1&&(clip.duration<=0||(model.rate>0&&model.time>=clip.duration)||(model.rate<0&&model.time<=0));
        for(const part of model.parts)skin(part,palette);
      }
    },
  };
}
