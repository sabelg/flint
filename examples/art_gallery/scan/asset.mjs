export function encodeGLB(mesh,jpeg){
  const chunks=[],views=[],accessors=[];let size=0;
  function append(bytes,target){
    const view={buffer:0,byteOffset:size,byteLength:bytes.byteLength};if(target)view.target=target;
    views.push(view);chunks.push([size,new Uint8Array(bytes.buffer,bytes.byteOffset,bytes.byteLength)]);size=(size+bytes.byteLength+3)&~3;
    return views.length-1;
  }
  function attr(array,type,arity,componentType,target){
    const a={bufferView:append(array,target),componentType,count:array.length/arity,type};
    accessors.push(a);return accessors.length-1;
  }
  const pos=attr(mesh.position,'VEC3',3,5126,34962);
  const min=[Infinity,Infinity,Infinity],max=[-Infinity,-Infinity,-Infinity];
  mesh.position.forEach((v,i)=>{min[i%3]=Math.min(min[i%3],v);max[i%3]=Math.max(max[i%3],v)});
  Object.assign(accessors[pos],{min,max});
  const norm=attr(mesh.normal,'VEC3',3,5126,34962),uv=attr(mesh.uv,'VEC2',2,5126,34962);
  const index=attr(mesh.indices,'SCALAR',1,5125,34963),photo=append(jpeg);
  const gltf={asset:{version:'2.0',generator:'Flint Studio Scanner'},scene:0,scenes:[{nodes:[0]}],
    nodes:[{name:'Scan',mesh:0,...(mesh.grip?{extras:{flintGrip:mesh.grip}}:{})}],meshes:[{primitives:[{attributes:{POSITION:pos,NORMAL:norm,TEXCOORD_0:uv},indices:index,material:0}]}],
    materials:[{name:'Capture color',pbrMetallicRoughness:{baseColorTexture:{index:0},metallicFactor:0,roughnessFactor:.94}}],
    textures:[{source:0,sampler:0}],samplers:[{wrapS:33071,wrapT:33071,minFilter:9729,magFilter:9729}],
    images:[{bufferView:photo,mimeType:'image/jpeg'}],buffers:[{byteLength:size}],bufferViews:views,accessors};
  return packGLB(gltf,chunks,size);
}

export function packGLB(gltf,chunks,size){
  const json=new TextEncoder().encode(JSON.stringify(gltf)),jsonLen=(json.length+3)&~3;
  const raw=new Uint8Array(28+jsonLen+size),dv=new DataView(raw.buffer);
  function u32(at,v){dv.setUint32(at,v,true)}
  u32(0,0x46546c67);u32(4,2);u32(8,raw.length);u32(12,jsonLen);u32(16,0x4e4f534a);
  raw.fill(32,20,20+jsonLen);raw.set(json,20);u32(20+jsonLen,size);u32(24+jsonLen,0x004e4942);
  for(const [at,bytes] of chunks)raw.set(bytes,28+jsonLen+at);
  return raw;
}

export function canvas(w,h){const c=document.createElement('canvas');c.width=w;c.height=h;return c}
export async function decode(blob){
  const image=await createImageBitmap(blob,{imageOrientation:'from-image'});const s=Math.min(1,640/Math.max(image.width,image.height));
  const c=canvas(Math.max(1,Math.round(image.width*s)),Math.max(1,Math.round(image.height*s)));
  c.getContext('2d').drawImage(image,0,0,c.width,c.height);image.close();
  return c;
}
export function makeAtlas(views){
  const atlas=canvas(2048,512*Math.ceil(views.length/4)),ctx=atlas.getContext('2d');ctx.fillStyle='#777777';ctx.fillRect(0,0,atlas.width,atlas.height);
  views.forEach(({source,mask},i)=>{
    const w=source.width,h=source.height,im=source.getContext('2d').getImageData(0,0,w,h),px=im.data;
    // Extend foreground colors into a small gutter; discard all background pixels.
    const known=mask.slice(),queue=new Int32Array(w*h);let head=0,tail=0;
    for(let j=0;j<w*h;j++)if(known[j])queue[tail++]=j;else px.set([119,119,119,255],4*j);
    const initial=tail;let stop=initial;
    for(let layer=0;layer<7;layer++){
      while(head<stop){
        const j=queue[head++],neighbors=[];
        if(j%w)neighbors.push(j-1);if(j%w<w-1)neighbors.push(j+1);
        if(j>=w)neighbors.push(j-w);if(j<w*(h-1))neighbors.push(j+w);
        for(const k of neighbors)if(!known[k]){
          known[k]=1;queue[tail++]=k;px.set(px.subarray(4*j,4*j+3),4*k);
        }
      }
      stop=tail;
    }
    const cut=canvas(w,h);cut.getContext('2d').putImageData(im,0,0);
    ctx.drawImage(cut,(i%4)*512+2,Math.floor(i/4)*512+2,508,508);
  });
  return atlas;
}

export function renderModel(c,mesh,atlas,animation=null,tools=null){
  const gl=c.getContext('webgl2',{alpha:true,antialias:true});
  if(!gl)throw Error('3D preview is unavailable in this browser. Your GLB is ready to download.');
  const shaders=[],buffers=[];
  function shader(type,source){
    const s=gl.createShader(type);shaders.push(s);gl.shaderSource(s,source);gl.compileShader(s);
    if(!gl.getShaderParameter(s,gl.COMPILE_STATUS))throw Error(gl.getShaderInfoLog(s));return s;
  }
  const prog=gl.createProgram();
  gl.attachShader(prog,shader(gl.VERTEX_SHADER,`#version 300 es
  layout(location=0)in vec3 p;layout(location=1)in vec3 n;layout(location=2)in vec2 uv;
  ${animation?'layout(location=3)in vec4 ids;layout(location=4)in vec4 weights;uniform mat4 bones[20];':''}
  layout(location=5)in float confidence;uniform vec3 center,view;uniform float aspect,scale;out vec2 tex;out float light;out float coverage;
  void main(){vec3 point=p,normal=n;
  ${animation?'ivec4 j=ivec4(ids);mat4 m=bones[j.x]*weights.x+bones[j.y]*weights.y+bones[j.z]*weights.z+bones[j.w]*weights.w;point=(m*vec4(p,1.)).xyz;normal=mat3(m)*n;':''}
  vec3 dir=vec3(sin(view.x)*cos(view.y),sin(view.y),cos(view.x)*cos(view.y));
  vec3 right=vec3(cos(view.x),0.,-sin(view.x)),up=cross(dir,right),q=(point-center)*scale;
  float dz=dot(q,dir);gl_Position=vec4(dot(q,right)/aspect,dot(q,up),-dz*.2,view.z);
  tex=uv;coverage=confidence;light=.85+.15*max(0.,dot(normalize(normal),normalize(vec3(-.5,1.,.7))));}`));
  gl.attachShader(prog,shader(gl.FRAGMENT_SHADER,`#version 300 es
  precision mediump float;in vec2 tex;in float light;uniform sampler2D picture;uniform bool showCoverage;in float coverage;out vec4 color;
  void main(){color=vec4(mix(texture(picture,tex).rgb*light, vec3(1.,.27,.09),showCoverage?1.-smoothstep(.18,.65,coverage):0.),1.);}`));
  gl.linkProgram(prog);if(!gl.getProgramParameter(prog,gl.LINK_STATUS))throw Error('3D preview initialization failed.');
  gl.useProgram(prog);
  [mesh.position,mesh.normal,mesh.uv,mesh.indices].forEach((v,i)=>{
    const target=i===3?gl.ELEMENT_ARRAY_BUFFER:gl.ARRAY_BUFFER,b=gl.createBuffer();buffers.push(b);
    gl.bindBuffer(target,b);gl.bufferData(target,v,gl.STATIC_DRAW);
    if(i<3){gl.enableVertexAttribArray(i);gl.vertexAttribPointer(i,i===2?2:3,gl.FLOAT,false,0,0)}
  });
  if(mesh.coverage){
    const b=gl.createBuffer();buffers.push(b);gl.bindBuffer(gl.ARRAY_BUFFER,b);gl.bufferData(gl.ARRAY_BUFFER,mesh.coverage,gl.STATIC_DRAW);
    gl.enableVertexAttribArray(5);gl.vertexAttribPointer(5,1,gl.FLOAT,false,0,0);
  }
  if(animation)animation.binding.forEach((array,i)=>{
    const b=gl.createBuffer();buffers.push(b);gl.bindBuffer(gl.ARRAY_BUFFER,b);
    gl.bufferData(gl.ARRAY_BUFFER,array,gl.STATIC_DRAW);gl.enableVertexAttribArray(3+i);
    gl.vertexAttribPointer(3+i,4,i===0?gl.UNSIGNED_SHORT:gl.FLOAT,false,0,0);
  });
  const bones=animation&&gl.getUniformLocation(prog,'bones[0]');
  const texture=gl.createTexture();gl.bindTexture(gl.TEXTURE_2D,texture);gl.texImage2D(gl.TEXTURE_2D,0,gl.RGBA,gl.RGBA,gl.UNSIGNED_BYTE,atlas);
  gl.texParameteri(gl.TEXTURE_2D,gl.TEXTURE_MIN_FILTER,gl.LINEAR);gl.texParameteri(gl.TEXTURE_2D,gl.TEXTURE_MAG_FILTER,gl.LINEAR);
  const lo=[Infinity,Infinity,Infinity],hi=[-Infinity,-Infinity,-Infinity];
  mesh.position.forEach((v,i)=>{lo[i%3]=Math.min(lo[i%3],v);hi[i%3]=Math.max(hi[i%3],v)});
  const extent=Math.max(...hi.map((v,i)=>v-lo[i]));
  gl.uniform3fv(gl.getUniformLocation(prog,'center'),lo.map((v,i)=>(hi[i]+v)/2));
  const center=lo.map((v,i)=>(hi[i]+v)/2);
  let yaw=.22,pitch=.10,zoom=1,previous=null,down=null;
  // Use the same orthographic transform as the preview. Screen-space barycentric
  // picking resolves the foremost visible triangle, including points near an edge.
  function pick(event){
    const r=c.getBoundingClientRect(),px=2*(event.clientX-r.left)/r.width-1,py=1-2*(event.clientY-r.top)/r.height;
    const factor=1.62*Math.min(1,r.width/r.height)/(extent*zoom);
    const sy=Math.sin(yaw),cy=Math.cos(yaw),sp=Math.sin(pitch),cp=Math.cos(pitch);
    const coords=new Float32Array(mesh.position.length);
    for(let j=0;j<coords.length;j+=3){
      const x=mesh.position[j]-center[0],y=mesh.position[j+1]-center[1],z=mesh.position[j+2]-center[2],h=x*sy+z*cy;
      coords[j]=(x*cy-z*sy)*factor*r.height/r.width;coords[j+1]=(y*cp-h*sp)*factor;coords[j+2]=h*cp+y*sp;
    }
    let best=-Infinity,hit=null,normal=null;
    for(let j=0;j<mesh.indices.length;j+=3){
      const a=3*mesh.indices[j],b=3*mesh.indices[j+1],d=3*mesh.indices[j+2];
      const ux=coords[b]-coords[a],uy=coords[b+1]-coords[a+1],vx=coords[d]-coords[a],vy=coords[d+1]-coords[a+1],den=ux*vy-uy*vx;
      if(Math.abs(den)<1e-10)continue;
      const bx=px-coords[a],by=py-coords[a+1],u=(bx*vy-by*vx)/den,v=(ux*by-uy*bx)/den,w=1-u-v;
      if(Math.min(u,v,w)<0)continue;
      const depth=w*coords[a+2]+u*coords[b+2]+v*coords[d+2];
      if(depth>best){best=depth;hit=[0,1,2].map(k=>w*mesh.position[a+k]+u*mesh.position[b+k]+v*mesh.position[d+k]);normal=[0,1,2].map(k=>w*mesh.normal[a+k]+u*mesh.normal[b+k]+v*mesh.normal[d+k])}
    }
    return [hit,normal];
  }
  let seconds=0,last=0,raf=0;
  function tick(now){
    seconds+=last?Math.min(.2,(now-last)/1000):0;last=now;
    draw();raf=requestAnimationFrame(tick);
  }
  function schedule(){
    cancelAnimationFrame(raf);last=0;
    if(animation?.playing&&!document.hidden)raf=requestAnimationFrame(tick);
  }
  if(animation){
    animation.update=schedule;document.addEventListener('visibilitychange',schedule);schedule();
  }
  function draw(){
    gl.uniform1i(gl.getUniformLocation(prog,'showCoverage'),Number(Boolean(tools?.coverage)));
    if(animation)gl.uniformMatrix4fv(bones,false,animation.sample(seconds));
    const ratio=Math.min(2,devicePixelRatio||1),w=Math.max(1,Math.round(c.clientWidth*ratio)),h=Math.max(1,Math.round(c.clientHeight*ratio));
    if(c.width!==w||c.height!==h){c.width=w;c.height=h}
    gl.viewport(0,0,w,h);gl.enable(gl.DEPTH_TEST);gl.clearColor(0,0,0,0);gl.clear(gl.COLOR_BUFFER_BIT|gl.DEPTH_BUFFER_BIT);
    gl.uniform1f(gl.getUniformLocation(prog,'aspect'),w/h);gl.uniform1f(gl.getUniformLocation(prog,'scale'),1.62*Math.min(1,w/h)/extent);
    gl.uniform3f(gl.getUniformLocation(prog,'view'),yaw,pitch,zoom);gl.drawElements(gl.TRIANGLES,mesh.indices.length,gl.UNSIGNED_INT,0);
  }
  c.onpointerdown=e=>{c.setPointerCapture(e.pointerId);down=previous=[e.clientX,e.clientY]};
  c.onpointermove=e=>{if(previous){yaw-=(e.clientX-previous[0])*.012;pitch=Math.max(-1.5,Math.min(1.5,pitch+(e.clientY-previous[1])*.009));previous=[e.clientX,e.clientY];draw()}};
  c.onpointerup=e=>{if(tools?.picking&&down&&Math.hypot(e.clientX-down[0],e.clientY-down[1])<5)tools.onPick(...pick(e));previous=down=null};
  c.onpointercancel=()=>{previous=down=null};
  if(tools)tools.redraw=draw;
  c.onwheel=e=>{e.preventDefault();zoom=Math.max(.55,Math.min(2,zoom*Math.exp(e.deltaY*.001)));draw()};
  c.onkeydown=e=>{if(!e.key.startsWith('Arrow'))return;e.preventDefault();yaw+=e.key==='ArrowRight'?.15:e.key==='ArrowLeft'?-.15:0;pitch=Math.max(-1.5,Math.min(1.5,pitch+(e.key==='ArrowUp'?.12:e.key==='ArrowDown'?-.12:0)));draw()};
  const observer=new ResizeObserver(draw);observer.observe(c);draw();
  return ()=>{cancelAnimationFrame(raf);document.removeEventListener('visibilitychange',schedule);
    if(animation){gl.disableVertexAttribArray(3);gl.disableVertexAttribArray(4);animation.update=null}
    if(tools)tools.redraw=null;if(mesh.coverage)gl.disableVertexAttribArray(5);observer.disconnect();c.onpointerdown=c.onpointermove=c.onpointerup=c.onpointercancel=c.onwheel=c.onkeydown=null;
    buffers.forEach(b=>gl.deleteBuffer(b));gl.deleteTexture(texture);gl.deleteProgram(prog);shaders.forEach(s=>gl.deleteShader(s));};
}
