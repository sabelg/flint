'use strict';
const $=id=>document.getElementById(id);
const canvas=$('view'), gl=canvas.getContext('webgl2',{alpha:false,powerPreference:'high-performance',antialias:false});
const opts=new URLSearchParams(location.search);
function fail(e){$('failure').hidden=false;$('failure').textContent=String(e);throw new Error(e)}
if(!gl)fail('Enable WebGL 2 to walk through Rain Room.');
const floats=gl.getExtension('EXT_color_buffer_float')||gl.getExtension('EXT_color_buffer_half_float');
const hdr=floats?gl.RGBA16F:gl.RGBA8;
const bin=Uint8Array.from(atob(document.getElementById('geometry').textContent.trim()),x=>x.charCodeAt(0));
const data=new DataView(bin.buffer);
let cursor=0;
const word=()=>{let v=data.getUint32(cursor,true);cursor+=4;return v};
const vec=(count=3)=>{let a=new Float32Array(bin.buffer,cursor,count);cursor+=4*count;return a};
if(word()!==0x4e494152||word()!==1||word()!==bin.length-12)fail('Scene data incomplete');
const lower=vec(),upper=vec(),tone=vec(2),readPairs=()=>Array.from({length:word()},()=>[vec(),vec()]);
const bounds=readPairs(),lights=readPairs(),shots=readPairs();
const sub=(a,b)=>a.map((x,i)=>x-b[i]), norm=a=>a.map(x=>x/Math.hypot(...a));
function makeProgram(vs,fs){
  const p=gl.createProgram();
  for(const [type,text] of [[gl.VERTEX_SHADER,vs],[gl.FRAGMENT_SHADER,fs]]){
    const s=gl.createShader(type);gl.shaderSource(s,text);gl.compileShader(s);
    if(!gl.getShaderParameter(s,gl.COMPILE_STATUS))fail(gl.getShaderInfoLog(s));
    gl.attachShader(p,s);gl.deleteShader(s);
  }
  gl.linkProgram(p);
  if(!gl.getProgramParameter(p,gl.LINK_STATUS))fail(gl.getProgramInfoLog(p));
  return p;
}
const stage=makeProgram($('vtx').textContent,$('frag').textContent);
const depth=makeProgram($('vtx').textContent,'#version 300 es\nprecision highp float; void main(){}');
const post=makeProgram('#version 300 es\nvoid main(){gl_Position=vec4(float(gl_VertexID==2)*4.-1.,float(gl_VertexID==1)*4.-1.,0.,1.);}', $('post').textContent);
const locations=new Map();
let active;
function use(p){gl.useProgram(active=p);if(!locations.has(p))locations.set(p,new Map())}
function loc(n){const map=locations.get(active);if(!map.has(n))map.set(n,gl.getUniformLocation(active,n));return map.get(n)}
const f=(n,v)=>gl.uniform1f(loc(n),v),i=(n,v)=>gl.uniform1i(loc(n),v),v3=(n,v)=>gl.uniform3fv(loc(n),v),v2=(n,a,b)=>gl.uniform2f(loc(n),a,b);
// Bind audio and hit regions to the same native instances as the renderer.
const devices=[],speakerPositions=[];
let clockPosition;
const windowBay={amount:0,target:0,travel:0,gust:0,cross:0,center:null,half:null,back:0};
function collectDevices(values){
  for(let j=0;j<values.length;j+=15){
    const tag=values[j+12],id=values[j+13];
    if(tag===9)windowBay.back=values[j+2]+values[j+5]*.5;
    if(tag===35){
      const w=values[j+3]*.5;
      windowBay.center=[values[j]-id*w,values[j+1],values[j+2]+values[j+5]*.5];
      windowBay.half=[w*2,values[j+4]*.5,.025];
    }
    if(![29,31,32,33,34].includes(tag))continue;
    const p=Array.from(values.subarray(j,j+3)),half=Array.from(values.subarray(j+3,j+6),v=>v*.5);
    if(tag===31){p[0]-=.095;half[0]+=.095;speakerPositions[id]=[p[0]-half[0],1.24,p[2]]}
    if(tag===32){p[0]-=.024;half[0]+=.024}
    if(tag===33){p[1]+=.05;half[1]+=.05}
    if(tag===34){clockPosition=p;half.splice(0,3,.075,.64,.64)}
    if(tag===29)half[0]+=.024;
    devices.push({tag,id,p,half});
  }
}
const batches=[];
let triangles=0,instances=0;
for(let k=0,n=word();k<n;k++){
  const nv=word(),ni=word(),vao=gl.createVertexArray();gl.bindVertexArray(vao);
  function send(target,values){gl.bindBuffer(target,gl.createBuffer());gl.bufferData(target,values,gl.STATIC_DRAW)}
  function attr(id,stride=0,off=0){gl.enableVertexAttribArray(id);gl.vertexAttribPointer(id,3,gl.FLOAT,false,stride,off);if(stride)gl.vertexAttribDivisor(id,1)}
  send(gl.ARRAY_BUFFER,vec(nv*3));attr(0);
  send(gl.ARRAY_BUFFER,vec(nv*3));attr(1);
  send(gl.ELEMENT_ARRAY_BUFFER,new Uint32Array(bin.buffer,cursor,ni));cursor+=ni*4;
  const count=word(),items=vec(count*15);collectDevices(items);send(gl.ARRAY_BUFFER,items);
  for(let j=0;j<5;j++)attr(j+2,60,12*j);
  if(count)batches.push({vao,ni,count});
  triangles+=ni*count/3;instances+=count;
}
const density=gl.createTexture(), field=new Uint8Array(288*112*240);
for(let at=0;at<field.length;){
  const n=data.getUint16(cursor,true)+1;
  field.fill(bin[cursor+2],at,at+n);at+=n;cursor+=3;
}
gl.bindTexture(gl.TEXTURE_3D,density);
gl.texStorage3D(gl.TEXTURE_3D,6,gl.R8,288,112,240);
gl.texSubImage3D(gl.TEXTURE_3D,0,0,0,0,288,112,240,gl.RED,gl.UNSIGNED_BYTE,field);
for(const mode of [gl.TEXTURE_WRAP_S,gl.TEXTURE_WRAP_T,gl.TEXTURE_WRAP_R])
  gl.texParameteri(gl.TEXTURE_3D,mode,gl.CLAMP_TO_EDGE);
gl.texParameteri(gl.TEXTURE_3D,gl.TEXTURE_MIN_FILTER,gl.LINEAR_MIPMAP_LINEAR);
gl.generateMipmap(gl.TEXTURE_3D);
if(cursor!==bin.length)fail('Mesh stream mismatch');
gl.bindVertexArray(null);
function draw(){
  for(const b of batches){gl.bindVertexArray(b.vao);gl.drawElementsInstanced(gl.TRIANGLES,b.ni,gl.UNSIGNED_INT,0,b.count)}
  gl.bindVertexArray(null);
}
const tex2=gl.TEXTURE_2D,cube=gl.TEXTURE_CUBE_MAP,fb=gl.FRAMEBUFFER;
const bind=(n,t,obj,k=tex2)=>{gl.activeTexture(gl.TEXTURE0+t);gl.bindTexture(k,obj);i(n,t)};
function texture(w,h,fmt,levels=1,type=tex2){
  const t=gl.createTexture();gl.bindTexture(type,t);
  gl.texStorage2D(type,levels,fmt,w,h);
  const filter=fmt===gl.DEPTH_COMPONENT24&&type===tex2?gl.NEAREST:gl.LINEAR;
  gl.texParameteri(type,gl.TEXTURE_MAG_FILTER,filter);
  gl.texParameteri(type,gl.TEXTURE_MIN_FILTER,levels>1?gl.LINEAR_MIPMAP_LINEAR:filter);
  for(const param of [gl.TEXTURE_WRAP_S,gl.TEXTURE_WRAP_T])gl.texParameteri(type,param,gl.CLAMP_TO_EDGE);
  return t;
}
function checkFB(){if(gl.checkFramebufferStatus(fb)!==gl.FRAMEBUFFER_COMPLETE)fail('Unsupported framebuffer')}
// Only the desktop edition has a graphics panel. Keep automatic sizing for touch.
const desktop=$('pcOptions')!==null;
const graphics=[
  {name:'Performance',pixels:1440000,ratio:1,shadow:256,reflection:.375},
  {name:'Balanced',pixels:3690000,ratio:1.3,shadow:512,reflection:.5},
  {name:'Ultra',pixels:8294400,ratio:1.5,shadow:1024,reflection:.75}
];
let quality=1;
if(desktop){
  try{const saved=localStorage.getItem('rain-room.pc.quality');if(['0','1','2'].includes(saved))quality=Number(saved)}catch{}
  if(opts.has('low'))quality=0;
}
const shadows=[];
const faces=[[[0,0,-1],[0,-1,0],[1,0,0]],[[0,0,1],[0,-1,0],[-1,0,0]],[[1,0,0],[0,0,1],[0,1,0]],[[1,0,0],[0,0,-1],[0,-1,0]],[[1,0,0],[0,-1,0],[0,0,1]],[[-1,0,0],[0,-1,0],[0,0,-1]]];
function camera(eye,r,u,d,hw,hh){v3('eye',eye);v3('rightV',r);v3('upV',u);v3('forwardV',d);v2('lens',hw,hh)}
function bake(){
  const size=desktop?graphics[quality].shadow:opts.has('low')?256:512;
  for(const t of shadows)gl.deleteTexture(t);
  shadows.length=0;
  const F=gl.createFramebuffer();gl.bindFramebuffer(fb,F);gl.drawBuffers([gl.NONE]);gl.readBuffer(gl.NONE);
  gl.viewport(0,0,size,size);gl.enable(gl.DEPTH_TEST);use(depth);i('shadowPass',1);
  for(let k=0;k<4;k++){
    const t=texture(size,size,gl.DEPTH_COMPONENT24,1,cube);shadows.push(t);
    gl.texParameteri(cube,gl.TEXTURE_COMPARE_MODE,gl.COMPARE_REF_TO_TEXTURE);
    gl.texParameteri(cube,gl.TEXTURE_COMPARE_FUNC,gl.LEQUAL);
    for(let j=0;j<6;j++){
      gl.framebufferTexture2D(fb,gl.DEPTH_ATTACHMENT,gl.TEXTURE_CUBE_MAP_POSITIVE_X+j,t,0);checkFB();
      camera(lights[k][0],...faces[j],1,1);gl.clear(gl.DEPTH_BUFFER_BIT);draw();
    }
  }
  gl.bindFramebuffer(fb,null);gl.deleteFramebuffer(F);
}
const grain=texture(512,512,gl.R8,10);let seed=53523;
const pixels=Uint8Array.from({length:512*512},()=>{seed=(Math.imul(seed,1664525)+1013904223)>>>0;return seed>>>24});
gl.texSubImage2D(tex2,0,0,0,512,512,gl.RED,gl.UNSIGNED_BYTE,pixels);gl.generateMipmap(tex2);
for(const param of [gl.TEXTURE_WRAP_S,gl.TEXTURE_WRAP_T])gl.texParameteri(tex2,param,gl.REPEAT);
bake();
function target(w,h){
  const F=gl.createFramebuffer();gl.bindFramebuffer(fb,F);
  const color=texture(w,h,hdr,Math.min(7,1+Math.floor(Math.log2(Math.max(w,h))))),z=texture(w,h,gl.DEPTH_COMPONENT24);
  gl.framebufferTexture2D(fb,gl.COLOR_ATTACHMENT0,tex2,color,0);gl.framebufferTexture2D(fb,gl.DEPTH_ATTACHMENT,tex2,z,0);checkFB();
  return {F,color,z,w,h};
}
let main,ref,W,H;
function resize(){
  const profile=desktop?graphics[quality]:null;
  const limit=profile?.pixels??(opts.has('low')?660000:innerWidth<700?1050000:3340000);
  const ratio=profile?.ratio??(opts.has('capture')||matchMedia('(pointer:coarse)').matches?1:1.45);
  const scale=Math.min(2,Math.max(ratio,devicePixelRatio||1),Math.sqrt(limit/Math.max(1,innerWidth*innerHeight)));
  W=canvas.width=Math.max(2,Math.round(innerWidth*scale));
  H=canvas.height=Math.max(2,Math.round(innerHeight*scale));
  for(const t of [main,ref])if(t){gl.deleteFramebuffer(t.F);gl.deleteTexture(t.color);gl.deleteTexture(t.z)}
  const reflection=profile?.reflection??.5;
  main=target(W,H);ref=target(Math.ceil(W*reflection),Math.ceil(H*reflection));
  if(desktop)$('pixels').textContent=W+' × '+H;
}
resize();window.addEventListener('resize',resize);
let pos,yaw,pitch,zoom=1,room=0,lit=true,storm=true,exposure=.966;
const names=['Listening room','Record wall','Lounge','Kitchen','Sleeping alcove','Library','Rain window','Turntable','Wall clock'];
function go(k){
  if(!Number.isInteger(k)||k<0||k>=shots.length)k=0;
  room=k;pos=Array.from(shots[k][0]);const d=norm(sub(shots[k][1],pos));
  yaw=Math.atan2(d[0],-d[2]);pitch=Math.asin(d[1]);zoom=1;
  // Keep the sill fern and the free edge of the drape in the portrait shot.
  if(k===6){
    const portrait=Math.max(0,Math.min(1,(1.35-W/H)/.86));
    yaw+=.075+.246*portrait;pitch-=.09+.022*portrait;zoom=1.04+.10*portrait;
  }
  if($('room'))$('room').textContent=names[k];
}
go(Number(opts.get('view')));
const lightPos=lights.flatMap(v=>Array.from(v[0])),lightCol=lights.flatMap(v=>Array.from(v[1]));
function fieldOfView(){
  const hh=Math.tan(.474)*zoom*Math.max(1,Math.pow(1.35*H/W,.52));
  return [hh*W/H,hh];
}
function render(t){
  const [hw,hh]=fieldOfView();
  const s=Math.sin(yaw),c=Math.cos(yaw),sp=Math.sin(pitch),cp=Math.cos(pitch);
  const dir=[s*cp,sp,-c*cp],up=[-s*sp,cp,c*sp],right=[c,0,s];
  gl.enable(gl.DEPTH_TEST);use(stage);
  shadows.forEach((tex,j)=>bind('sh'+j,j,tex,cube));bind('grainMap',5,grain);bind('density',6,density,gl.TEXTURE_3D);
  windowFrame(t);updateInstruments();weatherFrame();
  v3('lights[0]',lightPos);v3('watts[0]',lightCol);
  f('glow',lit?tone[0]:.04);f('sky',tone[1]);f('haze',upper[2]);f('rain',storm?1:0);f('time',t);
  i('clay',opts.has('clay'));v2('screen',W,H);
  for(const target of [ref,main]){
    const mirror=target===ref;
    gl.bindFramebuffer(fb,target.F);gl.viewport(0,0,target.w,target.h);gl.clear(gl.COLOR_BUFFER_BIT|gl.DEPTH_BUFFER_BIT);
    i('mirrorPass',mirror);bind('mirrored',4,mirror?grain:ref.color);
    const flip=a=>[a[0],-a[1],a[2]];
    camera(mirror?flip(pos):pos,right,mirror?flip(up):up,mirror?flip(dir):dir,hw,hh);
    draw();
    gl.bindFramebuffer(fb,null);gl.bindTexture(tex2,target.color);gl.generateMipmap(tex2);
  }
  gl.disable(gl.DEPTH_TEST);gl.viewport(0,0,W,H);use(post);
  bind('image',0,main.color);bind('depthMap',1,main.z);
  v2('lens',hw,hh);v2('screen',W,H);f('exposure',exposure);i('bloom',!opts.has('nobloom'));
  gl.drawArrays(gl.TRIANGLES,0,3);
}
