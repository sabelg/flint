'use strict';
const by=id=>document.getElementById(id), canvas=by('stage'), pad=by('pad'), menu=by('guide'), statusText=by('status');
const params=new URLSearchParams(location.search), coarse=matchMedia('(pointer:coarse)').matches;
const benchmarking=params.has('benchmark');
if(benchmarking)for(const key of ['manual','profile','clean'])params.set(key,'1');
let runtime=null,compiled=null,delivery=null,lookInput=null;
const diagnostic=params.has('diagnostics'),manual=params.has('manual');
let optimized=true;
let sunset=params.get('light')==='sunset';
const lightButton=by('light');
function updateLight(){
 lightButton.setAttribute('aria-pressed',String(sunset));
 lightButton.title=(sunset?'Switch to daylight':'Switch to sunset')+' (L)';
}
updateLight();
lightButton.onclick=()=>{
 sunset=!sunset;updateLight();
 if(location.protocol!=='file:'){
   const here=new URL(location.href);
   if(sunset)here.searchParams.set('light','sunset');else here.searchParams.delete('light');
   history.replaceState(null,'',here);
 }
};
const {sin,cos,abs,max,min,hypot,PI,floor}=Math, TAU=2*PI, clamp=(x,a,b)=>min(max(x,a),b);
const mainNames=['The 18th pond','Clock court','South entrance','Clubhouse hall','Pro shop','Red Mountain Grill','Dining terrace','Timber veranda','Practice range','Truscott Place','Aspen courtyard','Valley overlook','The 18th approach','Creek bank','East terrace','At the bar','Truscott play garden','Shop counter','Jersey wall','Pondside tables','Tennis terrace','Putting green','Chipping green','West galleries','East parking walk','Truscott from above','Range tee line','East courtyard','Garden walk','Inside the cart barn','Club repair workshop','Shop fitting rooms','Grill kitchen','Prep and cold storage','Winter garden laundry','Laundry · 40','Laundry · 50','Laundry · 600','Laundry · 900','EV charging court','Grill banquette'];
const pavilions=['Tennis lodge','Cart barn','Truscott common room','Lakeside hut','East shelter','North shelter','Caddie house','Creek pavilion'];
const nameOf=([g,n])=>[mainNames[n],'Hole '+n+' · Tee','Hole '+n+' · Green','Building '+Math.floor(n)+(n%1?' · B':(n>=5&&n<=8?' · A':'')),'Home '+String(n).padStart(3,'0'),'Door '+String(n).padStart(3,'0'),pavilions[n-1],'Tennis court '+n,'Winter garden '+n,'Hole '+n+' · Flyover','Hole '+n+' · Approach'][g];
const loc=[0,0,0],keys=new Set(),stick=[0,0],views=[],grid=new Map(),stride=8,cell=12;
let surfaceIndex,pondMap;
const aspenTime=new Intl.DateTimeFormat('en-US',{timeZone:'America/Denver',hourCycle:'h23',hour:'2-digit',minute:'2-digit',second:'2-digit'});
const [hours,minutes,seconds]=aspenTime.format(new Date()).split(':').map(Number);
const startHour=params.has('manual')?10.165:hours%12+minutes/60+seconds/3600,started=performance.now();
let yaw=0,pitch=0,fly=false,fast=false,feet=0,chosen,lastT=0,frames=0,renderer,scene,ready=false,walkTime=0,clock=0;
const areas=new Map(),cellID=(x,z)=>floor(x/cell)+floor(z/cell)*10000;
function parse(buffer){
 const a=new DataView(buffer);let ptr=0;
 const u=()=>{const n=a.getUint32(ptr,true);ptr+=4;return n}, floats=n=>{const t=new Float32Array(buffer,ptr,n);ptr+=4*n;return t};
 if(u()!==0x37464741||u()!==3||u()!==buffer.byteLength-12)throw Error('Invalid Flint scene');
 const fit=floats(3),N=869,h=new Uint16Array(buffer,ptr,N*N);ptr+=2*N*N;
 // A row of 869 unsigned samples makes subsequent float records unaligned.
 const block=n=>{const r=new Float32Array(buffer.slice(ptr,ptr+4*n));ptr+=4*n;return r};
 const boxes=block(u()),places=block(u()),water=block(u());
 for(let k=0;k<boxes.length;k+=8){
   const [x,y,z,w,height,d,angle,type]=boxes.subarray(k,k+8);
   const r=hypot(w,d)*.5+.5,b={x,y,z,w:w/2,h:height,d:d/2,c:cos(angle),s:sin(angle),type};
   for(let i=floor((x-r)/cell);i<=floor((x+r)/cell);i++)for(let j=floor((z-r)/cell);j<=floor((z+r)/cell);j++){
     const id=i+j*10000;if(!grid.has(id))grid.set(id,[]);grid.get(id).push(b);
   }
 }
 for(let i=0;i<places.length;i+=stride){
   const p=Array.from(places.slice(i,i+8));if(p[0]===3&&areas.has('3-'+p[1]))p[1]+=0.5;views.push(p);const key=p[0]+'-'+p[1];areas.set(key,p);
 }
 const meshes=[];
 for(let j=0,count=u();j<count;j++){
   const nv=u(),ni=u(),v=block(nv*6),ind=new Uint32Array(block(ni).buffer),data=block(u()*12);
   meshes.push({v,ind,data});
 }
 const dim=u();
 if(dim!==1536)throw Error('Invalid canopy field');
 const shade=new Uint8Array(buffer,ptr,dim*dim);ptr+=shade.byteLength;
 if(ptr!==buffer.byteLength)throw Error('Truncated geometry');
 return {fit,h,water,meshes,N,boxes,dim,shade};
}
function height(x,z){
 const a=clamp(250+x*.5,100,767.999),b=clamp(378+z*.5,100,767.999),i=floor(a),j=floor(b),u=a-i,v=b-j;
 const {N,h}=scene,k=i+j*N;
 return (u+v<=1?h[k]*(1-u-v)+h[k+1]*u+h[k+N]*v:h[k+N+1]*(u+v-1)+h[k+N]*(1-u)+h[k+1]*(1-v))/24-450;
}
function support(x,z,y,check=true){
 if(runtime)return runtime.support(x,z,y,check);
 if(check && surfaceIndex && surfaceIndex[floor((z+556)*3072/1336)*3072+floor((x+300)*3072/1336)]===180)return NaN;
 const coll=grid.get(cellID(x,z));let top=height(x,z);
 if(!coll)return top;
 for(const b of coll){
   if(!b.type)continue;
   const dx=x-b.x,dz=z-b.z,lx=b.c*dx+b.s*dz,lz=b.c*dz-b.s*dx;
   if(abs(lx)>b.w+.02||abs(lz)>b.d+.02)continue;
   const f=b.y+(b.type===2?b.h*clamp(.5+.5*lx/b.w,0,1):0);
   if(f<=y+.42)top=max(top,f);
 }
 if(!check)return top;
 for(const b of coll){
   if(b.type||b.y+b.h/2<top+.19||b.y-b.h/2>top+1.82)continue;
   const dx=x-b.x,dz=z-b.z;
   if(abs(b.c*dx+b.s*dz)<b.w+.204&&abs(b.c*dz-b.s*dx)<b.d+.204)return NaN;
 }
 return top;
}
function step(dx,dz){
 const x=clamp(loc[0]+dx,-293,1029),z=clamp(loc[2]+dz,-548,772);
 const t=support(x,z,feet);if(!Number.isFinite(t)||t-feet>.45)return false;
 loc[0]=x;loc[2]=z;feet=t;return true;
}
function jump(p){
 if(!p)return;
 delivery?.reset();lookInput=null;
 chosen=p;[loc[0],loc[1],loc[2],yaw,pitch]=p.slice(2,7);
 fly=p[0]===9||p[0]===10||p[0]===0&&[11,12,25].includes(p[1]);feet=loc[1]-1.6;
 if(!fly){feet=support(loc[0],loc[2],feet,false);loc[1]=feet+1.6}
 by('title').textContent=nameOf(p);
 by('subtitle').textContent=[1,2,9,10].includes(p[0])?'Par '+floor(p[7]/1000)+'   /   '+(p[7]%1000)+' yd · Black':p[0]===4||p[0]===5?'Truscott Place   /   Building '+p[7]:p[0]===3?'Residential galleries':'Aspen   /   Colorado';
 closeMap();labels();keys.clear();padReset();drawMap();
}
function labels(){
 by('mode').textContent=fly?'Walk':'Fly';by('mode').setAttribute('aria-pressed',String(fly));
 by('run').setAttribute('aria-pressed',String(fast));document.body.classList.toggle('flying',fly);
}
function setFly(){
 fly=!fly;
 if(!fly){
   let y=support(loc[0],loc[2],loc[1]-1.6);
   if(!Number.isFinite(y)){jump(areas.get("0-1"));return}
   feet=y;loc[1]=feet+1.6;
 }
 labels();
}
function move(dt){
 const held=(a,b)=>Number(keys.has(a))-Number(keys.has(b));
 const turn=held('ArrowRight','ArrowLeft'),tilt=held('ArrowUp','ArrowDown');
 const f=held('KeyW','KeyS')+stick[1],r=held('KeyD','KeyA')+stick[0],v=held('KeyE','KeyQ');
 const speed=(fast||keys.has('ShiftLeft')||keys.has('ShiftRight')?3.1:1)*(fly?12:3.4);
 if(runtime){
   const p=runtime.move(loc,yaw,pitch,feet,walkTime,dt,f,r,v,turn,tilt,speed,fly);
   loc[0]=p[0];loc[1]=p[1];loc[2]=p[2];yaw=p[3];pitch=p[4];feet=p[5];walkTime=p[6];return;
 }
 yaw+=turn*dt*1.69;pitch=clamp(pitch+tilt*dt*1.35,-1.52,1.52);
 const t=dt*speed/max(1,hypot(f,r));const dx=(sin(yaw)*f+cos(yaw)*r)*t,dz=(sin(yaw)*r-cos(yaw)*f)*t;
 if(fly){
   loc[0]=clamp(loc[0]+dx,-296,1031);loc[2]=clamp(loc[2]+dz,-551,774);
   loc[1]=clamp(loc[1]+t*(v+sin(pitch)*f),height(loc[0],loc[2])+.72,620);
 }else if(f||r){
   const n=max(1,Math.ceil(hypot(dx,dz)/.095));
   for(let i=0;i<n;i++)if(!step(dx/n,dz/n)){step(dx/n,0);step(0,dz/n)}
   walkTime+=dt*min(10,speed*2.8);
 }
 if(!fly)loc[1]+=(feet+1.6+((f||r)?.017*sin(walkTime):0)-loc[1])*(1-Math.exp(-dt*24));
}
function signs(){
 const c=document.createElement('canvas');c.width=2048;c.height=3072;
 const g=c.getContext('2d',{willReadFrequently:true});g.fillStyle='#17382d';g.fillRect(0,0,c.width,c.height);g.textAlign='center';g.textBaseline='middle';
 for(let i=0;i<256;i++){
   let title=i>40?String(i-40).padStart(3,'0'):i>=20?'HOLE  '+(i-19):i>10?(pavilions[i-11]||'').toUpperCase():['','ASPEN GOLF CLUB','GOLF SHOP','RED MOUNTAIN GRILL','ASPEN','GOLF','NORDIC','','19','82'][i]||'';
   const x=i%8*256,y=floor(i/8)*96;
   if([0,7,10,19,39,40].includes(i)){
     title=({0:'LAUNDRY',7:'WASHROOM',10:'COOLER',19:'FITTING ROOM',39:'OFFICE',40:'STOCK'})[i];
   }
   if(i===38){
     g.fillStyle='#f8eecb';g.font='bold 42px Georgia';g.fillText('TARGETS',x+128,y+50,224);continue
   }
   if(i>=20&&i<38){
     const hole=i-19,value=areas.get('1-'+hole)[7];
     g.fillStyle='#eddfb7';g.strokeStyle='#bba874';g.lineWidth=2;g.strokeRect(x+5,y+5,246,86);
     g.font='bold 55px Georgia';g.fillText(hole,x+51,y+51,74);
     g.fillRect(x+96,y+19,1,58);
     g.font='bold 19px sans-serif';g.fillText('PAR  '+floor(value/1000),x+169,y+32);
     g.font='20px Georgia';g.fillText((value%1000)+' YD',x+169,y+63);
     continue
   }
   if(i>=252){
     g.fillStyle=['#24352e','#782e2b','#203753','#203753'][i-252];g.fillRect(x,y,256,96);
     g.strokeStyle='#deb670';g.lineWidth=2;g.strokeRect(x+5,y+5,246,86);
     g.fillStyle='#fff0c8';g.font=i===252?'bold 20px Georgia':'bold 37px Georgia';
     g.fillText(['RED MOUNTAIN GRILL','ASPEN','COLORADO','GOLF'][i-252],x+128,y+27,226);
     g.font='bold 16px sans-serif';g.fillText(i===252?'JUMBO WINGS    •    FRIES':i===253?'GOLF CLUB':'ROCKIES',x+128,y+64,222);
     continue
   }
   if(i>=237){
     const sign=['19','18','12','4','15','GRIPS','GOLF BALLS','RENTALS','CHECK IN','CLUB REPAIR','RED MOUNTAIN','GRILL','WELCOME','EV CHARGING','ASPEN'][i-237];
     g.fillStyle=i<242?'#63263b':i===249?'#202021':'#1e3a34';g.fillRect(x,y,256,96);
     g.fillStyle='#f8eee0';g.font=i<242?'900 102px sans-serif':'bold 31px Georgia';g.fillText(sign,x+128,y+51,227);
     continue
   }
  g.fillStyle='#ffe8ad';g.strokeStyle='#beaa75';g.lineWidth=2;g.strokeRect(x+6,y+6,244,84);g.font=(i>40?'52':'bold 29')+'px Georgia';g.fillText(title,x+128,y+50,224);
 }return c;
}
function terrainGeometry(){
 const {N,h}=scene,v=new Float32Array(N*N*6),ids=new Uint32Array((N-1)**2*6);
 // Same expanding square rings as survey.py. Tangents must follow both axes.
 const rings=[];
 for(let r=0;r<=434;r++){
   const f=max(0,r-334)*.01,size=668+860*f+11440*f**2.08,den=max(334,r);
   rings.push([size/den,(size+6600*f*f)/den,(size+7450*f*f)/den]);
 }
 for(let j=0;j<N;j++)for(let i=0;i<N;i++){
   const k=i+j*N,u=i-434,w=j-434,s=rings[max(abs(u),abs(w))];
   v[6*k]=368+u*s[u>0?1:0];v[6*k+1]=h[k]/24-450;v[6*k+2]=112+w*s[2];
 }
 for(let j=0;j<N;j++)for(let i=0;i<N;i++){
   const k=(i+j*N)*6,l=i?k-6:k,r=i<N-1?k+6:k,a=j?k-N*6:k,b=j<N-1?k+N*6:k;
   const ux=v[r]-v[l],uy=v[r+1]-v[l+1],uz=v[r+2]-v[l+2];
   const wx=v[b]-v[a],wy=v[b+1]-v[a+1],wz=v[b+2]-v[a+2];
   const x=wy*uz-wz*uy,y=wz*ux-wx*uz,z=wx*uy-wy*ux,q=1/Math.sqrt(x*x+y*y+z*z);
   v[k+3]=x*q;v[k+4]=y*q;v[k+5]=z*q;
 }
 let ptr=0;const tiles=[];
 for(let j=0;j<N-1;j+=31)for(let i=0;i<N-1;i+=31){
   const start=ptr,u=min(i+31,N-1),t=min(j+31,N-1);
   let x0=Infinity,z0=Infinity,x1=-Infinity,z1=-Infinity;
   for(let b=j;b<=t;b++)for(let a=i;a<=u;a++){
     const k=b*N+a,x=v[6*k],z=v[6*k+2];
     x0=min(x0,x);z0=min(z0,z);x1=max(x1,x);z1=max(z1,z);
     if(a===u||b===t)continue;
     ids[ptr++]=k;ids[ptr++]=k+N;ids[ptr++]=k+1;ids[ptr++]=k+1;ids[ptr++]=k+N;ids[ptr++]=k+N+1;
   }
   tiles.push([start,ptr-start,(x0+x1)*.5,(z0+z1)*.5,hypot(x1-x0,z1-z0)*.501]);
 }
 return {v,ids,tiles};
}
async function request(path){const r=await fetch(path);if(!r.ok)throw Error('Missing '+path);return r}
async function init(){
 if(!navigator.gpu)throw Error('Open this tour with WebGPU in a secure browser. Use HTTPS or localhost.');
 const adapter=await navigator.gpu.requestAdapter({powerPreference:'high-performance'});
 if(!adapter)throw Error('This device did not provide a WebGPU adapter. Check browser hardware acceleration.');
 const timer=params.has('profile')&&adapter.features.has('timestamp-query');
 const dev=await adapter.requestDevice({requiredFeatures:timer?['timestamp-query']:[]}),queue=dev.queue,format=navigator.gpu.getPreferredCanvasFormat(),ctx=canvas.getContext('webgpu');
 ctx.configure({device:dev,format,alphaMode:'opaque'});
 dev.addEventListener('uncapturederror',e=>fail(e.error));dev.lost.then(e=>{if(e.reason!=='destroyed')fail(Error(e.message||'Graphics device lost. Reload to continue.'))});
 const unpack=async file=>new Response((await request(file)).body.pipeThrough(new DecompressionStream('gzip'))).arrayBuffer();
 const bitmap=async file=>createImageBitmap(await(await request(file)).blob(),{colorSpaceConversion:'none',premultiplyAlpha:'none'});
 const [bytes,src,photos,materials,probes,fieldIndex,wasm]=await Promise.all([
   unpack('scene.gz'),request('landscape.wgsl').then(r=>r.text()),
   Promise.all(['trees.png','survey.png','rough_wood.jpg','rock_face.jpg','aerial_grass_rock.jpg','grass_path_2.jpg','planting.png'].map(bitmap)),
   Promise.all(['floor.jpg','floor_n.jpg','wood_n.jpg','rock_n.jpg','brick.jpg','prints.jpg','cover.png'].map(bitmap)),
   Promise.all(['morning.gz','sunset.gz'].map(unpack)),request('field.bin').then(r=>r.arrayBuffer()),
   params.get('runtime')==='js'&&!benchmarking?null:loadGolfRuntime(request('runtime.wasm')).catch(e=>{
     if(benchmarking||params.get('runtime')==='wasm')throw e;
     console.warn('Mojo runtime unavailable. Using JavaScript.',e);return null;
   })
 ]);
 scene=parse(bytes);
 const indexCanvas=document.createElement("canvas");indexCanvas.width=indexCanvas.height=3072;
 const idx=indexCanvas.getContext("2d",{willReadFrequently:true});idx.drawImage(photos[1],0,0);surfaceIndex=new Uint8Array(3072*3072);
 const basinIds=new Uint8Array(surfaceIndex.length);
 const stages=pondStages(idx,surfaceIndex,basinIds,scene);
 const picker=by('water');
 if([...picker.options].some(o=>o.value===params.get('water')))picker.value=params.get('water');
 const stageArea=stages.apply(picker.value);
 pondMap=stages;
 indexCanvas.width=indexCanvas.height=1;
 const module=dev.createShaderModule({code:src}),info=await module.getCompilationInfo();
 const errors=info.messages.filter(m=>m.type==='error');
 if(errors.length)throw Error(errors.map(m=>m.lineNum+' '+m.message).join('\n'));
 const buf=(d,usage)=>{const b=dev.createBuffer({size:d.byteLength,usage,mappedAtCreation:true});new Uint8Array(b.getMappedRange()).set(new Uint8Array(d.buffer,d.byteOffset,d.byteLength));b.unmap();return b};
 const VB=GPUBufferUsage.VERTEX, IB=GPUBufferUsage.INDEX,texFlags=GPUTextureUsage.TEXTURE_BINDING|GPUTextureUsage.RENDER_ATTACHMENT;
 function texture(source,mipped,stack=null,layer=0){
   const size=[source.width,source.height],levels=mipped?1+floor(Math.log2(max(...size))):1;
   const t=stack||dev.createTexture({format:'rgba8unorm',size,mipLevelCount:levels,usage:texFlags|GPUTextureUsage.COPY_DST});
   const c=document.createElement('canvas');
   for(let l=0;l<levels;l++){
     let pic=source;
     if(l){c.width=max(1,size[0]>>l);c.height=max(1,size[1]>>l);const g=c.getContext('2d',{willReadFrequently:true});g.imageSmoothingQuality='high';g.drawImage(source,0,0,c.width,c.height);pic=c}
     if(pic instanceof HTMLCanvasElement){
        const raw=pic.getContext("2d").getImageData(0,0,pic.width,pic.height);
        queue.writeTexture({texture:t,mipLevel:l,origin:[0,0,layer]},raw.data,{bytesPerRow:pic.width*4},[pic.width,pic.height]);
     }else queue.copyExternalImageToTexture({source:pic},{texture:t,mipLevel:l,origin:[0,0,layer]},[pic.width,pic.height]);
   }
   if(!stack)return t.createView();
 }
 const chart=dev.createTexture({size:[3072,3072],format:'rgba8unorm',usage:texFlags|GPUTextureUsage.COPY_DST});
 queue.copyExternalImageToTexture({source:photos[1]},{texture:chart},[3072,3072]);
 function patchChart(){
   queue.writeTexture({texture:chart,origin:[stages.x0,stages.z0]},stages.raw.data,
     {bytesPerRow:stages.w*4},[stages.w,stages.h]);
 }
 patchChart();
 const tex=[...photos.slice(0,6),signs(),photos[6]].map((p,i)=>i===1?chart.createView():texture(p,i!==6));
 photos.forEach(p=>p.close());
 const stored=GPUTextureUsage.TEXTURE_BINDING|GPUTextureUsage.COPY_DST;
 const stack=dev.createTexture({size:[1024,1024,materials.length],format:'rgba8unorm',mipLevelCount:11,usage:stored|GPUTextureUsage.RENDER_ATTACHMENT});
 materials.forEach((pic,i)=>{texture(pic,true,stack,i);pic.close()});
 const environment=dev.createTexture({size:[2048,512,2],format:'rgb9e5ufloat',usage:stored});
 probes.forEach((bytes,i)=>queue.writeTexture({texture:environment,origin:[0,0,i]},bytes,{bytesPerRow:8192},[2048,512]));
 const elevation=dev.createTexture({size:[scene.N,scene.N],format:'r16uint',usage:stored});
 queue.writeTexture({texture:elevation},scene.h,{bytesPerRow:scene.N*2},[scene.N,scene.N]);
 const canopy=dev.createTexture({size:[scene.dim,scene.dim],format:'r8unorm',usage:stored});
 queue.writeTexture({texture:canopy},scene.shade,{bytesPerRow:scene.dim},[scene.dim,scene.dim]);
 tex.push(stack.createView(),environment.createView(),elevation.createView(),canopy.createView());
 const samp=dev.createSampler({magFilter:'linear',minFilter:'linear'}),rep=dev.createSampler({magFilter:'linear',minFilter:'linear',mipmapFilter:'linear',addressModeU:'repeat',addressModeV:'repeat'});
 const scope=GPUShaderStage.VERTEX|GPUShaderStage.FRAGMENT;
 const b0=dev.createBindGroupLayout({entries:[{binding:0,visibility:scope,buffer:{}},...([1,2].map(binding=>({binding,visibility:scope,sampler:{}}))),...tex.map((_,i)=>({binding:i+3,visibility:i===10?GPUShaderStage.VERTEX:scope,
   texture:i===10?{sampleType:'uint'}:i===8||i===9?{viewDimension:'2d-array'}:{}}))]});
 const b1=dev.createBindGroupLayout({entries:[{binding:0,visibility:2,texture:{sampleType:'depth'}},{binding:1,visibility:2,sampler:{type:'comparison'}},{binding:2,visibility:2,texture:{viewDimension:'2d-array'}},{binding:3,visibility:2,texture:{sampleType:'depth'}}]});
 const makeGroup=(layout,resources)=>dev.createBindGroup({layout,entries:resources.map((resource,binding)=>({resource,binding}))});
 const uni=()=>dev.createBuffer({size:352,usage:GPUBufferUsage.UNIFORM|GPUBufferUsage.COPY_DST});
 const U=uni(),R=[uni(),uni()],N=uni(),bind=b=>makeGroup(b0,[{buffer:b},samp,rep,...tex]),mainSet=bind(U),mirrorSet=R.map(bind),nearSet=bind(N);
 const layout=dev.createPipelineLayout({bindGroupLayouts:[b0,b1]}),lightLayout=dev.createPipelineLayout({bindGroupLayouts:[b0]});
 const vertex={arrayStride:24,attributes:[0,1].map(i=>({shaderLocation:i,offset:i*12,format:'float32x3'}))};
 const instance={arrayStride:48,stepMode:'instance',attributes:[0,1,2].map(i=>({shaderLocation:2+i,offset:16*i,format:'float32x4'}))};
 const depth='depth24plus',working='rgba16float';
 const pipeline=(vs,fs,buffers,shadow=false,glass=false)=>dev.createRenderPipelineAsync({layout:shadow?lightLayout:layout,vertex:{module,entryPoint:vs,buffers},fragment:{module,entryPoint:fs,targets:shadow?[]:[{format:working,blend:glass?{color:{srcFactor:'src-alpha',dstFactor:'one-minus-src-alpha'},alpha:{srcFactor:'one',dstFactor:'zero'}}:undefined}]},primitive:{topology:'triangle-list'},depthStencil:{format:depth,depthWriteEnabled:vs!=='skyV'&&!glass,depthCompare:shadow?'less':vs==='skyV'?'greater-equal':'greater'}});
 const [sky,ground,opaque,shadow,glass,blades]=await Promise.all([pipeline('skyV','skyF',[]),pipeline('terrainV','terrainF',[vertex]),pipeline('building','shade',[vertex,instance]),pipeline('caster','casterF',[vertex,instance],true),pipeline('building','shade',[vertex,instance],false,true),pipeline('bladeV','bladeF',[])]);
 const gradeModule=dev.createShaderModule({code:await(await request("grade.wgsl")).text()});
 const postPipeline=(entryPoint,targetFormat)=>dev.createRenderPipelineAsync({layout:'auto',vertex:{module:gradeModule,entryPoint:'vs'},fragment:{module:gradeModule,entryPoint,targets:[{format:targetFormat}]}});
 const [grade,extract,blur]=await Promise.all([postPipeline('fs',format),postPipeline('highlights',working),postPipeline('blur',working)]);
 const points=fieldTiles(dev,fieldIndex,coarse);
 const makeField=fineLayer=>dev.createRenderPipelineAsync({layout,vertex:{module,entryPoint:'fieldV',
   constants:{fineLayer,fieldDebug:params.has('lod')},buffers:[{arrayStride:12,stepMode:'instance',attributes:[
     {shaderLocation:0,offset:0,format:'float32x2'},{shaderLocation:1,offset:8,format:'unorm8x4'}]}]},
   fragment:{module,entryPoint:'fieldF',targets:[{format:working,blend:{color:{srcFactor:'src-alpha',dstFactor:'one-minus-src-alpha'},alpha:{srcFactor:'zero',dstFactor:'one'}}}]},
   primitive:{topology:'triangle-list'},depthStencil:{format:depth,depthWriteEnabled:false,depthCompare:'greater'}});
 const detailPipes=await Promise.all([makeField(false),makeField(true)]);
 const terrain=terrainGeometry(),tv=buf(terrain.v,VB|GPUBufferUsage.COPY_DST),ti=buf(terrain.ids,IB);
 const bulbs=[];
 const batches=scene.meshes.map(({v,ind,data})=>{
   const chunks=new Map(),spans=[],out=new Float32Array(data.length);let ptr=0;
   for(let i=0;i<data.length;i+=12){
     const x=data[i],z=data[i+2],m=data[i+3],s=max(data[i+4],data[i+5],data[i+6]);
     if(m===7||m===21||m===29&&data[i+11]>0){
       const power=m===29?data[i+11]:m===21?.14:data[i+4]>.19?1:.48;
       bulbs.push([x,data[i+1],z,power]);
     }
     const far=m===10?(data[i+11]>=3?135:1600):m===4?165:s>6?800:s>2?390:s>.49?155:64;
     const size=far>1000?96:far>300?48:22;
     const u=floor(x/size),w=floor(z/size),key=[m===4,far,u,w].join('/');
     if(!chunks.has(key))chunks.set(key,{x:(u+.5)*size,z:(w+.5)*size,r:size*.72,far,glass:m===4,list:[]});
     const b=chunks.get(key);b.list.push(i);b.r=max(b.r,s+size*.71);
   }
   for(const c of chunks.values()){c.first=ptr/12;c.count=c.list.length;for(const i of c.list){out.set(data.subarray(i,i+12),ptr);ptr+=12}delete c.list;spans.push(c)}
   return {v:buf(v,VB),i:buf(ind,IB),instances:buf(out,VB),count:ind.length,spans};
 });
 const target=(width,height,format,layers=1)=>dev.createTexture({size:[width,height,layers],format,usage:texFlags});
 const smSize=coarse?1536:2048,sm=target(smSize,smSize,depth).createView();
 const compare=dev.createSampler({compare:'less-equal',magFilter:'linear',minFilter:'linear'});
 const nearSize=coarse?1024:1536,fineDepth=target(nearSize,nearSize,depth).createView();
 const empty=target(1,1,working,2).createView(),mirrorInfo=makeGroup(b1,[sm,compare,empty,fineDepth]);
 const glow=[];
 let dep,refl,layers,rd,mainInfo,beauty,gradeInfo,width=0,heightPx=0,rw,rh;
 function resize(){
   const ratio=min(devicePixelRatio,Math.sqrt((coarse?1020000:2260000)/(innerWidth*innerHeight)));
   const w=max(1,Math.round(innerWidth*ratio)),h=max(1,Math.round(innerHeight*ratio));
   if(w===width&&h===heightPx)return;
   invalidMirror=true;
   width=canvas.width=w;heightPx=canvas.height=h;rw=max(1,w>>1);rh=max(1,h>>1);
   beauty?.destroy();dep?.destroy();rd?.destroy();refl?.destroy();dep=target(w,h,depth);rd=target(rw,rh,depth);refl=target(rw,rh,working,2);
   layers=[0,1].map(baseArrayLayer=>refl.createView({dimension:'2d',baseArrayLayer,arrayLayerCount:1}));
   beauty=target(w,h,working);
   for(const layer of glow)layer.tex.destroy();
   glow.length=0;
   let view=beauty.createView();
   for(const shift of [2,3,4]){
     const pipe=shift===2?extract:blur,tex=target(max(1,w>>shift),max(1,h>>shift),working);
     const entries=[{binding:0,resource:view},{binding:2,resource:samp}];
     if(shift===2)entries.push({binding:1,resource:dep.createView()},{binding:5,resource:{buffer:U}},
       {binding:6,resource:sm},{binding:7,resource:compare});
     const group=dev.createBindGroup({layout:pipe.getBindGroupLayout(0),entries});
     view=tex.createView();glow.push({tex,view,pipe,group});
   }
   gradeInfo=makeGroup(grade.getBindGroupLayout(0),[beauty.createView(),dep.createView(),samp,glow[0].view,glow[2].view]);
   mainInfo=makeGroup(b1,[sm,compare,refl.createView(),fineDepth]);
 }
 let lastLight,lights=new Float32Array(48),lightKey='';
 const rebuildWater=()=>waterVisibility(surfaceIndex,3072,1336,-300,-556,height,scene.meshes[0].data,basinIds,scene.water);
 let visibleWater=rebuildWater();
 if(wasm){
   compiled=golfRuntime(wasm,scene,surfaceIndex,grid,batches,terrain.tiles);
   visibleWater.pack(compiled);runtime=compiled;compiled.batching=params.get('batch')!=='off';
 }
 const candidates=[];
 const mirrors={coverage:0,lastArea:0,mode:params.get('mirrors')||'auto',frames:0,passes:0,culled:0,required:false,
    planes:[],stage:picker.value,stageArea,secondary:0};
 let invalidMirror=true,previousPose=null;
 picker.onchange=()=>{
   mirrors.stage=picker.value;mirrors.stageArea=stages.apply(picker.value);
   patchChart();
   queue.writeTexture({texture:elevation},scene.h,{bytesPerRow:scene.N*2},[scene.N,scene.N]);
   // Changing a stage is an explicit action. Update terrain once, outside
   // the animation loop. Index order, topology and tile limits are invariant.
   queue.writeBuffer(tv,0,terrainGeometry().v);
   visibleWater=rebuildWater();if(compiled)visibleWater.pack(compiled);invalidMirror=true;mirrors.planes=[];
   if(location.protocol!=='file:'){
     const link=new URL(location.href);
     link.searchParams.set('water',picker.value);link.searchParams.set('view','10-15');
     history.replaceState(null,'',link);
   }
   jump(areas.get('10-15'));if(manual)draw();
 };
 const timestamps=timer?dev.createQuerySet({type:'timestamp',count:12}):null;
 const resolved=timer?dev.createBuffer({size:64,usage:GPUBufferUsage.QUERY_RESOLVE|GPUBufferUsage.COPY_SRC}):null;
 const readout=timer?dev.createBuffer({size:64,usage:GPUBufferUsage.MAP_READ|GPUBufferUsage.COPY_DST}):null;
 let timing=false,timedMirror=0,capture=null;
 // Resolve each frame into a different aligned range. Map once after the
 // route, keeping GPU timing off the frame's critical path.
 function beginCapture(count){
   if(!timer)return;
   if(timing||capture||count<1||count>2048)throw Error('Invalid timestamp capture');
   const size=count*256;
   capture={size,count,index:0,first:new Uint8Array(count),
     data:dev.createBuffer({size,usage:GPUBufferUsage.QUERY_RESOLVE|GPUBufferUsage.COPY_SRC})};
   timing=true;
 }
 async function endCapture(){
   if(!timer){await queue.onSubmittedWorkDone();return null}
   timing=false;
   const {size,count,index,first,data}=capture;
   capture=null;
   if(index!==count)throw Error('Incomplete GPU capture');
   const read=dev.createBuffer({size,usage:GPUBufferUsage.COPY_DST|GPUBufferUsage.MAP_READ});
   try{
     const enc=dev.createCommandEncoder();
     enc.copyBufferToBuffer(data,0,read,0,size);queue.submit([enc.finish()]);
     await read.mapAsync(GPUMapMode.READ);
     const q=new BigUint64Array(read.getMappedRange());
     return Array.from(first,(start,i)=>{
       const a=q[32*i+start],b=q[32*i+5];
       if(a===0n||b<=a)throw Error('Invalid GPU timestamps');
       return Number(b-a)/1e6;
     });
   }finally{read.destroy();data.destroy()}
 }
 const stamps=i=>timing?{querySet:timestamps,beginningOfPassWriteIndex:i,endOfPassWriteIndex:i+1}:undefined;
 async function measure(){
   if(!timer)throw Error('WebGPU timestamps unavailable');
   timing=true;timedMirror=0;draw();timing=false;
   await readout.mapAsync(GPUMapMode.READ);
   const q=new BigUint64Array(readout.getMappedRange());
   const record={mirror:timedMirror?Number(q[1]-q[0]+(timedMirror===2?q[7]-q[6]:0n))/1e6:0,main:Number(q[3]-q[2])/1e6,
     render:Number(q[5]-q[timedMirror?0:2])/1e6,area:timedMirror?mirrors.lastArea:0};
   readout.unmap();return record;
 }
 let shadowKey='',fineKey='',reflectionFrame=0;
 function draw(sampleCamera){
   if(capture)timedMirror=0;
   resize();
   // Resource preparation cannot invalidate the pose. Sample after admission
   // and resize, immediately before choosing reflection, light and draw lists.
   if(sampleCamera)sampleCamera();
   const t=clock,px=loc[0],pz=loc[2];
   // Fitted focal lengths apply to reference viewpoints. Preserve the wider
   // vertical framing for phones and the regular field of view for free travel.
   const lens=chosen?.[0]===0&&chosen[7]>.6&&chosen[7]<1.4?chosen[7]:1.076;
   const fov=width<heightPx?1.423:lens,sy=1/Math.tan(fov/2),sx=sy*heightPx/width;
   const fx=sin(yaw),fz=-cos(yaw),cp=cos(pitch),sp=sin(pitch);
   (runtime?runtime.visibleWater:visibleWater)(px,loc[1],pz,fx,fz,sp,cp,sx,sy,candidates);
   const old=mirrors.planes;
   // A small retention margin avoids trading the second layer on every
   // slight camera movement. Plane identity always follows the sampled cell.
   for(const p of candidates)p.rank=p.area*(old.some(q=>q.id===p.id)?1.12:1);
   candidates.sort((a,b)=>b.rank-a.rank||a.id-b.id);
   const planes=candidates.filter(p=>p.area>.00012).slice(0,2);
   let dist=Infinity;
   for(const p of planes){
     const j=(p.id-1)*4;
     dist=min(dist,hypot(scene.water[j]-px,scene.water[j+1]-pz)-scene.water[j+3]*.6);
     p.fade=clamp((p.area-.00012)/.00033,0,1);
   }
   const changed=planes.length!==old.length||planes.some((p,i)=>p.id!==old[i].id);
   mirrors.planes=planes;
   const cx=Math.round(px/16)*16,cz=Math.round(pz/16)*16;
   const nx=Math.round(px/3)*3,nz=Math.round(pz/3)*3;
   const key=[cx,cz,sunset].join(':'),localKey=[nx,nz,sunset].join(':');
   const az=sunset?-2.98:-.46,el=sunset?.175:.838;
   const sun=[cos(az)*cos(el),sin(el),sin(az)*cos(el)];
   const near=[floor(px),floor(loc[1]),floor(pz)].join();
   if(near!==lightKey){
     lightKey=near;
     const nearLights=bulbs.filter(b=>abs(b[0]-px)<12&&abs(b[2]-pz)<12&&abs(b[1]-loc[1])<3.3);
     const sq=b=>(b[0]-px)**2+(b[1]-loc[1])**2+(b[2]-pz)**2;
     nearLights.sort((a,b)=>sq(a)-sq(b));lights.fill(0);
     nearLights.slice(0,12).forEach((l,k)=>lights.set(l,k*4));
   }
   const uniform=(reflection,close=false,level=0)=>{const sign=reflection?-1:1;
     return new Float32Array([px,reflection?2*level-loc[1]:loc[1],pz,t,-fz,0,fx,sx,-fx*sp,cp*sign,-fz*sp,sy,fx*cp,sp*sign,fz*cp,Number(reflection),...sun,Number(sunset),cx,height(cx,cz)+3,cz,142,reflection?rw:width,reflection?rh:heightPx,level,((startHour+(params.has('manual')?0:(performance.now()-started)/3600000))*TAU),...scene.fit,Number(close)+2*Number(coarse),...lights,nx,height(nx,nz)+3,nz,21,
       planes[0]?.id??-1,planes[1]?.id??-1,planes[0]?.fade??0,planes[1]?.fade??0]);
   };
   queue.writeBuffer(U,0,uniform(false));const encoder=dev.createCommandEncoder();

   function seen(x,z,r){const dx=x-px,dz=z-pz;return abs(pitch)>1.02||dx*fx+dz*fz+r*1.6>hypot(dx,dz)*cos(Math.atan(1/sx)+abs(pitch)*.86+.19)}
   if(runtime){
     const cone=abs(pitch)>1.02?-2:cos(Math.atan(1/sx)+abs(pitch)*.86+.19);
     runtime.view(px,pz,fx,fz,cone,cx,cz,shadowKey!==key,fineKey!==localKey?(sunset?164:82):0);
   }
   function objects(pass,mode,range=260){
     pass.setPipeline(mode===2?shadow:mode===1?glass:opaque);
     if(runtime)return runtime.objects(pass,mode===2&&range!==260?3:mode);
     for(const b of batches){
       pass.setVertexBuffer(0,b.v);pass.setVertexBuffer(1,b.instances);pass.setIndexBuffer(b.i,'uint32');
       for(const c of b.spans){
         if(c.glass!==(mode===1))continue;
         if(mode===2){if(abs(c.x-cx)>c.r+range||abs(c.z-cz)>c.r+range)continue}
         else if((c.x-px)**2+(c.z-pz)**2>(c.far+c.r)**2||!seen(c.x,c.z,c.r))continue;
         pass.drawIndexed(b.count,c.count,0,0,c.first);
       }
     }
   }
   function depthAtt(view,clear=0){return {view,depthLoadOp:'clear',depthStoreOp:'store',depthClearValue:clear}}
   const firstShadow=shadowKey!==key?8:fineKey!==localKey?10:-1;
   if(shadowKey!==key){
     const pass=encoder.beginRenderPass({timestampWrites:stamps(8),colorAttachments:[],depthStencilAttachment:depthAtt(sm,1)});
     pass.setBindGroup(0,mainSet);objects(pass,2);pass.end();shadowKey=key;
   }
   if(fineKey!==localKey){
     queue.writeBuffer(N,0,uniform(false,true));
     const pass=encoder.beginRenderPass({timestampWrites:stamps(10),colorAttachments:[],depthStencilAttachment:depthAtt(fineDepth,1)});
     pass.setBindGroup(0,nearSet);objects(pass,2,sunset?164:82);pass.end();fineKey=localKey;
   }
   function render(mirror,clip=false,layer=0){
     if(mirror&&timing)timedMirror++;
     const pass=encoder.beginRenderPass({timestampWrites:stamps(mirror?(layer?6:0):2),colorAttachments:[{view:mirror?layers[layer]:beauty.createView(),loadOp:'clear',clearValue:[.45,.62,.72,1],storeOp:'store'}],depthStencilAttachment:depthAtt((mirror?rd:dep).createView())});
     if(mirror){
       let area=1;
       if(clip){
         const windowRect=planes[layer].rect;
         const x=max(0,floor(windowRect[0]*rw)-2),y=max(0,floor(windowRect[1]*rh)-2);
         const w=min(rw,Math.ceil(windowRect[2]*rw)+2)-x,h=min(rh,Math.ceil(windowRect[3]*rh)+2)-y;
         if(w>0&&h>0){pass.setScissorRect(x,y,w,h);area=w*h/(rw*rh)}
       }
       mirrors.coverage+=area;mirrors.lastArea+=area;
     }
     pass.setBindGroup(0,mirror?mirrorSet[layer]:mainSet);pass.setBindGroup(1,mirror?mirrorInfo:mainInfo);
     pass.setPipeline(ground);pass.setVertexBuffer(0,tv);pass.setIndexBuffer(ti,'uint32');
     if(runtime)runtime.terrain(pass);else{
     let start=-1,end=0;
     for(const [i,count,x,z,r] of terrain.tiles){
       if(!seen(x,z,r+24))continue;
       if(i!==end&&start>=0){pass.drawIndexed(end-start,1,start);start=-1}
       if(start<0)start=i;end=i+count;
     }
     if(start>=0)pass.drawIndexed(end-start,1,start);
     }
     objects(pass,0);
     if(!mirror&&loc[1]-height(px,pz)<12){
       pass.setPipeline(blades);pass.draw(6,(coarse?152:224)**2);
     }
     pass.setPipeline(sky);pass.draw(3);
     if(!mirror&&loc[1]-height(px,pz)<36)points.draw(pass,detailPipes,px,pz,seen);
     objects(pass,1);pass.end();
   }
   mirrors.frames++;
   // A distant target can be retained only for an identical camera.
   // Even a turn in place changes a planar reflection's projection.
   const moving=!previousPose||previousPose.x!==px||previousPose.y!==loc[1]||
     previousPose.z!==pz||previousPose.yaw!==yaw||previousPose.pitch!==pitch||previousPose.sx!==sx||previousPose.sy!==sy;
   const due=lastLight!==sunset||changed||moving||dist<95||reflectionFrame%8===0;
   const clip=mirrors.mode==='auto';
   mirrors.required=planes.length>0;mirrors.lastArea=0;
   if(!planes.length){if(due)mirrors.culled++;invalidMirror=true}
   if(planes.length&&(invalidMirror||due||mirrors.mode==='always')){
     for(let i=0;i<planes.length;i++){
       queue.writeBuffer(R[i],0,uniform(true,false,planes[i].level));
       render(true,clip,i);mirrors.passes++;if(i)mirrors.secondary++;
     }
     previousPose={x:px,y:loc[1],z:pz,yaw,pitch,sx,sy};
     invalidMirror=false;lastLight=sunset;
   }
   reflectionFrame++;render(false);
   for(const {view,pipe,group} of glow){
     const pass=encoder.beginRenderPass({colorAttachments:[{view,loadOp:'clear',storeOp:'store'}]});
     pass.setPipeline(pipe);pass.setBindGroup(0,group);pass.draw(3);pass.end();
   }
   const post=encoder.beginRenderPass({timestampWrites:stamps(4),colorAttachments:[{view:ctx.getCurrentTexture().createView(),loadOp:"clear",storeOp:"store"}]});
   post.setPipeline(grade);post.setBindGroup(0,gradeInfo);post.draw(3);post.end();
   if(capture){
     if(capture.index>=capture.count)throw Error('Too many timed frames');
     capture.first[capture.index]=firstShadow>=0?firstShadow:timedMirror?0:2;
     encoder.resolveQuerySet(timestamps,0,12,capture.data,capture.index++*256);
   }else if(timing){
     encoder.resolveQuerySet(timestamps,0,8,resolved,0);
     encoder.copyBufferToBuffer(resolved,0,readout,0,64);
   }
   queue.submit([encoder.finish()]);
 }
 return {draw,beginCapture,endCapture,resetBenchmark(){
   shadowKey=fineKey=lightKey='';previousPose=null;invalidMirror=true;mirrors.planes=[];reflectionFrame=0;
 },measure:timer?measure:null,detail:points.stats,mirrors,get visibleWater(){return visibleWater},adapter:adapter.info?.description||adapter.info?.vendor||'WebGPU',device:dev};
}
const map=by('map'),mg=map.getContext('2d',{willReadFrequently:true}),baseMap=new Image();baseMap.src='survey.png';
const X=x=>(x+228)*.66,Z=z=>(z+462)*.62;
function drawMap(){
 if(menu.hidden||!scene||!baseMap.complete)return;
 const w=800,h=680;
 mg.drawImage(baseMap,72*3072/1336,94*3072/1336,w/.66*3072/1336,h/.62*3072/1336,0,0,w,h);
 if(pondMap){
   const {overlay,x0,z0,w:dx,h:dz}=pondMap;
   mg.drawImage(overlay,X(x0*1336/3072-300),Z(z0*1336/3072-556),dx*1336/3072*.66,dz*1336/3072*.62);
 }
 const layer=mg.getImageData(0,0,w,h),p=layer.data;
 const cols=[0xbdcda8,0x85aa70,0x5a8c62,0x678e46,0xf3e5ba,0xe7e1cc,0xf8f5e7,0xceccbb,0x749a87,0x67989d,0x958a70];
 for(let i=0;i<p.length;i+=4){const col=cols[Math.round(p[i]/20)]||cols[0],q=p[i+1]*.18-22;p[i]=(col>>16)+q;p[i+1]=((col>>8)&255)+q;p[i+2]=(col&255)+q}
 mg.putImageData(layer,0,0);
 for(const [g,n,x,,z] of views){
   if(g===1){
     mg.beginPath();mg.arc(X(x),Z(z),14,0,TAU);mg.fillStyle='#214535';mg.fill();mg.fillStyle='#fff';mg.font='bold 17px system-ui';mg.textAlign='center';mg.fillText(n,X(x),Z(z)+6)
   }
   if(g===3||g===6){mg.fillStyle='#86573d';mg.fillRect(X(x)-5,Z(z)-3,10,7)}
 }
 mg.font='bold 21px Georgia';mg.fillStyle='#1b3834';mg.fillText('Club',X(-64),Z(32));mg.fillText('Truscott',X(174),Z(212));
 mg.save();mg.translate(X(loc[0]),Z(loc[2]));mg.rotate(yaw);mg.beginPath();mg.moveTo(0,-21);mg.lineTo(-11,11);mg.lineTo(0,6);mg.lineTo(11,11);mg.closePath();mg.fillStyle='#f7b447';mg.fill();mg.strokeStyle='#fff';mg.lineWidth=3;mg.stroke();mg.restore();
}
function list(){
 const group=Number(by('group').value),places=by('places');places.replaceChildren();
 const seen=new Set();
 for(const p of views){
   if(p[0]!==group||seen.has(p[1]))continue;
   seen.add(p[1]);const b=document.createElement('button');b.textContent=nameOf(p);b.setAttribute('aria-pressed',String(p===chosen));b.onclick=()=>jump(p);places.appendChild(b);
 }
}
function closeMap(){menu.hidden=true;menu.scrollTop=0;canvas.focus({preventScroll:true})}
function openMap(){delivery?.reset();lookInput=null;by('group').value=String(chosen?.[0]??0);keys.clear();padReset();menu.hidden=false;drawMap();list();by('close').focus({preventScroll:true})}
function padReset(){stick.fill(0);pad.firstElementChild.style.transform=''}
function controls(){
 by('group').onchange=list;by('explore').onclick=openMap;by('close').onclick=closeMap;
 by('mode').onclick=setFly;by('run').onclick=()=>{fast=!fast;labels()};
 by('fullscreen').onclick=()=>document.fullscreenElement?document.exitFullscreen():document.documentElement.requestFullscreen();
 map.onclick=e=>{
   const r=map.getBoundingClientRect(),fac=min(r.width/800,r.height/680);
   const x=(e.clientX-r.left-r.width/2)/fac+400,z=(e.clientY-r.top-r.height/2)/fac+340;
   if(x<0||z<0||x>800||z>680)return;
   const near=views.find(([g,,u,,v])=>g===1&&hypot(X(u)-x,Z(v)-z)<17);
   if(near){const g=Number(by('group').value);jump([2,9,10].includes(g)?areas.get(g+'-'+near[1]):near);return}
   const u=x/.66-228,v=z/.62-462;
   let y=support(u,v,height(u,v));
   if(!Number.isFinite(y)){const q=views.filter(p=>p[0]!==5&&p[0]!==4&&p[0]!==3).sort((a,b)=>hypot(u-a[2],v-a[4])-hypot(u-b[2],v-b[4]));jump(q[0]);return}
   jump([0,0,u,y+1.6,v,yaw,0]);by('title').textContent='Aspen valley';
 };
 let previous=0;
 createFlintWalkControls({surface:canvas,pad,onLook:(dx,dy)=>{
   if(!menu.hidden)return;
   if(!optimized){yaw+=dx*.004;pitch=clamp(pitch-dy*.004,-1.51,1.51);return}
   // Accumulate every pointer delta in order, preserving pole clamping.
   lookInput??={yaw,pitch};lookInput.yaw+=dx*.004;
   lookInput.pitch=clamp(lookInput.pitch-dy*.004,-1.51,1.51);
   if(diagnostic)lookInput.time=performance.now();
 },onTap:()=>{if(!menu.hidden){closeMap();return}const now=performance.now();if(now-previous<300)document.body.classList.toggle('off');previous=now},onStick:(x,y)=>{stick[0]=x;stick[1]=y;pad.firstElementChild.style.transform='translate('+x*32+'px,'+(-y*32)+'px)'},onReset:()=>{keys.clear();padReset()}});
 for(const [id,k] of [['up','KeyE'],['down','KeyQ']]){
   const b=by(id);b.onpointerdown=e=>{b.setPointerCapture(e.pointerId);keys.add(k)};b.onlostpointercapture=()=>keys.delete(k);
 }
 window.addEventListener('keydown',e=>{
   if(e.metaKey||e.ctrlKey||e.altKey)return;
   if(e.code==='Escape'){closeMap();document.body.classList.remove('off');return}
   if(e.code==='KeyM'&&!e.repeat){menu.hidden?openMap():closeMap();return}
   if(!menu.hidden)return;
   if(e.code==='KeyL'&&!e.repeat)lightButton.click();
   if(e.code==='KeyF'&&!e.repeat)setFly();
   if(e.code==='BracketRight'||e.code==='BracketLeft'){
      const options=[...areas.values()].filter(v=>v[0]===chosen[0]);
      const at=options.findIndex(p=>p[1]===chosen[1]);jump(options[(at+(e.code==='BracketRight'?1:-1)+options.length)%options.length]);
   }
   if(e.code==='KeyH'&&!e.repeat)document.body.classList.toggle('off');
   keys.add(e.code);
 });
 window.addEventListener('keyup',e=>keys.delete(e.code));
}
function fail(e){
 delivery?.close();console.error(e);ready=false;by('loading').hidden=false;statusText.textContent=e.message||String(e);
}
function interactive(){return ready&&menu.hidden&&!document.hidden&&!manual}
function renderFrame(stamp,elapsed,row){
 renderer.draw(()=>{
   if(lookInput){
     yaw=lookInput.yaw;pitch=lookInput.pitch;
     if(row)row.inputAge=performance.now()-lookInput.time;
     lookInput=null;
   }
   const dt=min(.065,elapsed);clock+=dt;move(dt);
 });
 frames++;
 if(row){
   row.location=chosen[0]+'-'+chosen[1];row.mirrors=renderer.mirrors.planes.length;
   row.source=runtime?.stats.source;row.draws=runtime?.stats.submitted;
   row.width=canvas.width;row.height=canvas.height;
 }
}
function frame(ms){
 if(!ready)return;
 if(interactive()){
   if(optimized)delivery.offer(ms);
   else{
     const dt=clamp((ms-lastT)/1000,0,.065);
     clock+=dt;move(dt);renderer.draw();frames++;
   }
 }else delivery.reset();
 lastT=ms;requestAnimationFrame(frame);
}
function diagnostics(){
 const report=()=>({version:1,adapter:renderer.adapter,runtime:runtime?'wasm':'js',
   userAgent:navigator.userAgent,viewport:[innerWidth,innerHeight,devicePixelRatio],coarse,
   limit:delivery.limit,stats:{...delivery.stats},samples:delivery.samples()});
 const button=document.createElement('button');button.id='save-pacing';
 button.style.cssText='position:fixed;z-index:1;left:50%;transform:translateX(-50%);bottom:max(14px,env(safe-area-inset-bottom));white-space:nowrap;font:600 12px system-ui;background:#142822e8;color:#fff';
 button.textContent='Save timing data';document.body.append(button);
 button.onclick=()=>{
   const link=document.createElement('a');
   const url=URL.createObjectURL(new Blob([JSON.stringify(report())],{type:'application/json'}));
   link.href=url;link.download='aspen-frame-timing.json';document.body.append(link);link.click();link.remove();
   setTimeout(()=>URL.revokeObjectURL(url),30000);
 };
 window.aspen.timing=report;
}
init().then(g=>{
 renderer=g;
 delivery=new FlintWebGPUFramePacer(g.device.queue,renderFrame,{
   limit:2,history:diagnostic?3600:0,active:interactive,onError:fail
 });
 document.addEventListener('visibilitychange',()=>{delivery.reset();lookInput=null;keys.clear();padReset()});
 if(!benchmarking)controls();jump(areas.get(params.get('view')||'0-0')||areas.get('0-0'));
 if(params.has('clean'))document.body.classList.add('off');
 ready=true;window.aspen={delivery,get runtime(){return runtime?'wasm':'js'},views,areas,loc,jump,height,support,step,move,renderer,scene,keys,stick,get frames(){return frames},get feet(){return feet},get yaw(){return yaw},get pitch(){return pitch},get flying(){return fly},look:(a,b)=>{lookInput=null;yaw=a;pitch=b},draw:()=>renderer.draw()};
 by('loading').hidden=true;
 if(diagnostic&&!manual)diagnostics();
 if(params.has('compare')&&compiled){
   window.aspen.setOptimized=value=>{
     delivery.reset();lookInput=null;optimized=Boolean(value);compiled.batching=optimized;
   };
 }
 if(benchmarking){
   window.aspen.selectRuntime=mode=>{
     if(!['js','wasm'].includes(mode)||!compiled)throw Error('Invalid benchmark runtime');
     runtime=mode==='wasm'?compiled:null;walkTime=0;keys.clear();padReset();
     renderer.resetBenchmark();clock=0;
   };
   window.aspen.tick=dt=>{clock+=dt;move(dt);renderer.draw()};
   const script=document.createElement('script');
   script.src=typeof embedded==='undefined'?'benchmark.js':embedded['benchmark.js'];
   script.onerror=()=>fail(Error('Cannot load benchmark'));document.head.appendChild(script);
 }else requestAnimationFrame(frame);
}).catch(fail);
