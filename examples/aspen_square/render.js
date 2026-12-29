const residuals=new FlintGaussianPass(gl,Uint8Array.from(atob('@@SPLATS@@'),c=>c.charCodeAt(0)),makeProgram);
const weather=makeProgram(`#version 300 es
precision highp float;
uniform vec3 eye,rightV,upV,forwardV;uniform vec2 lens;
uniform float time,pixels,snow;
out float alpha;flat out float steam;
float rand(float t){return fract(sin(t*7.1413)*32516.471);}
void main(){
 float k=float(gl_VertexID)+.5;
 steam=step(k,270.);vec3 p;float scale;
 if(steam>.5){
  float t=fract(rand(k)*8.+time*(.178+.054*rand(k+5.)));
  p=vec3(-13.+(rand(k+11.)-.5)*11.,.17+t*1.32,4.12+(rand(k+8.)-.5)*5.74);
  if(k<120.)p=vec3(k<60.?-12.76:-18.65,.5+t*1.41,k<60.?-3.02:-5.46)+vec3(rand(k+1.)-.5,0.,rand(k+2.)-.5)*3.52;
  p.x+=(sin(time*.5+k)*.454+sin(p.z*.837+time*.51)*.747)*t;
  p.z+=.694*t*t+.426*t*cos(time*.63+p.x);
  scale=.357+t*1.31;alpha=.084*sin(t*3.1416)*(.842+.28*sin(k));
 }else{
  p=vec3(rand(k)*103.-51.5,mod(rand(k+17.)*20.-time*(.72+rand(k+21.)*.81),20.),rand(k+7.)*93.-45.);
  float gust=sin(.39*time+p.z*.072)+.51*sin(time*.892+p.x*.141);
  p.x+=.47*sin(k+time*.603)+.264*p.y+gust*.812;
  p.z+=.251*sin(k+time)+.46*cos(p.x*.104+time*.411);
  scale=.009+.026*pow(rand(k+3.),2.);alpha=snow*(.39+.37*rand(k+5.));
  if((abs(p.x)<40.&&p.z>10.6&&p.z<29.4&&p.y<13.)||(p.z< -10.37&&p.z> -26.58&&abs(p.x)<42.&&p.y<10.)||
    (p.z< -2.&&p.z> -9.6&&p.x>3.26&&p.x<17.3&&p.y<3.41)||(abs(p.x)<6.51&&p.z>29.1&&p.z<33.5&&p.y<3.3))alpha=0.;
 }
 vec3 d=p-eye;float z=dot(d,forwardV);
 gl_Position=vec4(dot(d,rightV)/lens.x,dot(d,upV)/lens.y,((169.046)*z-2.*169.*.046)/168.954,z);
 gl_PointSize=clamp(pixels*scale/(z*lens.y),1.,steam>.5?368.:14.);
 alpha*=smoothstep(.16,.85,z)*(1.-smoothstep(24.,43.,z));
}`,`#version 300 es
precision highp float;in float alpha;flat in float steam;out vec4 rgba;
void main(){float r=distance(gl_PointCoord,vec2(.5))*2.;rgba=vec4(.81,.889,1.,alpha*(1.-smoothstep(.05,.998,r))*(1.-steam*r));}`,'weather');
let pos=[0,1.6,40],yaw=0,pitch=0,zoom=1,day=0,snow=summer?0:1;
function camera(eye,r,u,d,hw,hh){
  v3('eye',eye);v3('rightV',r);v3('upV',u);v3('forwardV',d);v2('lens',hw,hh);
}
// Reuse one reflection target. Inside a bathroom the mirror takes priority over the floor.
const vanity=[];
for(const {src} of batches)for(let j=0;j<src.length;j+=15)
  if(src[j+12]===21&&(src[j+3]<.1||(src[j+4]<.06&&Math.abs(src[j+8])>1.55)))vanity.push(src.slice(j,j+3));
// Reuse the four nearest ceiling light depth maps until the occupied neighborhood changes.
function lampAtlas(){
  const n=low?384:768,map=texture(2*n,2*n,gl.DEPTH_COMPONENT24);
  gl.texParameteri(tex2,gl.TEXTURE_COMPARE_MODE,gl.COMPARE_REF_TO_TEXTURE);
  gl.texParameteri(tex2,gl.TEXTURE_COMPARE_FUNC,gl.LEQUAL);
  gl.texParameteri(tex2,gl.TEXTURE_MAG_FILTER,gl.LINEAR);
  gl.texParameteri(tex2,gl.TEXTURE_MIN_FILTER,gl.LINEAR);
  const F=gl.createFramebuffer();gl.bindFramebuffer(fb,F);
  gl.drawBuffers([gl.NONE]);gl.readBuffer(gl.NONE);
  gl.framebufferTexture2D(fb,gl.DEPTH_ATTACHMENT,tex2,map,0);checkFB();
  gl.bindFramebuffer(fb,null);
  return {map,F,n,ids:new Int32Array(4).fill(-1),centre:null,summer};
}
let atlasLights=lampAtlas();
function updateLampMaps(){
  if((atlasLights.n===384)!==low){
    gl.deleteFramebuffer(atlasLights.F);gl.deleteTexture(atlasLights.map);
    atlasLights=lampAtlas();
  }
  const a=atlasLights,last=a.centre;
  if(last&&summer===a.summer&&Math.hypot(pos[0]-last[0],pos[1]-last[1],pos[2]-last[2])<.765)return;
  if(a.summer!==summer)a.ids.fill(-1);
  a.centre=pos.slice();a.summer=summer;
  const candidates=[];
  for(let j=0;j<lights.length;j++){
    const [p,c]=lights[j],height=p[1]-pos[1];
    if(height<.287||height>1.69)continue;
    const r2=(pos[0]-p[0])**2+(pos[2]-p[2])**2;
    if(r2<49)candidates.push([j+1,(c[0]+c[1])/(r2+.61)]);
  }
  const ids=candidates.sort((l,r)=>r[1]-l[1]).slice(0,low?2:4).map(x=>x[0]);
  for(let i=0;i<4;i++)if(!ids.includes(a.ids[i]))a.ids[i]=-1;
  for(const id of ids){
    if(a.ids.includes(id))continue;
    const k=a.ids.indexOf(-1),eye=lights[id-1][0];
    const x=(k%2)*a.n,y=(k>>1)*a.n;
    gl.bindFramebuffer(fb,a.F);gl.enable(gl.SCISSOR_TEST);
    gl.scissor(x,y,a.n,a.n);gl.viewport(x,y,a.n,a.n);
    gl.enable(gl.DEPTH_TEST);gl.depthMask(true);gl.clear(gl.DEPTH_BUFFER_BIT);
    use(depth);v2('pixelOffset',0,0);i('shadowPass',0);v3('viewer',[0,-100,0]);
    camera(eye,[1,0,0],[0,0,-1],[0,-1,0],2.031,2.031);
    prepare(eye,[0,-1,0],[2.031,2.031],false,false,true);draw(false,false,false,lampDraws);
    gl.disable(gl.SCISSOR_TEST);gl.bindFramebuffer(fb,null);a.ids[k]=id;
  }
}
// Subpixel sampling stops accumulating as soon as the pose, lens or light state changes.
const offsets=[[0,0],[-.31,-.39],[.41,.24],[.243,-.192],[-.394,.397],[.114,.464],[-.167,.121],[.478,-.461]];
let previousPose='',stable=0,output=0,history=[],aperture=4;
function refreshHistory(){
  for(const t of history){gl.deleteFramebuffer(t.fbo);gl.deleteTexture(t.texture)}
  history=Array.from({length:2},()=>{
    const color=texture(W,H,gl.RGBA8), F=gl.createFramebuffer();
    gl.bindFramebuffer(fb,F);gl.framebufferTexture2D(fb,gl.COLOR_ATTACHMENT0,tex2,color,0);checkFB();
    return {texture:color,fbo:F,w:W,h:H};
  });
  gl.bindFramebuffer(fb,null);previousPose='';temporal.reset();
}
// Select the cheaper path from camera motion alone. Two quiet frames keep
// alternating input and simulation ticks from thrashing between resolutions.
let lastPose=null,moveHold=0,inMotion=false;
let late=0,smooth=0;
function motionBudget(next){
  late=smooth=0;
  if(lean===next)return;
  lean=next;
  discardTarget(travel);discardTarget(travelRef);travelTargets();
}
// Use presentation intervals only during sustained movement. No synchronous
// GPU queries. Require a much longer recovery before increasing the budget.
function paceMotion(ms){
  if(motionMode!=='auto'||!inMotion||document.hidden||ms<=0||ms>200){
    late=smooth=0;return;
  }
  if(!lean){
    late=ms>23?late+1:Math.max(0,late-1);
    if(late>=8)motionBudget(true);
  }else{
    smooth=ms<19?smooth+1:0;
    if(smooth>=150)motionBudget(false);
  }
}
let floorView=null,reusedPlane=false;
function cameraMoving(){
  const last=lastPose;
  lastPose={x:pos[0],y:pos[1],z:pos[2],yaw,pitch,zoom};
  if(motionMode==='fixed'||!last){moveHold=0;return false}
  const d2=(pos[0]-last.x)**2+(pos[1]-last.y)**2+(pos[2]-last.z)**2;
  // Directory jumps are fresh still views. Keep rotation continuous at ±pi.
  if(d2>2.25)moveHold=0;
  else if(d2>1e-9||Math.abs(yaw-last.yaw)+Math.abs(pitch-last.pitch)+Math.abs(zoom-last.zoom)>1e-5)moveHold=3;
  else if(moveHold)moveHold--;
  return moveHold>0;
}
function snapshot(time){
  lastPose=null;moveHold=0;
  previousPose='';
  for(let i=0;i<(low?4:8);i++)render(time);
}
// All planar receivers are below the eye. No floor fragment can sample
// above the projected horizon, plus normal distortion, smear and the
// trilinear footprint. Keep the whole image for mirrors and reusable views.
const pools=[],reflectionStats={full:0,drawn:0,submitted:0,rejected:0,
  receiverTests:0,receiverTight:0,receiverFallback:0,receiverSaved:0};
const useReceivers=gpu&&opts.get('receiver')!=='off';
const scanFloors=opts.get('receiver')==='all';
const receiverRect=new FlintReceiverRect();
// Restrict actual submitted receivers to the same world slabs tested in
// scene.frag. Only these material IDs sample the planar texture. Animated
// water and streams without packed transforms keep the original envelope.
function receiverBounds(dest,rows,dir,right,up,hw,hh,plane,wall,mirrorX,dx,dy){
  const rect=receiverRect.begin(dest.w,dest.h,pos,right,up,dir,hw,hh,dx,dy,.04);
  for(const b of draws){
    if(!b.count||b.glass)continue;
    const s=b.dst,scale=b.geometry.bound;
    if(!s||s.length<15*b.count||!(scale>0))return null;
    for(let j=0,end=15*b.count;j<end;j+=15){
      const m=s[j+12];
      if(m===13)return null;
      if(wall?m!==21:m!==6&&m!==12&&m!==18&&m!==36&&m!==37)continue;
      const x=s[j],y=s[j+1],z=s[j+2];
      // Rotation preserves sphere radii. These receivers have no vertex
      // animation. Expand the world extents to cover shader rounding.
      const r=.01+scale*Math.max(Math.abs(s[j+3]),Math.abs(s[j+4]),Math.abs(s[j+5]));
      if(wall){
        if(Math.abs(x-mirrorX)<=r+.019)rect.include(mirrorX,y,z,.019,r,r);
      }else if(Math.abs(y-plane)<=r+.264)rect.include(x,plane,z,r,.264,r);
    }
  }
  // Wall UVs are unperturbed. The floor offsets are bounded by .019
  // on each axis, plus at most .03808 of vertical smear at roughness 1.
  return wall?rect.finish(0,0,.251,rows):rect.finish(.020,.059,4.665,rows);
}
for(const {src} of batches)for(let j=0;j<src.length;j+=15){
  if(src[j+12]===13)pools.push({x:src[j],y:src[j+1],z:src[j+2],
    radius:.51*Math.hypot(src[j+3],src[j+4],src[j+5])});
}
function reflectionRows(w,h,dir,right,up,hw,hh,plane){
  if(pos[1]-plane<.32||pos[1]<1.05||up[1]<.05)return h;
  const horizon=.5-.5*dir[1]/(up[1]*hh);
  // Floor roughness is at most 1, so the highest contributing mip is
  // level 5. Allow two full filter widths plus slack for the pixel jitter.
  // A 32-texel maximum filter level plus two footprints and jitter.
  let top=(horizon+.064)*h+68;
  for(const water of pools){
    const x=water.x-pos[0],y=water.y-pos[1],z=water.z-pos[2];
    const depth=x*dir[0]+y*dir[1]+z*dir[2];
    if(depth+water.radius<=0||Math.abs(x*right[0]+z*right[2])>
      depth*hw+water.radius*Math.hypot(1,hw)+.5)continue;
    // Ripples displace the water reflection farther than the floor sheen.
    top=Math.max(top,(horizon+.36)*h+24);
  }
  return Math.max(1,Math.min(h,Math.ceil(top)));
}
function render(time){
  gpu?.startTimer();
  if(!history.length||history[0].w!==W||history[0].h!==H)refreshHistory();
  inMotion=cameraMoving();
  const target=inMotion?travel:main,mirrorTarget=inMotion?travelRef:ref;
  const w=target.w,h=target.h;
  const signature=inMotion?'travel':[...pos,yaw,pitch,zoom,day,low,summer,snow,aperture].join('/');
  stable=!inMotion&&signature===previousPose?stable+1:0;
  previousPose=signature;
  const direct=temporal.begin(stable,!inMotion&&motionMode==='fixed'&&!opts.has('copyframe'),()=>{
    // The previous exposure, projection, sampling phase and lens uniforms
    // remain in this program until the next post pass. Replay before overwriting HDR.
    gl.bindFramebuffer(fb,history[output].fbo);
    gl.disable(gl.DEPTH_TEST);gl.viewport(0,0,W,H);use(post);if(gpu)i('present',0);
    bind('previousFrame',2,history[1-output].texture);
    bind('image',0,main.color);bind('depthMap',1,main.z);
    gl.drawArrays(gl.TRIANGLES,0,3);gl.bindFramebuffer(fb,null);
  });
  const n=low?4:8;
  const [jx,jy]=offsets[stable%n];
  const dx=2*jx/W,dy=2*jy/H;
  updateLampMaps();updateRange();
  const hh=Math.tan(.501)*zoom*Math.max(1,Math.pow(1.34*H/W,.57)),hw=hh*W/H;
  const s=Math.sin(yaw),c=Math.cos(yaw),sp=Math.sin(pitch),cp=Math.cos(pitch);
  const dir=[s*cp,sp,-c*cp],up=[-s*sp,cp,c*sp],right=[c,0,s];
  streamView(pos,dir);
  const level=Math.round((pos[1]-1.6)/3.2);
  const outside=pos[2]<10.7&&pos[2]>-10.6;
  const spa=outside&&pos[2]<-.69&&pos[0]<-8.2&&pos[0]>-22.;
  const plane=outside&&level>=0?(spa?.525:.181):level*3.2;
  const wall=vanity.find(p=>Math.abs(p[1]-pos[1])<.93&&Math.abs(p[2]-pos[2])<1.43&&
    Math.abs(p[0]-pos[0])<1.86&&(p[0]-pos[0])*dir[0]>.10);
  const side=wall?Math.sign(pos[0]-wall[0]):0;
  const mirrorX=wall?wall[0]+side*.027:0;
  const flip=a=>wall?[-a[0],a[1],a[2]]:[a[0],-a[1],a[2]];
  prepare(pos,dir,[hw,hh],false,!!wall,false,inMotion,plane);
  // Keep the pool and bathroom mirrors live. On rough floors, reproject
  // a recent reflection until its camera moves too far or lighting changes.
  const old=floorView;
  const poolX=-13-pos[0],poolZ=2-pos[2];
  const water=outside&&poolX*dir[0]+poolZ*dir[2]+12>Math.hypot(poolX,poolZ)/Math.sqrt(1+hw*hw+hh*hh);
  reusedPlane=!!(inMotion&&!wall&&!water&&old&&old.plane===plane&&old.day===day&&old.summer===summer&&
    (old.source===ref||old.source===travelRef)&&
    Math.hypot(old.eye[0]-pos[0],old.eye[1]-(2*plane-pos[1]),old.eye[2]-pos[2])<1.05&&
    dir[0]*old.forward[0]-dir[1]*old.forward[1]+dir[2]*old.forward[2]>.88&&
    Math.abs(old.hw/hw-1)<.19);
  for(const dest of reusedPlane?[target]:[mirrorTarget,target]){
    const mirror=dest===mirrorTarget;
    const eye=!mirror?pos:wall?[2*mirrorX-pos[0],pos[1],pos[2]]:[pos[0],2*plane-pos[1],pos[2]];
    let topSlope=hh;
    const setCamera=()=>{
      camera(eye,mirror?flip(right):right,mirror?flip(up):up,mirror?flip(dir):dir,hw,hh);
      if(mirror)f('receiverTop',topSlope);
    };
    gl.bindFramebuffer(fb,dest.F);gl.viewport(0,0,dest.w,dest.h);gl.clear(gl.COLOR_BUFFER_BIT|gl.DEPTH_BUFFER_BIT);
    const crop=mirror&&(!wall||useReceivers)&&motionMode==='fixed'&&!opts.has('fullmirror');
    let rect=null;
    if(crop){
      const rows=wall?dest.h:reflectionRows(dest.w,dest.h,dir,right,up,hw,hh,plane);
      if(useReceivers&&(wall||scanFloors)){
        reflectionStats.receiverTests++;
        rect=receiverBounds(dest,rows,dir,right,up,hw,hh,plane,wall,mirrorX,dx,dy);
        if(!rect)reflectionStats.receiverFallback++;
      }
      const x=rect?rect.x0:0,y=rect?rect.y0:0;
      const width=rect?rect.x1-x:dest.w,height=rect?rect.y1-y:rows;
      const saved=dest.w*rows-width*height;
      if(saved>0){reflectionStats.receiverTight++;reflectionStats.receiverSaved+=saved}
      topSlope=flintReflectionLimit(y+height,dest.h,hh);
      reflectionStats.full+=dest.w*dest.h;reflectionStats.drawn+=width*height;
      gl.enable(gl.SCISSOR_TEST);gl.scissor(x,y,width,height);
    }
    const secondary=mirror&&gpu&&spatial&&opts.get('reflectionCull')!=='off';
    if(secondary){
      const clip=wall?[side,0,0,-mirrorX*side]:[0,1,0,-plane];
      packed.setView(eye,flip(right),flip(up),flip(dir),hw,hh,topSlope,clip,
        Math.max(Math.abs(dx)*hw,Math.abs(dy)*hh)+.002,rect);
      for(const b of draws)if(b.count&&!b.glass){
        const n=packed.retainedView(b,b.geometry.bound,b.motionPadding,Math.ceil(24000/b.ni),6);
        reflectionStats.submitted+=n*b.ni/3;
        reflectionStats.rejected+=(b.count-n)*b.ni/3;
      }
    }
    const simple=low||mirror||inMotion;
    const culled=highCountryMesh.meshlets?.[+simple].cull(+mirror,eye,
      mirror?flip(right):right,mirror?flip(up):up,mirror?flip(dir):dir,[hw,hh],2,17000);
    drawRange(setCamera,simple,culled,!mirror&&visibilityIDs&&opts.has('foldDepth'));
    // Seed reflection depth with the hotel shell. Positive depth bias
    // preserves the original LESS ordering even for coplanar details.
    if(mirror&&!inMotion&&!opts.has('nomask')){
      gl.colorMask(false,false,false,false);
      gl.enable(gl.POLYGON_OFFSET_FILL);gl.polygonOffset(0,2);
      use(mirrorDepth);i('skipClip',!spatial);setCamera();v2('pixelOffset',dx,dy);v3('viewer',pos);
      i('shadowPass',0);i('mirrorPass',1);v2('vanityPlane',mirrorX,side);f('plane',plane);
      draw(false,true,true,draws,false,secondary);
      gl.disable(gl.POLYGON_OFFSET_FILL);gl.colorMask(true,true,true,true);
    }
    const visible=!mirror&&visibilityIDs;
    if(visible){
      gpu.beginVisibility(dest);
      gl.depthFunc(gl.LEQUAL);
      use(gpu.programs.coverage);i('skipClip',!spatial);setCamera();v2('pixelOffset',dx,dy);v3('viewer',pos);i('shadowPass',0);
      if(occlusion){
        // Preserve the original order including equal-depth ties. Only
        // the immutable prefix contributes to this frame's depth test.
        draw(false,true,false,occlusion.seed);
        occlusion.filter(dest,eye,right,up,dir,hw,hh,dx,dy,.046,169);
        draw(false,true,false,occlusion.rest);
      }else draw(false,true);
      gl.bindFramebuffer(fb,dest.F);
    }else if(!mirror&&!tileOpaque&&!opts.has('singlepass')){
      gl.colorMask(false,false,false,false);
      use(depth);i('skipClip',!spatial);setCamera();v2('pixelOffset',dx,dy);v3('viewer',pos);i('shadowPass',0);draw(false,true);
      gl.colorMask(true,true,true,true);gl.depthFunc(gl.LEQUAL);
    }
    use(stage);i('skipClip',!spatial);setCamera();v2('pixelOffset',dx,dy);v3('viewer',pos);v3('grade',grade);i('compact',low||inMotion);
    v2('vanityPlane',mirrorX,side);f('time',time);f('plane',plane);f('day',day);i('clay',opts.has('clay'));i('mirrorPass',mirror);v2('screen',w,h);
    bind('grainMap',0,grain);bind('lights',1,emitters);bind('clusters',2,grid,gl.TEXTURE_3D);
    i('summer',summer);bind('leafMap',10,leafMap);bind('rugMap',11,rugMap);bind('printMap',13,printMap);
    bind('lampDepth',12,atlasLights.map);
    gl.uniform4iv(loc('lampIds'),atlasLights.ids);
    bind('indirectMap',9,bounced,gl.TEXTURE_3D);bind('windows',14,windows,gl.TEXTURE_3D);
    bind('materials',8,materials,gl.TEXTURE_2D_ARRAY);bind('decor',15,decor,gl.TEXTURE_2D_ARRAY);
    bind('density',7,density,gl.TEXTURE_3D);bind('rangeProbe',3,probe,cube);bind('sunDepth',4,shadowMap);bind('signs',5,signs);bind('mirrored',6,mirror?grain:reusedPlane?old.source.color:mirrorTarget.color);
    i('reuseFloor',reusedPlane);
    if(reusedPlane){
      v3('priorEye',old.eye);v3('priorRight',old.right);v3('priorUp',old.up);v3('priorForward',old.forward);
    }
    if(visible||(!mirror&&tileOpaque)){
      const p=tileOpaque?gpu.programs.opaque:gpu.programs.visible;
      p.values.set(stage.values);p.bindings=stage.bindings;p.currentGroup=null;p.epoch=0;
      if(splitOpaque){
        const q=gpu.programs.opaqueWinner;
        q.values.set(p.values);q.bindings=p.bindings;q.currentGroup=null;q.epoch=0;
      }
      draw(false,false,false,draws,true);
      use(stage);
    }else draw(false,false,false,draws,false,secondary);
    gl.depthFunc(gl.LESS);
    if(crop)gl.disable(gl.SCISSOR_TEST);
    if(mirror){
      floorView=wall?null:{source:dest,plane,day,summer,eye,hw,forward:flip(dir),
        right:flip(right).map(x=>x/hw),up:flip(up).map(x=>x/hh)};
    }else{
      gl.enable(gl.BLEND);gl.blendFuncSeparate(gl.SRC_ALPHA,gl.ONE_MINUS_SRC_ALPHA,gl.ZERO,gl.ONE);gl.depthMask(false);
      // Keep translucent glass in front of the water details. All Gaussians test mesh depth.
      if(!opts.has('nosplats')&&level===0&&Math.abs(pos[2]-4.12)<15&&pos[0]<10){
        residuals.draw(pos,dir,hw,hh,time,.18+.82*day,program=>{
          use(program);setCamera();v2('pixelOffset',dx,dy);f('nearZ',.046);f('farZ',169);
        });
        use(stage);
      }else residuals.lastCount=0;
      draw(true);
      use(weather);setCamera();f('time',time);f('pixels',h*.5);f('snow',snow);
      if(!summer)gl.drawArrays(gl.POINTS,0,snow?(low?11200:16800):270);
      gl.depthMask(true);gl.disable(gl.BLEND);
    }
    gl.bindFramebuffer(fb,null);gl.bindTexture(tex2,dest.color);gl.generateMipmap(tex2);
  }
  output=1-output;
  gl.bindFramebuffer(fb,direct?null:history[output].fbo);
  gl.disable(gl.DEPTH_TEST);gl.viewport(0,0,w,h);use(post);if(gpu)i('present',direct);i('moving',inMotion);
  bind('previousFrame',2,history[1-output].texture);
  f('aperture',aperture);f('samples',Math.min(stable,n-1));f('phase',stable%n);
  bind('image',0,target.color);bind('depthMap',1,target.z);
  v2('lens',hw,hh);v2('screen',w,h);f('exposure',.939-.051*day);i('bloom',!opts.has('nobloom'));i('compact',low||inMotion);
  gl.drawArrays(gl.TRIANGLES,0,3);
  if(direct){gpu?.finish();return}
  gl.bindFramebuffer(gl.DRAW_FRAMEBUFFER,null);
  gl.blitFramebuffer(0,0,w,h,0,0,W,H,gl.COLOR_BUFFER_BIT,inMotion?gl.LINEAR:gl.NEAREST);
  gl.bindFramebuffer(gl.READ_FRAMEBUFFER,null);gpu?.finish();
}
