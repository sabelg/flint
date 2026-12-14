// Shaders, FBO pipeline, PLATEAU loader and cinematic cameras from Flint gallery 54601db.
import * as T from "three";
import { configureOrbit } from "./navigation.js";
export async function openPlateau({ canvas, asset, el, ticket, job, report }) {
  const gl = canvas.getContext("webgl2", {
    antialias: true,
    alpha: false,
    powerPreference: "high-performance",
  });
  if (!gl) throw Error("Esta escena requiere WebGL 2");
  document.querySelector("footer").innerHTML =
    `<button id="playBtn">Recorrido</button><input id="time" type="range" min="0" max="26" step=".01" value=".4" aria-label="Tiempo del recorrido"><span id="timeVal"></span><button id="btn4k">PNG 4K</button><button id="btnCancelOff" style="display:none">Cancelar</button><span id="offStat"></span><small id="stat"></small><small id="fps"></small>`;
  el("full").onclick = () =>
    document.fullscreenElement
      ? document.exitFullscreen()
      : document.documentElement.requestFullscreen();
  el("backend").textContent = "WebGL2";
  el("label").textContent = "Yokohama · PLATEAU LOD3 · MLIT / Poly Haven";
  const extFloat =
    gl.getExtension("EXT_color_buffer_float") ||
    gl.getExtension("EXT_color_buffer_half_float");
  const extAniso = gl.getExtension("EXT_texture_filter_anisotropic");
  const maxAniso = extAniso
    ? Math.min(8, gl.getParameter(extAniso.MAX_TEXTURE_MAX_ANISOTROPY_EXT))
    : 1;
  let useHdr = !!extFloat;

  function compile(type, src) {
    const s = gl.createShader(type);
    gl.shaderSource(s, src);
    gl.compileShader(s);
    if (!gl.getShaderParameter(s, gl.COMPILE_STATUS))
      throw new Error(gl.getShaderInfoLog(s));
    return s;
  }
  function link(vs, fs) {
    const p = gl.createProgram();
    gl.attachShader(p, compile(gl.VERTEX_SHADER, vs));
    gl.attachShader(p, compile(gl.FRAGMENT_SHADER, fs));
    gl.linkProgram(p);
    if (!gl.getProgramParameter(p, gl.LINK_STATUS))
      throw new Error(gl.getProgramInfoLog(p));
    return p;
  }

  // 1. Real CC0 Equirectangular Sunset Sky Dome Shader (Poly Haven 'The Sky Is On Fire')
  const FULL_VS = `#version 300 es
out vec2 vUv;
void main(){
  vec2 p=vec2((gl_VertexID<<1)&2,gl_VertexID&2);
  vUv=p;gl_Position=vec4(p*2.0-1.0,0.9999,1.0);
}`;
  const SKY_FS = `#version 300 es
precision highp float;
in vec2 vUv; out vec4 fragColor;
uniform sampler2D uSkyTex;
uniform vec3 uFwd,uRight,uUp;
uniform float uTanHalf,uAspect,uMood,uFlipY,uHasSky;
const float PI=3.14159265;
vec3 sampleSky(vec3 rd){
  float rawY=rd.y;
  float y=max(0.0,rd.y);
  // Orient real photographic Poly Haven cumulus cloud burst right behind Landmark Tower & Cosmo Clock!
  float az=atan(rd.z,rd.x)+3.05;
  float u=fract(az/(2.0*PI));
  float elev=asin(clamp(y,0.0,1.0))/(0.5*PI);
  float v=clamp(1.0-pow(elev,0.86),0.008,0.992);
  vec3 c;
  if(uHasSky>0.5){
    // Pure photographic twilight sky (zero procedural cloud smearing!)
    c=pow(texture(uSkyTex,vec2(u,v)).rgb,vec3(2.2));
    c=mix(c*vec3(1.06,1.02,1.08),c*vec3(0.32,0.40,0.68),uMood);
    float hor=exp(-y*12.5);
    c+=mix(vec3(0.42,0.18,0.06),vec3(0.14,0.06,0.08),uMood)*hor;
  } else {
    c=mix(vec3(0.75,0.34,0.18),vec3(0.08,0.14,0.28),smoothstep(0.0,0.5,y));
  }
  if(rawY<0.0){
    vec3 deepSea=mix(vec3(0.012,0.019,0.032),vec3(0.006,0.010,0.022),uMood);
    c=mix(c*0.50,deepSea,smoothstep(0.0,-0.10,rawY));
  }
  return c;
}
void main(){
  vec2 ndc=vUv*2.0-1.0;
  vec3 rd=normalize(uFwd+uRight*(ndc.x*uTanHalf*uAspect)+uUp*(ndc.y*uTanHalf));
  if(uFlipY>0.5) rd.y=abs(rd.y);
  fragColor=vec4(sampleSky(rd),1.0);
}`;

  // 2. Real MLIT PLATEAU 2024 LOD3 Photogrammetric Twilight Relighting Shader!
  const PLATEAU_VS = `#version 300 es
layout(location=0) in vec3 aPos;
layout(location=1) in vec3 aNrm;
layout(location=2) in vec2 aUv;
uniform mat4 uVP;
out vec3 vPos,vNrm; out vec2 vUv;
void main(){
  vPos=aPos; vNrm=aNrm; vUv=aUv;
  gl_Position=uVP*vec4(aPos,1.0);
}`;
  const PLATEAU_FS = `#version 300 es
precision highp float;
in vec3 vPos,vNrm; in vec2 vUv;
out vec4 fragColor;
uniform sampler2D uAlbedoTex,uSkyTex;
uniform vec3 uEye,uBaseColor;
uniform float uTime,uMood,uClipSign,uHasTex,uHasSky;
const float PI=3.14159265;
float hash21(vec2 p){p=fract(p*vec2(127.1,311.7));p+=dot(p,p+34.5);return fract(p.x*p.y);}
vec3 sampleSkyDir(vec3 rd){
  if(uHasSky<0.5) return vec3(0.32,0.36,0.48);
  float az=atan(rd.z,rd.x)+3.05;
  float u=fract(az/(2.0*PI));
  float v=clamp(1.0-pow(asin(clamp(max(0.0,rd.y),0.0,1.0))/(0.5*PI),0.86),0.02,0.98);
  return pow(texture(uSkyTex,vec2(u,v)).rgb,vec3(2.2));
}
void main(){
  if(uClipSign>0.5 && vPos.y<0.2) discard;
  // Replace low-poly PLATEAU Red Brick boxes cleanly with our high-detail arched masonry hero Red Brick Warehouses!
  if(vPos.x>490.0 && vPos.x<685.0 && vPos.z>220.0 && vPos.z<380.0 && vPos.y<24.0) discard;
  vec3 N=normalize(vNrm);
  vec3 V=normalize(uEye-vPos);
  // Real photogrammetric daytime PLATEAU facade albedo (linearized)
  vec3 alb=uHasTex>0.5?pow(texture(uAlbedoTex,vUv).rgb,vec3(2.2)):pow(uBaseColor,vec3(2.2));
  float lum=dot(alb,vec3(0.299,0.587,0.114));
  float isWall=step(abs(N.y),0.48);

  // Twilight directional sunset rim light from WNW behind Minato Mirai!
  vec3 sunDir=normalize(vec3(-0.88,0.11,-0.46));
  float ndl=max(0.0,dot(N,sunDir));
  float fres=pow(1.0-max(0.0,dot(N,V)),3.5);
  vec3 R=reflect(-V,N);
  vec3 envRefl=sampleSkyDir(vec3(R.x,max(0.04,R.y),R.z));

  // Detect architectural glass vs concrete directly from real PLATEAU facade texture!
  float glassMask=clamp((0.44-lum)*2.6,0.0,1.0)*isWall;
  // Crisp cool twilight steel-blue skyscraper shading (matches X video's dark metallic towers!)
  vec3 duskAmb=mix(vec3(0.048,0.072,0.138),vec3(0.022,0.036,0.088),uMood);
  vec3 sunRim=mix(vec3(0.62,0.28,0.18),vec3(0.24,0.12,0.16),uMood)*ndl;
  vec3 col=alb*(duskAmb+sunRim*0.36);
  // Real curtain-wall reflection of cool twilight blue sky & warm sunset rims!
  col+=envRefl*(fres*(0.24+0.46*glassMask)+0.05*glassMask)*mix(1.0,0.55,uMood);

  // Photorealistic FINE interior office window illumination (3.4m Japanese floor height, sparse & crisp!)
  if(isWall>0.5 && vPos.y>4.8){
    float horiz=abs(N.x)>abs(N.z)?vPos.z:vPos.x;
    vec2 cell=vec2(floor(horiz/2.2), floor(vPos.y/3.4));
    vec2 f=vec2(fract(horiz/2.2), fract(vPos.y/3.4));
    float pane=step(0.18,f.x)*step(f.x,0.82)*step(0.30,f.y)*step(f.y,0.76);
    float bHash=hash21(floor(vPos.xz*0.025));
    float floorStrip=step(0.58,hash21(vec2(cell.y,bHash*41.0)));
    float suite=step(mix(0.68,0.56,uMood),hash21(vec2(floor(cell.x*0.28),cell.y)+bHash*13.7));
    float single=step(mix(0.86,0.78,uMood),hash21(cell+bHash*19.3));
    float texWin=uHasTex>0.5?smoothstep(0.56,0.12,lum):0.85;
    float lit=clamp(floorStrip*suite*0.85+single,0.0,1.0)*pane*texWin;
    float hTemp=hash21(vec2(floor(cell.x*0.3),cell.y)*2.1+vec2(7.3,19.1));
    vec3 wWarm=vec3(1.85,1.15,0.56);
    vec3 wCool=vec3(0.85,1.22,1.68);
    vec3 winCol=mix(wWarm,wCool,step(0.55,hTemp))*(0.45+0.85*hash21(cell*3.1));
    col+=winCol*lit*0.88;
  }

  // Yokohama Red Brick Warehouses: localized deep ruby-red architectural wall uplights ONLY (roofs stay dark charcoal!)
  float dRedBrick=length(vPos.xz-vec2(550.0,260.0));
  if(dRedBrick<135.0 && vPos.y<13.5 && isWall>0.5){
    float bay=0.40+0.60*pow(sin((vPos.x+vPos.z)*0.32),2.0);
    float rbMask=smoothstep(135.0,45.0,dRedBrick)*exp(-max(0.0,vPos.y-1.0)*0.22)*bay;
    col+=vec3(1.65,0.10,0.06)*rbMask*1.10;
  }
  // Subtle warm waterfront promenade uplight on lower vertical walls only
  float dShore=smoothstep(14.0,1.5,vPos.y);
  col+=vec3(0.18,0.08,0.04)*dShore*isWall*0.48;

  // Landmark Tower subtle cool-silver summit sheen
  float dLandmark=length(vPos.xz-vec2(-463.0,55.0));
  if(dLandmark<65.0 && vPos.y>260.0){
    col+=vec3(0.32,0.44,0.68)*smoothstep(260.0,296.0,vPos.y)*0.16;
  }
  // InterContinental Yokohama Grand Sail Hotel metallic blue-silver sheen + fine horizontal curved ribs!
  float dSail=length(vPos.xz-vec2(73.0,-288.0));
  if(dSail<95.0 && vPos.y>14.0){
    float rib=smoothstep(0.68,0.95,sin(vPos.y*1.55))*isWall;
    col=col*0.82 + vec3(0.18,0.28,0.46)*fres*0.48 + vec3(0.52,0.56,0.68)*rib*0.24;
  }

  // Subtle cool-blue twilight atmospheric depth (NO pink fog wash!)
  float dist=length(uEye-vPos);
  float haze=clamp((dist-900.0)/2800.0,0.0,0.34);
  vec3 hazeCol=mix(vec3(0.14,0.16,0.26),vec3(0.05,0.07,0.14),uMood);
  col=mix(col,hazeCol,haze);
  fragColor=vec4(col,1.0);
}`;

  // 3. Hero Waterfront Elements Shader (Delicate Cosmo Clock 21, Excursion Yachts, Beacons, Pier Lights)
  const HERO_VS = `#version 300 es
layout(location=0) in vec3 aPos;
layout(location=1) in vec3 aNrm;
layout(location=2) in vec2 aUv;
layout(location=3) in float aKind;
uniform mat4 uVP;
out vec3 vPos,vNrm; out vec2 vUv; out float vKind;
void main(){
  vPos=aPos; vNrm=aNrm; vUv=aUv; vKind=aKind;
  gl_Position=uVP*vec4(aPos,1.0);
}`;
  const HERO_FS = `#version 300 es
precision highp float;
in vec3 vPos,vNrm; in vec2 vUv; in float vKind;
out vec4 fragColor;
uniform sampler2D uBrickTex,uSkyTex;
uniform vec3 uEye;
uniform float uTime,uMood,uClipSign,uHasBrick,uHasSky;
const float PI=3.14159265;
vec3 sampleHeroSky(vec3 rd){
  if(uHasSky<0.5) return vec3(0.26,0.32,0.46);
  float az=atan(rd.z,rd.x)+3.05;
  float u=fract(az/(2.0*PI));
  float v=clamp(1.0-pow(asin(clamp(max(0.0,rd.y),0.0,1.0))/(0.5*PI),0.86),0.02,0.98);
  return pow(texture(uSkyTex,vec2(u,v)).rgb,vec3(2.2));
}
void main(){
  if(uClipSign>0.5 && vPos.y<0.0) discard;
  vec3 N=normalize(vNrm);
  vec3 V=normalize(uEye-vPos);
  vec3 sunDir=normalize(vec3(-0.88,0.11,-0.46));
  float ndl=max(0.0,dot(N,sunDir));
  float fres=pow(1.0-max(0.0,dot(N,V)),3.2);
  vec3 R=reflect(-V,N);
  vec3 skyR=sampleHeroSky(vec3(R.x,max(0.04,R.y),R.z));
  vec3 col=vec3(0.0);

  if(vKind<0.5){
    // Cosmo Clock 21 ultra-delicate double Warren truss with iconic ruby-magenta twilight neon glow!
    vec3 rel=vPos-vec3(18.2,62.5,-22.2);
    float rad=length(rel);
    float ang=atan(rel.y,rel.x*0.90-rel.z*0.43);
    float wave=0.5+0.5*sin(ang*3.0-uTime*0.85+rad*0.04);
    vec3 rimSteel=vec3(0.55,0.48,0.58)*(0.45+0.55*ndl);
    vec3 ruby=mix(vec3(2.85,0.20,0.48),vec3(2.25,0.34,0.72),wave);
    vec3 warmCore=vec3(2.90,0.38,0.22);
    float coreMask=smoothstep(44.0,8.0,rad);
    float rimMask=smoothstep(43.0,50.5,rad);
    col=rimSteel+mix(ruby,warmCore,coreMask*0.72)*(0.68+0.92*coreMask+0.62*rimMask);
  } else if(vKind<1.5){
    // Harbor cruiser glossy white painted hull & deckhouse reflecting real twilight sky!
    vec3 base=vec3(0.14,0.19,0.28)*(0.45+0.55*ndl)+skyR*(0.20+0.48*fres);
    // Warm golden pier reflection bounce on lower hull
    col=base+vec3(0.14,0.06,0.03)*exp(-max(0.0,vPos.y)*0.55);
  } else if(vKind<2.5){
    // Dark navy waterline hull / tinted panoramic bridge glass / charcoal slate roofs / cast iron
    col=vec3(0.015,0.024,0.042)*(0.5+0.5*ndl)+skyR*(0.12+0.42*fres);
  } else if(vKind<3.5){
    // Warm glowing amber yacht passenger saloons, roof dormers & vintage Meiji gas lamps!
    col=vec3(2.45,1.42,0.56);
  } else if(vKind<4.5){
    // Blinking red rooftop aviation beacons & port navigation lights
    float blink=0.52+0.48*sin(uTime*3.4+vPos.x*0.09);
    col=vec3(3.10,0.16,0.10)*blink;
  } else if(vKind<5.5){
    // Deep ruby-crimson Red Brick ground uplight sconces
    col=vec3(2.45,0.16,0.08);
  } else if(vKind<6.5){
    // Subtle realistic dark twilight asphalt & faint warm avenue streetlights
    vec2 rg=abs(fract(vPos.xz/68.0)-0.5);
    float road=1.0-smoothstep(0.03,0.075,min(rg.x,rg.y));
    vec2 lampCell=fract(vPos.xz/22.0)-0.5;
    float lamp=smoothstep(0.11,0.03,length(lampCell))*road;
    col=vec3(0.014,0.018,0.030)+vec3(0.022,0.018,0.016)*road+vec3(0.68,0.38,0.16)*lamp*0.36;
  } else if(vKind<7.5){
    // Historic Yokohama Red Brick Warehouse masonry (high-res arched brick texture + ruby uplight + warm cafe glow!)
    vec3 tex=uHasBrick>0.5?pow(texture(uBrickTex,vUv).rgb,vec3(2.2)):vec3(0.18,0.05,0.04);
    float lum=dot(tex,vec3(0.299,0.587,0.114));
    // Detect lit arched cafe/gallery windows inside hero_brick.webp (bright warm pixels emit HDR light!)
    float winEmit=smoothstep(0.24,0.55,lum);
    // Scalloped deep ruby-crimson architectural floodlights climbing from the ground plinth!
    float scallop=0.35+0.65*pow(sin((vPos.x+vPos.z)*0.34),2.0);
    float uplight=exp(-max(0.0,vPos.y-1.8)*0.24)*scallop;
    vec3 brickLit=tex*(vec3(0.14,0.13,0.18)+vec3(0.55,0.22,0.14)*ndl+vec3(3.40,0.38,0.18)*uplight);
    col=mix(brickLit,tex*2.45,winEmit*0.88);
  } else if(vKind<8.5){
    // Dark twilight waterfront foliage tree crowns catching warm golden Meiji lamp uplight from below!
    float under=smoothstep(9.5,2.0,vPos.y)*(0.5+0.5*max(0.0,-N.y));
    col=vec3(0.016,0.032,0.028)*(0.5+0.5*ndl)+vec3(0.28,0.14,0.05)*under+skyR*fres*0.14;
  } else {
    // Crisp yacht stainless-steel safety railings & green marine starboard nav beacons
    col=vPos.y>5.0?vec3(0.35,2.40,0.85):vec3(0.32,0.38,0.48)*(0.6+0.4*ndl)+skyR*fres*0.35;
  }
  fragColor=vec4(col,1.0);
}`;

  // 4. Moody Dark-Slate Glossy Planar-Reflected Yokohama Bay Water Shader!
  const WATER_VS = `#version 300 es
layout(location=0) in vec3 aPos;
uniform mat4 uVP;
out vec3 vPos; out vec4 vClip;
void main(){
  vPos=aPos; vClip=uVP*vec4(aPos,1.0); gl_Position=vClip;
}`;
  const WATER_FS = `#version 300 es
precision highp float;
in vec3 vPos; in vec4 vClip;
out vec4 fragColor;
uniform sampler2D uReflTex;
uniform vec3 uEye;
uniform float uTime,uMood;
float hash21(vec2 p){p=fract(p*vec2(127.1,311.7));p+=dot(p,p+34.5);return fract(p.x*p.y);}
float vnoise(vec2 p){
  vec2 i=floor(p),f=fract(p);f=f*f*(3.0-2.0*f);
  return mix(mix(hash21(i),hash21(i+vec2(1,0)),f.x),mix(hash21(i+vec2(0,1)),hash21(i+vec2(1,1)),f.x),f.y);
}
void main(){
  vec2 scr=(vClip.xy/vClip.w)*0.5+0.5;
  vec2 uv=vec2(scr.x,1.0-scr.y);
  float dist=length(uEye-vPos);
  // Crisp anisotropic elongated horizontal harbor swells (authentic dark gunmetal-slate harbor!)
  vec2 wp=vPos.xz;
  vec2 wRot=vec2(wp.x*0.37-wp.y*0.93, wp.x*0.93+wp.y*0.37);
  float s1=vnoise(wRot*vec2(0.022,0.165)+vec2(uTime*0.16,-uTime*0.32))-0.5;
  float s2=vnoise(wRot*vec2(0.060,0.380)+vec2(-uTime*0.26,uTime*0.48))-0.5;
  float s3=vnoise(wRot*vec2(0.145,0.820)+vec2(uTime*0.38,uTime*0.68))-0.5;
  float wavePitch=s1*0.54+s2*0.32+s3*0.14;
  float waveRoll=(vnoise(wRot*vec2(0.042,0.190)+vec2(uTime*0.22,uTime*0.20))-0.5)*0.65+s2*0.35;
  float atten=clamp(260.0/(dist+65.0),0.16,1.15);
  vec2 rUv=clamp(uv+vec2(waveRoll*0.005,wavePitch*0.024)*atten,vec2(0.002),vec2(0.998));

  // Soft 7-tap vertical reflection stretch
  vec3 refl=
    texture(uReflTex,rUv).rgb*0.28+
    texture(uReflTex,clamp(rUv+vec2(0.0,0.007),0.002,0.998)).rgb*0.18+
    texture(uReflTex,clamp(rUv-vec2(0.0,0.007),0.002,0.998)).rgb*0.17+
    texture(uReflTex,clamp(rUv+vec2(0.0,0.017),0.002,0.998)).rgb*0.11+
    texture(uReflTex,clamp(rUv-vec2(0.0,0.016),0.002,0.998)).rgb*0.10+
    texture(uReflTex,clamp(rUv+vec2(0.0,0.032),0.002,0.998)).rgb*0.08+
    texture(uReflTex,clamp(rUv-vec2(0.0,0.030),0.002,0.998)).rgb*0.08;

  vec3 V=normalize(uEye-vPos);
  vec3 N=normalize(vec3(waveRoll*0.10*atten,1.0,wavePitch*0.28*atten));
  // Realistic dark harbor trough/crest shading
  float trough=0.72+0.42*smoothstep(-0.26,0.26,wavePitch);
  float fres=0.12+0.78*pow(1.0-max(0.0,dot(N,V)),3.8);
  vec3 deepHarbor=mix(vec3(0.012,0.022,0.036),vec3(0.006,0.011,0.022),uMood);
  // Subtle contact AO darkening around moored cruiser hulls & pier seawalls so boats sit physically IN the water!
  float boatAo=1.0-0.45*exp(-length(wp-vec2(752.0,326.0))*0.06)-0.45*exp(-length(wp-vec2(705.0,308.0))*0.06)-0.38*exp(-length(wp-vec2(664.0,294.0))*0.07);
  vec3 col=mix(deepHarbor,refl*0.58*trough*clamp(boatAo,0.45,1.0),fres);

  // Subtle warm sunset crest sheen
  vec3 sunDir=normalize(vec3(-0.88,0.08,-0.46));
  vec3 H=normalize(sunDir+V);
  float spec=pow(max(0.0,dot(N,H)),140.0)*0.22;
  col+=mix(vec3(1.05,0.48,0.24),vec3(0.65,0.24,0.18),uMood)*spec;
  // Seamless melt into cool twilight horizon
  float horFade=smoothstep(1550.0,3200.0,dist);
  vec3 horTint=mix(vec3(0.11,0.14,0.22),vec3(0.04,0.06,0.13),uMood);
  col=mix(col,horTint,horFade*0.88);
  fragColor=vec4(col,1.0);
}`;

  // 5. Dual-Ring HDR Bloom + Subtle Water-Skim Motion Streaks + Filmic ACES Tonemap
  const POST_FS = `#version 300 es
precision highp float;
in vec2 vUv; out vec4 fragColor;
uniform sampler2D uSceneTex;
uniform vec2 uTexel;
uniform float uExposure,uSkimBlur,uHdrMode;
vec3 aces(vec3 x){return clamp((x*(2.51*x+0.03))/(x*(2.43*x+0.59)+0.14),0.0,1.0);}
void main(){
  vec3 col=texture(uSceneTex,vUv).rgb;
  if(uSkimBlur>0.001 && vUv.y<0.36){
    float fg=smoothstep(0.36,0.02,vUv.y)*uSkimBlur;
    vec2 dir=(vUv-vec2(0.5,0.50))*fg;
    vec3 acc=col;
    for(int i=1;i<=4;i++) acc+=texture(uSceneTex,clamp(vUv+dir*(float(i)*0.20),0.002,0.998)).rgb;
    col=acc*0.20;
  }
  vec3 bloom=vec3(0.0);
  float lo=mix(0.74,1.05,uHdrMode), hi=mix(1.00,2.40,uHdrMode);
  float r1=3.0,r2=7.5,r3=14.0;
  vec2 offs[12]=vec2[12](
    vec2(r1,0),vec2(-r1,0),vec2(0,r1),vec2(0,-r1),
    vec2(r2,r2),vec2(-r2,r2),vec2(r2,-r2),vec2(-r2,-r2),
    vec2(r3,0),vec2(-r3,0),vec2(0,r3),vec2(0,-r3)
  );
  for(int i=0;i<12;i++){
    vec3 s=texture(uSceneTex,clamp(vUv+offs[i]*uTexel,0.002,0.998)).rgb;
    float l=max(s.r,max(s.g,s.b));
    float w=(i<4)?1.2:((i<8)?0.85:0.55);
    bloom+=s*smoothstep(lo,hi,l)*w;
  }
  col+=bloom*(mix(0.24,0.20,uHdrMode)/10.4);
  col=aces(col*uExposure);
  col=mix(col,col*col*(3.0-2.0*col),0.14);
  vec2 d=vUv-0.5;
  col*=1.0-dot(d,d)*0.26;
  fragColor=vec4(pow(max(col,vec3(0.0)),vec3(1.0/2.2)),1.0);
}`;
  // 6. Linear HDR Subpixel / Temporal Shutter Accumulation Shader (Offline 4K 8xSSAA & 1080p Motion Blur!)
  const ACCUM_FS = `#version 300 es
precision highp float;
in vec2 vUv; out vec4 fragColor;
uniform sampler2D uSrcTex;
uniform float uWeight;
void main(){
  fragColor=vec4(texture(uSrcTex,vUv).rgb*uWeight,1.0);
}`;

  const skyProg = link(FULL_VS, SKY_FS);
  const plateauProg = link(PLATEAU_VS, PLATEAU_FS);
  const heroProg = link(HERO_VS, HERO_FS);
  const waterProg = link(WATER_VS, WATER_FS);
  const postProg = link(FULL_VS, POST_FS);
  const accumProg = link(FULL_VS, ACCUM_FS);

  // High-Detail Hero Waterfront VAO (loaded from hero_props.bin: Red Brick arches, curved cruisers, trees, Meiji lamps & 60-gondola Cosmo Clock 21!)
  const heroVao = gl.createVertexArray();
  gl.bindVertexArray(heroVao);
  const heroVbo = gl.createBuffer();
  gl.bindBuffer(gl.ARRAY_BUFFER, heroVbo);
  gl.enableVertexAttribArray(0);
  gl.vertexAttribPointer(0, 3, gl.FLOAT, false, 36, 0);
  gl.enableVertexAttribArray(1);
  gl.vertexAttribPointer(1, 3, gl.FLOAT, false, 36, 12);
  gl.enableVertexAttribArray(2);
  gl.vertexAttribPointer(2, 2, gl.FLOAT, false, 36, 24);
  gl.enableVertexAttribArray(3);
  gl.vertexAttribPointer(3, 1, gl.FLOAT, false, 36, 32);
  let heroVertCount = 0;

  // Wide Yokohama Bay water plane at Y = 0
  const waterVao = gl.createVertexArray();
  gl.bindVertexArray(waterVao);
  const waterVbo = gl.createBuffer();
  gl.bindBuffer(gl.ARRAY_BUFFER, waterVbo);
  gl.bufferData(
    gl.ARRAY_BUFFER,
    new Float32Array([
      -3200, 0, 2800, 3200, 0, 2800, 3200, 0, -2800, -3200, 0, 2800, 3200, 0,
      -2800, -3200, 0, -2800,
    ]),
    gl.STATIC_DRAW,
  );
  gl.enableVertexAttribArray(0);
  gl.vertexAttribPointer(0, 3, gl.FLOAT, false, 12, 0);
  const emptyVao = gl.createVertexArray();

  // White 1x1 dummy texture & Sky texture loader
  function makeSolidTex(r, g, b) {
    const t = gl.createTexture();
    gl.bindTexture(gl.TEXTURE_2D, t);
    gl.texImage2D(
      gl.TEXTURE_2D,
      0,
      gl.RGBA,
      1,
      1,
      0,
      gl.RGBA,
      gl.UNSIGNED_BYTE,
      new Uint8Array([r, g, b, 255]),
    );
    return t;
  }
  const dummyTex = makeSolidTex(180, 185, 195);
  let skyTex = dummyTex,
    hasSky = false,
    brickTex = dummyTex,
    hasBrick = false;
  const texCache = new Map();

  function loadGlTex(url, isSky, repeat = false) {
    if (texCache.has(url)) return texCache.get(url);
    const p = asset(url)
      .then((r) => r.blob())
      .then((b) => createImageBitmap(b, { imageOrientation: "none" }))
      .then((bmp) => {
        const t = gl.createTexture();
        gl.bindTexture(gl.TEXTURE_2D, t);
        gl.texImage2D(
          gl.TEXTURE_2D,
          0,
          gl.RGBA,
          gl.RGBA,
          gl.UNSIGNED_BYTE,
          bmp,
        );
        gl.generateMipmap(gl.TEXTURE_2D);
        gl.texParameteri(
          gl.TEXTURE_2D,
          gl.TEXTURE_MIN_FILTER,
          isSky ? gl.LINEAR : gl.LINEAR_MIPMAP_LINEAR,
        );
        gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.LINEAR);
        gl.texParameteri(
          gl.TEXTURE_2D,
          gl.TEXTURE_WRAP_S,
          isSky || repeat ? gl.REPEAT : gl.CLAMP_TO_EDGE,
        );
        gl.texParameteri(
          gl.TEXTURE_2D,
          gl.TEXTURE_WRAP_T,
          repeat ? gl.REPEAT : gl.CLAMP_TO_EDGE,
        );
        if (!isSky && extAniso)
          gl.texParameterf(
            gl.TEXTURE_2D,
            extAniso.TEXTURE_MAX_ANISOTROPY_EXT,
            maxAniso,
          );
        bmp.close();
        return t;
      });
    texCache.set(url, p);
    return p;
  }

  // Progressive Real MLIT PLATEAU 2024 LOD3 Streaming Loader!
  const plateauChunks = [];
  let totalExpected = 0,
    loadedChunks = 0,
    loadedTris = 0;
  const statEl = document.getElementById("stat");

  const baseDir = "";
  const assetsReady = asset("manifest.json")
    .then((r) => r.json())
    .then(async (m) => {
      const extras = [];
      if (m.sky) {
        extras.push(
          loadGlTex(baseDir + m.sky, true).then((t) => {
            if (t !== dummyTex) {
              skyTex = t;
              hasSky = true;
            }
          }),
        );
      }
      if (m.heroBrickTex) {
        extras.push(
          loadGlTex(baseDir + m.heroBrickTex, false, true).then((t) => {
            if (t !== dummyTex) {
              brickTex = t;
              hasBrick = true;
            }
          }),
        );
      }
      if (m.heroBin) {
        extras.push(
          asset(baseDir + m.heroBin)
            .then((r) => r.arrayBuffer())
            .then((ab) => {
              const nv = new Uint32Array(ab, 0, 1)[0];
              const vView = new Float32Array(ab, 4, nv * 9);
              gl.bindVertexArray(heroVao);
              gl.bindBuffer(gl.ARRAY_BUFFER, heroVbo);
              gl.bufferData(gl.ARRAY_BUFFER, vView, gl.STATIC_DRAW);
              heroVertCount = nv;
            }),
        );
      }
      totalExpected = m.chunks.length;
      // Concurrency-6 progressive fetch (tallest landmarks are first in manifest!)
      let idx = 0;
      async function worker() {
        while (idx < m.chunks.length) {
          const c = m.chunks[idx++];
          {
            const [ab, tex] = await Promise.all([
              asset(baseDir + c.bin).then((r) => r.arrayBuffer()),
              c.tex ? loadGlTex(baseDir + c.tex, false) : Promise.resolve(null),
            ]);
            const hdr = new Uint32Array(ab, 0, 2);
            const nv = hdr[0],
              ni = hdr[1];
            const vView = new Float32Array(ab, 8, nv * 8);
            const iView = new Uint32Array(ab, 8 + nv * 32, ni);
            const vao = gl.createVertexArray();
            gl.bindVertexArray(vao);
            const vbo = gl.createBuffer();
            gl.bindBuffer(gl.ARRAY_BUFFER, vbo);
            gl.bufferData(gl.ARRAY_BUFFER, vView, gl.STATIC_DRAW);
            gl.enableVertexAttribArray(0);
            gl.vertexAttribPointer(0, 3, gl.FLOAT, false, 32, 0);
            gl.enableVertexAttribArray(1);
            gl.vertexAttribPointer(1, 3, gl.FLOAT, false, 32, 12);
            gl.enableVertexAttribArray(2);
            gl.vertexAttribPointer(2, 2, gl.FLOAT, false, 32, 24);
            const ibo = gl.createBuffer();
            gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, ibo);
            gl.bufferData(gl.ELEMENT_ARRAY_BUFFER, iView, gl.STATIC_DRAW);
            plateauChunks.push({
              vao,
              ni,
              tex: tex || dummyTex,
              hasTex: !!(tex && tex !== dummyTex),
              bcf: c.bcf || [0.72, 0.75, 0.8],
            });
            loadedTris += (ni / 3) | 0;
          }
          loadedChunks++;
          const pct = Math.round(
            (loadedChunks / Math.max(1, totalExpected)) * 100,
          );

          statEl.textContent =
            loadedChunks < totalExpected
              ? `Streaming PLATEAU LOD3 ${loadedChunks}/${totalExpected} (${(loadedTris / 1000).toFixed(0)}k tris)`
              : `MLIT PLATEAU 2024 Yokohama LOD3 · ${(loadedTris / 1000).toFixed(0)}k tris`;
        }
      }
      await Promise.all([
        ...extras,
        worker(),
        worker(),
        worker(),
        worker(),
        worker(),
        worker(),
      ]);
    });

  // Cache Uniform Locations
  const uSky = {
    skyTex: gl.getUniformLocation(skyProg, "uSkyTex"),
    fwd: gl.getUniformLocation(skyProg, "uFwd"),
    right: gl.getUniformLocation(skyProg, "uRight"),
    up: gl.getUniformLocation(skyProg, "uUp"),
    tanHalf: gl.getUniformLocation(skyProg, "uTanHalf"),
    aspect: gl.getUniformLocation(skyProg, "uAspect"),
    mood: gl.getUniformLocation(skyProg, "uMood"),
    flipY: gl.getUniformLocation(skyProg, "uFlipY"),
    hasSky: gl.getUniformLocation(skyProg, "uHasSky"),
  };
  const uPlat = {
    vp: gl.getUniformLocation(plateauProg, "uVP"),
    eye: gl.getUniformLocation(plateauProg, "uEye"),
    albedoTex: gl.getUniformLocation(plateauProg, "uAlbedoTex"),
    skyTex: gl.getUniformLocation(plateauProg, "uSkyTex"),
    baseColor: gl.getUniformLocation(plateauProg, "uBaseColor"),
    time: gl.getUniformLocation(plateauProg, "uTime"),
    mood: gl.getUniformLocation(plateauProg, "uMood"),
    clipSign: gl.getUniformLocation(plateauProg, "uClipSign"),
    hasTex: gl.getUniformLocation(plateauProg, "uHasTex"),
    hasSky: gl.getUniformLocation(plateauProg, "uHasSky"),
  };
  const uHero = {
    vp: gl.getUniformLocation(heroProg, "uVP"),
    eye: gl.getUniformLocation(heroProg, "uEye"),
    time: gl.getUniformLocation(heroProg, "uTime"),
    mood: gl.getUniformLocation(heroProg, "uMood"),
    clipSign: gl.getUniformLocation(heroProg, "uClipSign"),
    brickTex: gl.getUniformLocation(heroProg, "uBrickTex"),
    skyTex: gl.getUniformLocation(heroProg, "uSkyTex"),
    hasBrick: gl.getUniformLocation(heroProg, "uHasBrick"),
    hasSky: gl.getUniformLocation(heroProg, "uHasSky"),
  };
  const uWater = {
    reflTex: gl.getUniformLocation(waterProg, "uReflTex"),
    vp: gl.getUniformLocation(waterProg, "uVP"),
    eye: gl.getUniformLocation(waterProg, "uEye"),
    time: gl.getUniformLocation(waterProg, "uTime"),
    mood: gl.getUniformLocation(waterProg, "uMood"),
  };
  const uPost = {
    sceneTex: gl.getUniformLocation(postProg, "uSceneTex"),
    texel: gl.getUniformLocation(postProg, "uTexel"),
    exposure: gl.getUniformLocation(postProg, "uExposure"),
    skimBlur: gl.getUniformLocation(postProg, "uSkimBlur"),
    hdrMode: gl.getUniformLocation(postProg, "uHdrMode"),
  };
  const uAccum = {
    srcTex: gl.getUniformLocation(accumProg, "uSrcTex"),
    weight: gl.getUniformLocation(accumProg, "uWeight"),
  };

  function makeFbo(w, h, wantHdr) {
    const fbo = gl.createFramebuffer();
    gl.bindFramebuffer(gl.FRAMEBUFFER, fbo);
    const tex = gl.createTexture();
    gl.bindTexture(gl.TEXTURE_2D, tex);
    let isHdr = false;
    if (wantHdr) {
      gl.texImage2D(
        gl.TEXTURE_2D,
        0,
        gl.RGBA16F,
        w,
        h,
        0,
        gl.RGBA,
        gl.HALF_FLOAT,
        null,
      );
      isHdr = true;
    } else {
      gl.texImage2D(
        gl.TEXTURE_2D,
        0,
        gl.RGBA8,
        w,
        h,
        0,
        gl.RGBA,
        gl.UNSIGNED_BYTE,
        null,
      );
    }
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.LINEAR);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
    gl.framebufferTexture2D(
      gl.FRAMEBUFFER,
      gl.COLOR_ATTACHMENT0,
      gl.TEXTURE_2D,
      tex,
      0,
    );
    const rb = gl.createRenderbuffer();
    gl.bindRenderbuffer(gl.RENDERBUFFER, rb);
    gl.renderbufferStorage(gl.RENDERBUFFER, gl.DEPTH_COMPONENT24, w, h);
    gl.framebufferRenderbuffer(
      gl.FRAMEBUFFER,
      gl.DEPTH_ATTACHMENT,
      gl.RENDERBUFFER,
      rb,
    );
    if (
      isHdr &&
      gl.checkFramebufferStatus(gl.FRAMEBUFFER) !== gl.FRAMEBUFFER_COMPLETE
    ) {
      isHdr = false;
      useHdr = false;
      gl.bindTexture(gl.TEXTURE_2D, tex);
      gl.texImage2D(
        gl.TEXTURE_2D,
        0,
        gl.RGBA8,
        w,
        h,
        0,
        gl.RGBA,
        gl.UNSIGNED_BYTE,
        null,
      );
    }
    gl.bindFramebuffer(gl.FRAMEBUFFER, null);
    return { fbo, tex, rb, w, h, isHdr };
  }
  let mainFbo = null,
    reflFbo = null;
  function ensureFbos(w, h) {
    if (!mainFbo || mainFbo.w !== w || mainFbo.h !== h) {
      if (mainFbo) {
        gl.deleteFramebuffer(mainFbo.fbo);
        gl.deleteTexture(mainFbo.tex);
        gl.deleteRenderbuffer(mainFbo.rb);
      }
      if (reflFbo) {
        gl.deleteFramebuffer(reflFbo.fbo);
        gl.deleteTexture(reflFbo.tex);
        gl.deleteRenderbuffer(reflFbo.rb);
      }
      mainFbo = makeFbo(w, h, useHdr);
      reflFbo = makeFbo(Math.max(128, w >> 1), Math.max(128, h >> 1), useHdr);
    }
  }

  // 4-Beat 26s Real Yokohama Minato Mirai FPV Drone Spline (Exact Zou-no-Hana Basin -> Shinko Channel -> Cosmo Clock -> Landmark!)
  // Format: [t, ex,ey,ez, tx,ty,tz, rollDeg, fovDeg]
  const SPLINE = [
    [0.0, 895, 5.5, 318, -115, 78, -85, 0.0, 42.0],
    [4.0, 765, 8.5, 258, -90, 74, -82, -2.0, 44.0],
    [8.0, 645, 22.0, 188, -25, 68, -70, -5.5, 47.0],
    [12.0, 465, 40.0, 92, 18, 66, -30, -8.0, 50.0],
    [16.0, 235, 56.0, 45, -35, 72, -95, 7.5, 52.0],
    [20.5, 140, 135.0, 145, -245, 115, -65, 4.0, 50.0],
    [26.0, 420, 235.0, 310, -210, 95, -60, 0.0, 46.0],
  ];
  function cr(a, b, c, d, t) {
    const t2 = t * t,
      t3 = t2 * t;
    return (
      0.5 *
      (2 * b +
        (-a + c) * t +
        (2 * a - 5 * b + 4 * c - d) * t2 +
        (-a + 3 * b - 3 * c + d) * t3)
    );
  }
  function evalSpline(t) {
    const n = SPLINE.length,
      dur = SPLINE[n - 1][0];
    t = ((t % dur) + dur) % dur;
    let seg = 0;
    while (seg + 1 < n && SPLINE[seg + 1][0] < t) seg++;
    const k0 = SPLINE[Math.max(0, seg - 1)],
      k1 = SPLINE[seg],
      k2 = SPLINE[Math.min(n - 1, seg + 1)],
      k3 = SPLINE[Math.min(n - 1, seg + 2)];
    const u = Math.max(
      0,
      Math.min(1, (t - k1[0]) / Math.max(1e-4, k2[0] - k1[0])),
    );
    return {
      pos: [
        cr(k0[1], k1[1], k2[1], k3[1], u),
        cr(k0[2], k1[2], k2[2], k3[2], u),
        cr(k0[3], k1[3], k2[3], k3[3], u),
      ],
      tgt: [
        cr(k0[4], k1[4], k2[4], k3[4], u),
        cr(k0[5], k1[5], k2[5], k3[5], u),
        cr(k0[6], k1[6], k2[6], k3[6], u),
      ],
      roll: cr(k0[7], k1[7], k2[7], k3[7], u),
      fov: cr(k0[8], k1[8], k2[8], k3[8], u),
    };
  }
  function norm3(v) {
    const l = Math.hypot(v[0], v[1], v[2]) || 1;
    return [v[0] / l, v[1] / l, v[2] / l];
  }
  function cross3(a, b) {
    return [
      a[1] * b[2] - a[2] * b[1],
      a[2] * b[0] - a[0] * b[2],
      a[0] * b[1] - a[1] * b[0],
    ];
  }
  function buildCam(eye, tgt, rollDeg, fovDeg, aspect, jx = 0, jy = 0) {
    const fwd = norm3([tgt[0] - eye[0], tgt[1] - eye[1], tgt[2] - eye[2]]);
    const r0 = norm3(cross3(fwd, [0, 1, 0]));
    const u0 = norm3(cross3(r0, fwd));
    const rr = (rollDeg * Math.PI) / 180,
      c = Math.cos(rr),
      s = Math.sin(rr);
    const right = [
      r0[0] * c + u0[0] * s,
      r0[1] * c + u0[1] * s,
      r0[2] * c + u0[2] * s,
    ];
    const up = [
      u0[0] * c - r0[0] * s,
      u0[1] * c - r0[1] * s,
      u0[2] * c - r0[2] * s,
    ];
    const tanHalf = Math.tan((fovDeg * Math.PI) / 360);
    const n = 1.0,
      f = 4800,
      sx = 1 / (tanHalf * aspect),
      sy = 1 / tanHalf;
    const dr = -(eye[0] * right[0] + eye[1] * right[1] + eye[2] * right[2]);
    const du = -(eye[0] * up[0] + eye[1] * up[1] + eye[2] * up[2]);
    const df = -(eye[0] * fwd[0] + eye[1] * fwd[1] + eye[2] * fwd[2]);
    const a = (f + n) / (f - n),
      b = (-2 * f * n) / (f - n);
    const vp = new Float32Array([
      right[0] * sx + fwd[0] * jx,
      up[0] * sy + fwd[0] * jy,
      fwd[0] * a,
      fwd[0],
      right[1] * sx + fwd[1] * jx,
      up[1] * sy + fwd[1] * jy,
      fwd[1] * a,
      fwd[1],
      right[2] * sx + fwd[2] * jx,
      up[2] * sy + fwd[2] * jy,
      fwd[2] * a,
      fwd[2],
      dr * sx + df * jx,
      du * sy + df * jy,
      df * a + b,
      df,
    ]);
    return { eye, fwd, right, up, tanHalf, vp };
  }

  // UI & Interactive Orbit State
  let playing = false,
    freeOrbit = false,
    flyTime = 0.4,
    speed = 1,
    exposure = 1.05,
    mood = 0;
  const times = [0.4, 8, 15.5, 24.5];
  const orbitCamera = new T.PerspectiveCamera();
  const orbit = configureOrbit(orbitCamera, canvas);
  orbit.enabled = false;
  orbit.minDistance = 2;
  orbit.maxDistance = 4500;
  // The cinematic opening looks up from the bay towards a much higher pivot.
  // Constrain the free camera in world space so panning and vertical orbit can
  // keep that original view while staying above the water plane at Y=0.
  orbit.addEventListener("change", () => {
    if (orbitCamera.position.y < 2 || orbit.target.y < 0) {
      orbit.target.y = Math.max(0, orbit.target.y);
      orbitCamera.position.y = Math.max(2, orbitCamera.position.y);
      orbitCamera.lookAt(orbit.target);
    }
  });
  function startOrbit() {
    if (freeOrbit) return;
    const p = evalSpline(flyTime);
    orbitCamera.position.fromArray(p.pos);
    orbit.target.fromArray(p.tgt);
    // Distant skyline targets can be more than a kilometre away. Use a local
    // pivot on the same sightline when taking over from a low harbour shot.
    const sightline = orbit.target.clone().sub(orbitCamera.position);
    const reach = Math.min(sightline.length(), 80 + 2.5 * p.pos[1]);
    orbit.target.copy(orbitCamera.position).add(sightline.setLength(reach));
    orbitCamera.fov = p.fov;
    orbitCamera.aspect = canvas.clientWidth / canvas.clientHeight;
    orbitCamera.updateProjectionMatrix();
    orbit.enabled = freeOrbit = true;
    playing = false;
    orbit.update();
    playBtn.textContent = "Recorrido";
  }
  function shot(v) {
    freeOrbit = orbit.enabled = playing = false;
    flyTime = v;
    timeSlider.value = v;
    playBtn.textContent = "Recorrido";
  }
  canvas.addEventListener("pointerdown", startOrbit, { capture: true });
  canvas.addEventListener("wheel", startOrbit, {
    capture: true,
    passive: true,
  });
  const playBtn = el("playBtn"),
    timeSlider = el("time"),
    timeVal = el("timeVal");
  playBtn.onclick = () => {
    playing = !playing;
    freeOrbit = orbit.enabled = false;
    playBtn.textContent = playing ? "Pausar" : "Recorrido";
  };
  timeSlider.oninput = () => shot(+timeSlider.value);
  el("angle").replaceChildren(
    ...times.map(
      (t, i) =>
        new Option(["Puerto", "Paseo marítimo", "Fachadas", "Bahía"][i], t),
    ),
  );
  el("angle").onchange = (e) => shot(+e.target.value);
  el("look").replaceChildren(
    new Option("Atardecer", "sunset"),
    new Option("Crepúsculo", "dusk"),
  );
  el("look").onchange = (e) => {
    report(
      "WebGL2",
      "PLATEAU · " + el("look").selectedOptions[0]?.text,
      "Shaders originales de la ciudad",
    );
    mood = e.target.value === "dusk" ? 1 : 0;
  };
  function drawScene(cam, aspect, t, isRefl) {
    // 1. Real CC0 sunset sky dome
    gl.disable(gl.DEPTH_TEST);
    gl.useProgram(skyProg);
    gl.bindVertexArray(emptyVao);
    gl.activeTexture(gl.TEXTURE0);
    gl.bindTexture(gl.TEXTURE_2D, skyTex);
    gl.uniform1i(uSky.skyTex, 0);
    gl.uniform3fv(uSky.fwd, cam.fwd);
    gl.uniform3fv(uSky.right, cam.right);
    gl.uniform3fv(uSky.up, cam.up);
    gl.uniform1f(uSky.tanHalf, cam.tanHalf);
    gl.uniform1f(uSky.aspect, aspect);
    gl.uniform1f(uSky.mood, mood);
    gl.uniform1f(uSky.flipY, isRefl ? 1.0 : 0.0);
    gl.uniform1f(uSky.hasSky, hasSky ? 1.0 : 0.0);
    gl.drawArrays(gl.TRIANGLES, 0, 3);

    // 2. Real MLIT PLATEAU 2024 Yokohama LOD3 textured buildings
    gl.enable(gl.DEPTH_TEST);
    gl.depthFunc(gl.LESS);
    gl.useProgram(plateauProg);
    gl.uniformMatrix4fv(uPlat.vp, false, cam.vp);
    gl.uniform3fv(uPlat.eye, cam.eye);
    gl.uniform1f(uPlat.time, t);
    gl.uniform1f(uPlat.mood, mood);
    gl.uniform1f(uPlat.clipSign, isRefl ? 1.0 : 0.0);
    gl.uniform1f(uPlat.hasSky, hasSky ? 1.0 : 0.0);
    gl.activeTexture(gl.TEXTURE1);
    gl.bindTexture(gl.TEXTURE_2D, skyTex);
    gl.uniform1i(uPlat.skyTex, 1);
    gl.uniform1i(uPlat.albedoTex, 0);
    gl.activeTexture(gl.TEXTURE0);
    for (let i = 0; i < plateauChunks.length; i++) {
      const c = plateauChunks[i];
      gl.bindVertexArray(c.vao);
      gl.bindTexture(gl.TEXTURE_2D, c.tex);
      gl.uniform1f(uPlat.hasTex, c.hasTex ? 1.0 : 0.0);
      gl.uniform3fv(uPlat.baseColor, c.bcf);
      gl.drawElements(gl.TRIANGLES, c.ni, gl.UNSIGNED_INT, 0);
    }

    // 3. High-Detail Hero Architecture (Red Brick arches, curved cruisers, trees, Meiji lamps & 60-gondola Cosmo Clock 21!)
    if (heroVertCount > 0) {
      gl.useProgram(heroProg);
      gl.bindVertexArray(heroVao);
      gl.activeTexture(gl.TEXTURE0);
      gl.bindTexture(gl.TEXTURE_2D, brickTex);
      gl.activeTexture(gl.TEXTURE1);
      gl.bindTexture(gl.TEXTURE_2D, skyTex);
      gl.uniform1i(uHero.brickTex, 0);
      gl.uniform1i(uHero.skyTex, 1);
      gl.uniform1f(uHero.hasBrick, hasBrick ? 1.0 : 0.0);
      gl.uniform1f(uHero.hasSky, hasSky ? 1.0 : 0.0);
      gl.uniformMatrix4fv(uHero.vp, false, cam.vp);
      gl.uniform3fv(uHero.eye, cam.eye);
      gl.uniform1f(uHero.time, t);
      gl.uniform1f(uHero.mood, mood);
      gl.uniform1f(uHero.clipSign, isRefl ? 1.0 : 0.0);
      gl.drawArrays(gl.TRIANGLES, 0, heroVertCount);
    }
  }

  let lastMs = performance.now(),
    fpsFrames = 0,
    fpsAcc = 0;
  function frame(now) {
    if (gl.isContextLost() || !canvas.isConnected) return;
    if (offlineActive) {
      lastMs = now;
      requestAnimationFrame(frame);
      return;
    }
    const dt = Math.min(0.05, (now - lastMs) * 0.001);
    lastMs = now;
    fpsFrames++;
    fpsAcc += dt;
    if (fpsAcc >= 0.5) {
      document.getElementById("fps").textContent =
        Math.round(fpsFrames / fpsAcc) + " fps";
      fpsFrames = 0;
      fpsAcc = 0;
    }
    const dpr = Math.min(2, window.devicePixelRatio || 1);
    const w = Math.max(1, Math.floor(canvas.clientWidth * dpr)),
      h = Math.max(1, Math.floor(canvas.clientHeight * dpr));
    if (canvas.width !== w || canvas.height !== h) {
      canvas.width = w;
      canvas.height = h;
    }
    ensureFbos(w, h);
    const aspect = w / h;

    if (playing && !freeOrbit) {
      flyTime = (flyTime + dt * speed) % 26.0;
      timeSlider.value = flyTime.toFixed(2);
    }
    timeVal.textContent = flyTime.toFixed(1) + "s / 26s";

    let eye,
      tgt,
      roll = 0,
      fov = 46;
    if (freeOrbit) {
      orbit.update();
      eye = orbitCamera.position.toArray();
      tgt = orbit.target.toArray();
      fov = orbitCamera.fov;
    } else {
      const s = evalSpline(flyTime);
      eye = s.pos;
      tgt = s.tgt;
      roll = s.roll;
      fov = s.fov;
    }
    const cam = buildCam(eye, tgt, roll, fov, aspect);
    const reflCam = buildCam(
      [eye[0], -eye[1], eye[2]],
      [tgt[0], -tgt[1], tgt[2]],
      -roll,
      fov,
      aspect,
    );
    const tSec = playing ? now * 0.001 : flyTime;

    // Pass 1: Planar reflection FBO
    gl.bindFramebuffer(gl.FRAMEBUFFER, reflFbo.fbo);
    gl.viewport(0, 0, reflFbo.w, reflFbo.h);
    gl.clear(gl.DEPTH_BUFFER_BIT);
    drawScene(reflCam, aspect, tSec, true);

    // Pass 2: Main scene FBO + silky bay water
    gl.bindFramebuffer(gl.FRAMEBUFFER, mainFbo.fbo);
    gl.viewport(0, 0, w, h);
    gl.clear(gl.DEPTH_BUFFER_BIT);
    drawScene(cam, aspect, tSec, false);

    gl.useProgram(waterProg);
    gl.bindVertexArray(waterVao);
    gl.activeTexture(gl.TEXTURE0);
    gl.bindTexture(gl.TEXTURE_2D, reflFbo.tex);
    gl.uniform1i(uWater.reflTex, 0);
    gl.uniformMatrix4fv(uWater.vp, false, cam.vp);
    gl.uniform3fv(uWater.eye, cam.eye);
    gl.uniform1f(uWater.time, tSec);
    gl.uniform1f(uWater.mood, mood);
    gl.drawArrays(gl.TRIANGLES, 0, 6);

    // Pass 3: Dual-Ring HDR Bloom + Water-Skim Motion Streaks + ACES Filmic Tonemap
    gl.bindFramebuffer(gl.FRAMEBUFFER, null);
    gl.viewport(0, 0, w, h);
    gl.disable(gl.DEPTH_TEST);
    gl.useProgram(postProg);
    gl.bindVertexArray(emptyVao);
    gl.activeTexture(gl.TEXTURE0);
    gl.bindTexture(gl.TEXTURE_2D, mainFbo.tex);
    gl.uniform1i(uPost.sceneTex, 0);
    gl.uniform2f(uPost.texel, 1 / w, 1 / h);
    gl.uniform1f(uPost.exposure, exposure);
    const skim =
      playing && !freeOrbit
        ? Math.max(0, Math.min(0.2, ((14 - eye[1]) / 12) * 0.16))
        : 0.0;
    gl.uniform1f(uPost.skimBlur, skim);
    gl.uniform1f(uPost.hdrMode, mainFbo.isHdr ? 1.0 : 0.0);
    gl.drawArrays(gl.TRIANGLES, 0, 3);

    requestAnimationFrame(frame);
  }

  // =========================================================================
  // OFFLINE HIGH-RES CINEMA RENDERER (4K 8xSSAA Still PNG & 1080p 4xShutter Video!)
  // =========================================================================
  let offlineActive = false,
    offlineCancel = false;
  const btn4k = el("btn4k");
  const btnCancelOff = document.getElementById("btnCancelOff"),
    offStat = document.getElementById("offStat");
  const HALTON = [
    [0.0, 0.0],
    [-0.375, -0.167],
    [0.375, 0.167],
    [-0.125, -0.389],
    [0.125, 0.389],
    [-0.438, 0.278],
    [0.438, -0.278],
    [-0.188, 0.056],
  ];

  function destroyFbo(f) {
    if (f) {
      gl.deleteFramebuffer(f.fbo);
      gl.deleteTexture(f.tex);
      gl.deleteRenderbuffer(f.rb);
    }
  }
  function setOffUi(busy, msg) {
    offlineActive = busy;
    btn4k.disabled = busy;
    btnCancelOff.style.display = busy ? "inline-block" : "none";
    offStat.style.display = msg ? "block" : "none";
    offStat.textContent = msg || "";
  }
  btnCancelOff.onclick = () => {
    offlineCancel = true;
    setOffUi(true, "Cancelling offline render…");
  };

  function renderSubSampleTo(
    sceneFbo,
    rFbo,
    w,
    h,
    eye,
    tgt,
    roll,
    fov,
    tSec,
    jx,
    jy,
  ) {
    const aspect = w / h;
    const cam = buildCam(eye, tgt, roll, fov, aspect, jx, jy);
    const reflCam = buildCam(
      [eye[0], -eye[1], eye[2]],
      [tgt[0], -tgt[1], tgt[2]],
      -roll,
      fov,
      aspect,
      jx,
      -jy,
    );
    // Full-resolution planar reflection pass!
    gl.bindFramebuffer(gl.FRAMEBUFFER, rFbo.fbo);
    gl.viewport(0, 0, rFbo.w, rFbo.h);
    gl.clear(gl.DEPTH_BUFFER_BIT);
    drawScene(reflCam, aspect, tSec, true);
    // Main scene + bay water pass
    gl.bindFramebuffer(gl.FRAMEBUFFER, sceneFbo.fbo);
    gl.viewport(0, 0, w, h);
    gl.clear(gl.DEPTH_BUFFER_BIT);
    drawScene(cam, aspect, tSec, false);
    gl.useProgram(waterProg);
    gl.bindVertexArray(waterVao);
    gl.activeTexture(gl.TEXTURE0);
    gl.bindTexture(gl.TEXTURE_2D, rFbo.tex);
    gl.uniform1i(uWater.reflTex, 0);
    gl.uniformMatrix4fv(uWater.vp, false, cam.vp);
    gl.uniform3fv(uWater.eye, cam.eye);
    gl.uniform1f(uWater.time, tSec);
    gl.uniform1f(uWater.mood, mood);
    gl.drawArrays(gl.TRIANGLES, 0, 6);
  }

  function tonemapAndRead(srcTex, isHdr, outFbo, w, h, pixBuf, ctx2d, imgData) {
    gl.bindFramebuffer(gl.FRAMEBUFFER, outFbo.fbo);
    gl.viewport(0, 0, w, h);
    gl.disable(gl.DEPTH_TEST);
    gl.disable(gl.BLEND);
    gl.useProgram(postProg);
    gl.bindVertexArray(emptyVao);
    gl.activeTexture(gl.TEXTURE0);
    gl.bindTexture(gl.TEXTURE_2D, srcTex);
    gl.uniform1i(uPost.sceneTex, 0);
    gl.uniform2f(uPost.texel, 1 / w, 1 / h);
    gl.uniform1f(uPost.exposure, exposure);
    gl.uniform1f(uPost.skimBlur, 0.0);
    gl.uniform1f(uPost.hdrMode, isHdr ? 1.0 : 0.0);
    gl.drawArrays(gl.TRIANGLES, 0, 3);
    gl.readPixels(0, 0, w, h, gl.RGBA, gl.UNSIGNED_BYTE, pixBuf);
    gl.bindFramebuffer(gl.FRAMEBUFFER, null);
    // Flip Y into 2D ImageData
    const rowBytes = w * 4,
      dst = imgData.data;
    for (let y = 0; y < h; y++) {
      const srcOff = (h - 1 - y) * rowBytes,
        dstOff = y * rowBytes;
      dst.set(pixBuf.subarray(srcOff, srcOff + rowBytes), dstOff);
    }
    ctx2d.putImageData(imgData, 0, 0);
  }

  function getCurrentPose(tEval) {
    if (freeOrbit) {
      return {
        eye: orbitCamera.position.toArray(),
        tgt: orbit.target.toArray(),
        roll: 0,
        fov: orbitCamera.fov,
      };
    }
    const s = evalSpline(tEval);
    return { eye: s.pos, tgt: s.tgt, roll: s.roll, fov: s.fov };
  }

  function triggerDownload(blob, filename) {
    const a = document.createElement("a");
    a.href = URL.createObjectURL(blob);
    a.download = filename;
    document.body.appendChild(a);
    a.click();
    setTimeout(() => {
      URL.revokeObjectURL(a.href);
      a.remove();
    }, 4000);
  }

  async function renderOffline4kStill() {
    if (offlineActive) return;
    offlineCancel = false;
    const maxTex = gl.getParameter(gl.MAX_TEXTURE_SIZE) || 4096;
    if (maxTex < 3840) {
      setOffUi(false, "RAM gráfica insuficiente para 4K");
      return;
    }
    const W = 3840,
      H = 2160;
    setOffUi(true, `Offline ${W}×${H} 8×SSAA: allocating HDR buffers…`);
    await new Promise((r) => setTimeout(r, 30));
    const sceneFbo = makeFbo(W, H, useHdr),
      reflHi = makeFbo(W, H, useHdr),
      accFbo = makeFbo(W, H, useHdr),
      outFbo = makeFbo(W, H, false);
    try {
      gl.bindFramebuffer(gl.FRAMEBUFFER, accFbo.fbo);
      gl.viewport(0, 0, W, H);
      gl.clearColor(0, 0, 0, 1);
      gl.clear(gl.COLOR_BUFFER_BIT);
      const pose = getCurrentPose(flyTime);
      const tSec = playing ? performance.now() * 0.001 : flyTime;
      const S = HALTON.length;
      for (let i = 0; i < S; i++) {
        if (offlineCancel) break;
        setOffUi(
          true,
          `Offline ${W}×${H} 8×SSAA: sample ${i + 1}/${S} (full-res planar reflections)…`,
        );
        await new Promise((r) => setTimeout(r, 16));
        const jx = (HALTON[i][0] * 2.0) / W,
          jy = (HALTON[i][1] * 2.0) / H;
        renderSubSampleTo(
          sceneFbo,
          reflHi,
          W,
          H,
          pose.eye,
          pose.tgt,
          pose.roll,
          pose.fov,
          tSec,
          jx,
          jy,
        );
        gl.bindFramebuffer(gl.FRAMEBUFFER, accFbo.fbo);
        gl.viewport(0, 0, W, H);
        gl.disable(gl.DEPTH_TEST);
        gl.enable(gl.BLEND);
        gl.blendFunc(gl.ONE, gl.ONE);
        gl.useProgram(accumProg);
        gl.bindVertexArray(emptyVao);
        gl.activeTexture(gl.TEXTURE0);
        gl.bindTexture(gl.TEXTURE_2D, sceneFbo.tex);
        gl.uniform1i(uAccum.srcTex, 0);
        gl.uniform1f(uAccum.weight, 1.0 / S);
        gl.drawArrays(gl.TRIANGLES, 0, 3);
        gl.disable(gl.BLEND);
      }
      if (!offlineCancel) {
        setOffUi(true, `Encoding lossless ${W}×${H} PNG…`);
        await new Promise((r) => setTimeout(r, 16));
        const c2 = document.createElement("canvas");
        c2.width = W;
        c2.height = H;
        const ctx2 = c2.getContext("2d"),
          imgData = ctx2.createImageData(W, H),
          pix = new Uint8Array(W * H * 4);
        tonemapAndRead(
          accFbo.tex,
          accFbo.isHdr,
          outFbo,
          W,
          H,
          pix,
          ctx2,
          imgData,
        );
        await new Promise((res) =>
          c2.toBlob((b) => {
            if (b) triggerDownload(b, `yokohama-plateau-${W}x${H}-8xaa.png`);
            res();
          }, "image/png"),
        );
        setOffUi(false, `Saved ${W}×${H} 8×SSAA PNG!`);
      } else {
        setOffUi(false, "Offline 4K cancelled.");
      }
    } finally {
      destroyFbo(sceneFbo);
      destroyFbo(reflHi);
      destroyFbo(accFbo);
      destroyFbo(outFbo);
    }
  }

  btn4k.onclick = renderOffline4kStill;
  requestAnimationFrame(frame);
  await assetsReady;
  canvas.dataset.renderBackend = "webgl2-flint-plateau-lod3";
  el("renderQuality").hidden = true;
  document.body.dataset.ready = "true";
  report(
    "WebGL2",
    "PLATEAU · " + el("look").selectedOptions[0]?.text,
    "Shaders originales de la ciudad",
  );
  window.addEventListener("message", (e) => {
    if (e.source !== parent || e.data?.ticket !== ticket) return;
    const { command, value } = e.data;
    if (command === "ping") {
      report(
        "WebGL2",
        "PLATEAU · " + el("look").selectedOptions[0]?.text,
        "Shaders originales de la ciudad",
        e.origin,
      );
      e.source.postMessage({ type: "flint-ready", job }, e.origin);
    }
    if (command === "frame") shot(times[0]);
    if (command === "camera")
      shot(times[["home", "front", "side", "rear"].indexOf(value)] ?? times[0]);
    if (command === "lighting") {
      el("look").value = value === "dusk" ? "dusk" : "sunset";
      el("look").onchange({ target: el("look") });
    }
    if ((command === "orbit" || command === "zoom") && Number.isFinite(value)) {
      startOrbit();
      const d = orbitCamera.position.clone().sub(orbit.target);
      if (command === "orbit")
        d.applyAxisAngle(orbitCamera.up, T.MathUtils.degToRad(value));
      else
        d.setLength(
          T.MathUtils.clamp(
            d.length() * value,
            orbit.minDistance,
            orbit.maxDistance,
          ),
        );
      orbitCamera.position.copy(orbit.target).add(d);
      orbit.update();
    }
  });
}
