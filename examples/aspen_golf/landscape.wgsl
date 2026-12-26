// East, up, south. Reversed Z keeps the ridge and the porch in one depth range.
struct Camera {
 eye:vec4f, right:vec4f, up:vec4f, look:vec4f,
 sun:vec4f, focus:vec4f, extent:vec4f, fit:vec4f, bulbs:array<vec4f,12>, nearFocus:vec4f, mirrors:vec4f,
}
@group(0) @binding(0) var<uniform> cam:Camera;
@group(0) @binding(1) var linear:sampler;
@group(0) @binding(2) var repeatTex:sampler;
@group(0) @binding(3) var trees:texture_2d<f32>;
@group(0) @binding(4) var chart:texture_2d<f32>;
@group(0) @binding(5) var wood:texture_2d<f32>;
@group(0) @binding(6) var stone:texture_2d<f32>;
@group(0) @binding(7) var slope:texture_2d<f32>;
@group(0) @binding(8) var grass:texture_2d<f32>;
@group(0) @binding(9) var signs:texture_2d<f32>;
@group(0) @binding(10) var flowers:texture_2d<f32>;
@group(0) @binding(11) var surf:texture_2d_array<f32>;
@group(0) @binding(12) var skies:texture_2d_array<f32>;
@group(0) @binding(13) var terrainHeight:texture_2d<u32>;
@group(0) @binding(14) var crowns:texture_2d<f32>;
@group(1) @binding(3) var fineDepth:texture_depth_2d;
@group(1) @binding(0) var depthTex:texture_depth_2d;
@group(1) @binding(1) var less:sampler_comparison;
@group(1) @binding(2) var waterView:texture_2d_array<f32>;

fn hash(p:vec2f)->f32{
 var t=fract(vec3f(p.xyx)*vec3f(0.1031,0.1030,0.0973));
 t+=dot(t,t.yzx+33.33);return fract((t.x+t.y)*t.z);
}
fn noise(p:vec2f)->f32{
 let a=floor(p);let f=fract(p);let q=f*f*(3.-2.*f);
 return mix(mix(hash(a),hash(a+vec2f(1,0)),q.x),mix(hash(a+vec2f(0,1)),hash(a+1.),q.x),q.y);
}
fn cloud(p:vec2f)->f32{
 return noise(p)*0.49+noise(p*2.34+77.)*0.27+noise(p*4.52)*0.143+noise(p*10.2)*0.064+noise(p*21.4)*0.033;
}
// The measured solar peak in each HDR hemisphere is rotated onto the shadow vector.
fn sky(ray:vec3f)->vec3f{
 let t=cam.sun.w;
 let u=(atan2(ray.z,ray.x)-atan2(cam.sun.z,cam.sun.x))*.15915494+mix(.594727,.595703,t);
 let v=clamp(1.-asin(clamp(ray.y,0.,1.))*.63661977,.001,.999);
 let radiance=textureSampleLevel(skies,repeatTex,vec2f(u,v),i32(t),0.).rgb;
 let exposed=radiance*mix(vec3f(1.31,1.35,1.39),vec3f(.598,.394,.309),t);
 return min(sqrt(exposed),vec3f(3.6,3.35,3.1));
}
fn skylight()->vec3f{return mix(vec3f(.886,.953,1.054),vec3f(.688,.741,.946),cam.sun.w);}
fn sunshine()->vec3f{return mix(vec3f(1.037,.917,.729),vec3f(1.36,.731,.354),cam.sun.w);}
fn fog(col:vec3f,p:vec3f)->vec3f{
 let delta=p-cam.eye.xyz;let dist=length(delta);
 let towards=pow(max(0.,dot(normalize(delta),cam.sun.xyz)),4.);
 let cool=mix(vec3f(.555,.681,.796),vec3f(.441,.421,.52),cam.sun.w);
 let warm=mix(vec3f(.938,.846,.753),vec3f(1.102,.68,.371),cam.sun.w);
 let density=cam.fit.z*mix(0.47,0.28,smoothstep(150.,1450.,p.y));
 let amt=1.-exp(-dist*density*(1.+towards*.53)-min(dist,660.)*.000125);
 return mix(col,mix(cool,warm,towards),clamp(amt,0.,.948));
}
fn project(p:vec3f)->vec4f{
 let d=p-cam.eye.xyz;
 return vec4f(dot(d,cam.right.xyz)*cam.right.w,dot(d,cam.up.xyz)*cam.up.w,0.064,dot(d,cam.look.xyz));
}
// Two cached orthographic projections, snapped in light space for stable edges.
fn lampAt(p:vec3f,focus:vec4f,close:bool)->vec4f{
 let u=normalize(cross(vec3f(0,1,0),cam.sun.xyz));let v=cross(cam.sun.xyz,u);
 let mobile=cam.fit.w>=2.;
 let size=select(select(2048.,1536.,mobile),select(1536.,1024.,mobile),close);
 let texel=focus.w*2./size;
 let origin=round(vec2f(dot(focus.xyz,u),dot(focus.xyz,v))/texel)*texel;
 let plane=vec2f(dot(p,u),dot(p,v))-origin;
 return vec4f(plane/focus.w,.5-dot(p-focus.xyz,cam.sun.xyz)/620.,1.);
}
fn lamp(p:vec3f)->vec4f{
 let close=(u32(cam.fit.w)&1u)!=0u;
 return lampAt(p,select(cam.focus,cam.nearFocus,close),close);
}
fn shadow(p:vec3f,n:vec3f)->f32{
 let l=lampAt(p+n*.022,cam.nearFocus,true);
 let edge=max(abs(l.x),abs(l.y));
 var detail=1.;
 if edge<1.{
    let uv=l.xy*vec2f(.5,-.5)+.5;
    let d=.54/vec2f(textureDimensions(fineDepth));
    let z=l.z-.000038;
    detail=.25*(textureSampleCompareLevel(fineDepth,less,uv+d,z)
               +textureSampleCompareLevel(fineDepth,less,uv-d,z)
               +textureSampleCompareLevel(fineDepth,less,uv+vec2f(-d.x,d.y),z)
               +textureSampleCompareLevel(fineDepth,less,uv+vec2f(d.x,-d.y),z));
    if edge<.79{return detail;}
 }
 let c=lampAt(p+n*.078,cam.focus,false);
 let uv=c.xy*vec2f(.5,-.5)+.5;
 let vis=textureSampleCompareLevel(depthTex,less,uv,c.z-.000162);
 let far=mix(vis,1.,smoothstep(.833,.999,max(abs(c.x),abs(c.y))));
 return mix(detail,far,smoothstep(.79,.999,edge));
}
@vertex fn skyV(@builtin(vertex_index) i:u32)->@builtin(position) vec4f{
 return vec4f(f32((i<<1u)&2u)*2.-1.,f32(i&2u)*2.-1.,0,1);
}
@fragment fn skyF(@builtin(position) pos:vec4f)->@location(0) vec4f{
 let screen=pos.xy/cam.extent.xy*2.-1.;
 let ray=normalize(cam.look.xyz+cam.right.xyz*screen.x/cam.right.w-cam.up.xyz*screen.y/cam.up.w);
 return vec4f(sky(ray),1.);
}
struct Vary {
 @builtin(position) clip:vec4f,@location(0) p:vec3f,@location(1) n:vec3f,
 @location(2) @interpolate(flat) dif:vec3f,@location(3) st:vec3f,@location(4) @interpolate(flat) attr:vec3f,
}
struct Input {
 @location(0) pos:vec3f,@location(1) norm:vec3f,@location(2) base:vec4f,
 @location(3) scale:vec4f,@location(4) rotation:vec4f,
}
fn rot(p:vec2f,a:f32)->vec2f{
 return vec2f(p.x*cos(a)-p.y*sin(a),p.x*sin(a)+p.y*cos(a));
}
fn orient(p:vec3f,a:vec3f)->vec3f{
 let v=vec3f(rot(p.xy,a.z),p.z);let u=vec3f(v.x,rot(v.yz,a.y));
 let q=rot(u.xz,a.x);return vec3f(q.x,u.y,q.y);
}
fn instance(i:Input,depth:bool)->Vary{
 var o:Vary;
 let k=i.base.w;let a=i.rotation;let local=i.pos*i.scale.xyz;
 var p=local;
 if k==15.{
  let proximity=length((cam.eye.xyz-i.base.xyz)*vec3f(1.,1.55,1.));
  p.x-=1.253*(1.-smoothstep(1.4,2.85,proximity));
 }
 if k==13.{p.z+=0.106*(i.pos.x+0.5)*sin(11.*i.pos.x+2.*i.pos.y+cam.eye.w*4.);}
 var n=orient(i.norm/i.scale.xyz,a.xyz);
 p=orient(p,a.xyz);
 if k==10.{
  // Axial facing follows position, so turning in place leaves each trunk anchored.
  let view=cam.eye.xz-i.base.xz;
  let across=normalize(vec3f(view.y,.00001,-view.x));
  let right=select(across,normalize(cross(vec3f(0,1,0),cam.sun.xyz)),depth);
  let lean=sin(a.x*5.47)*.039*(i.pos.y+.5);
  let breeze=sin(cam.eye.w*1.33+i.base.x*0.74+i.pos.y*5.)*0.0034;
  p=right*(local.x+lean*i.scale.y+breeze*i.scale.y*(0.5+i.pos.y))+vec3f(0,local.y,0);
  n=normalize(vec3f(right.x*i.pos.x,i.pos.y+0.24,right.z*i.pos.x)+vec3f(0.05,0.165,0.083));
 }
 o.p=p+i.base.xyz;o.clip=select(project(o.p),lamp(o.p),depth);
 o.n=normalize(n);let c=u32(i.scale.w);
 o.dif=vec3f(f32(c>>16u),f32((c>>8u)&255u),f32(c&255u))/255.;
 o.attr=vec3f(k,a.w,a.x);
 o.st=vec3f(i.pos.x+0.5,0.5-i.pos.y,i.pos.z);
 return o;
}
@vertex fn building(i:Input)->Vary{return instance(i,false);}
@vertex fn caster(i:Input)->Vary{return instance(i,true);}
fn leaves(uv:vec2f,k:f32,lod:f32)->vec4f{
 var x=uv.x;let y=uv.y;
 if k>=3.{
    return textureSampleLevel(flowers,linear,vec2f(((k-3.)+x*0.979+0.01)/3.,0.174+y*0.697),min(2.3,lod));
 }
 let first=0.423-0.022*smoothstep(0.301,0.389,y)-0.023*smoothstep(0.461,0.548,y)-0.045*smoothstep(0.675,0.762,y);
 let last=0.643+0.025*smoothstep(.353,.436,y)+0.026*smoothstep(.47,.587,y)+0.023*smoothstep(.689,.753,y);
 if k<0.5{x=x*0.421;if x>first{return vec4f(0);}}
 else if k<1.5{x=0.34+x*0.383;if x<first+0.007 || x>last-0.005{return vec4f(0);}}
 else{x=0.66+x*0.34;if x<last{return vec4f(0);}}
 return textureSampleLevel(trees,repeatTex,vec2f(x,y),lod);
}
fn lattice(uv:vec2f)->bool{return fract(uv.x*75.)>0.101&&fract(uv.y*13.)>0.087;}
@fragment fn casterF(i:Vary){
 let k=i.attr.x;
 if k==4. || (k==10. && leaves(vec2f(select(i.st.x,1.-i.st.x,sin(i.attr.z*3.)<0.),i.st.y),i.attr.y,0.).a<0.43) || (k==16. && lattice(i.st.xy)){discard;}
}
fn label(uv:vec2f,id:f32)->vec3f{
 let t=vec2f(id-floor(id/8.)*8.,floor(id/8.));
 return textureLoad(signs,vec2i(t*vec2f(256.,96.)+clamp(uv,vec2f(0.),vec2f(.999))*vec2f(256.,96.)),0).rgb;
}
fn coursePrint(st:vec2f,index:f32,lod:f32)->vec3f{
 let id=u32(index+512.)%8u;
 let tile=vec2f(f32(id%2u),f32(id/2u));
 let coord=(tile+clamp(st,vec2f(.029),vec2f(.971)))*vec2f(.5,.25);
 return textureSampleLevel(surf,repeatTex,coord,5,min(3.1,lod)).rgb;
}
@fragment fn shade(i:Vary)->@location(0) vec4f{
 if cam.look.w>0. && i.p.y<cam.extent.z-0.25{discard;}
 let p=i.p;let k=i.attr.x;let eye=cam.eye.xyz-p;let v=normalize(eye);
 var n=normalize(i.n);if dot(n,v)<0.{n= -n;}
 let st=i.st.xy;var base=i.dif;
 let local=rot(p.xz,-i.attr.z);
 let tc=select(vec2f(select(local.x,local.y,abs(i.st.x-0.5)>0.4999),p.y),local,abs(n.y)>0.65);
 let d=length(eye);
 let mip=clamp(log2(max(1.,d*0.39)),0.,9.);
 var spec=0.022;var bump=vec2f(0.);
 if k==10.{
  let mirror=sin(i.attr.z*3.)<0.;
  let lod=clamp(log2(max(1.,d*select(.043,.245,i.attr.y>=3.))),0.,4.35);
  let t=leaves(vec2f(select(st.x,1.-st.x,mirror),st.y),i.attr.y,lod);
  if t.a<.398-.027*lod{discard;}
  let sun=shadow(p,n);
  let edge=max(0.,dot(-v,cam.sun.xyz));
  let crown=smoothstep(0.01,0.76,1.-st.y);
  let needles=select(1.,0.89,i.attr.y==1.);
  let distant=smoothstep(320.,1200.,d);
  let a=sin(i.attr.z*12.);
  let side=dot(normalize(vec3f(v.z,.00001,-v.x)),cam.sun.xyz);
  let wrap=clamp(.81+.198*crown+(st.x-.5)*side*.56+.199*noise(st*vec2f(9.72,13.63)+a),.584,1.21);
  base=t.rgb*wrap*(0.467+0.40*sun+0.14*crown+0.085*a+0.151*edge*edge)*vec3f(1.0+0.055*a,0.98,0.915-0.037*a);
  base=mix(base,base*vec3f(0.605,0.673,0.684)+vec3f(0.012,0.034,0.039),distant)*needles;
  base*=mix(vec3f(1.),vec3f(.636,.716,.853)+sun*vec3f(.432,.113,-.142)+edge*edge*vec3f(.291,.096,.033),cam.sun.w);
  return vec4f(fog(base,p),1.);
 }
 if k==16.&&lattice(st){discard;}
 if k==4.{
  let ray=reflect(-v,n);
  let refl=mix(vec3f(0.182,0.246,0.192),min(sky(ray),vec3f(2.)),smoothstep(-0.085,0.15,ray.y));
  return vec4f(fog(refl,p),0.13+0.6*pow(1.-max(0.,dot(n,v)),3.));
 }
 if k==21.{return vec4f(fog(vec3f(3.76,2.475,1.17),p),1.);}
 if k==31.{
   let reflected=reflect(-v,n);
   let panes=smoothstep(.09,.165,fract(tc.x*.83));
   let skyTint=mix(vec3f(.213,.179,.117),min(sky(reflected),vec3f(1.)),smoothstep(-.27,.179,reflected.y+.153));
   return vec4f(fog(skyTint*(.646+.29*panes),p),1.);
 }
 if k==29.{return vec4f(fog(base*vec3f(1.61,1.36,1.081),p),1.);}
 if k==7.{return vec4f(fog(base*vec3f(1.955,1.67,1.23),p),1.);}
 if k==9.{base=label(st,i.attr.y);}
 if k==30.{
    let fine=noise(p.xz*83.);
    let drag=sin(local.x*25.+.38*sin(local.y*3.8));
    base*=.898+.14*noise(p.xz*1.76)+.20*(fine-.5)+.044*drag;
 }
 if k==11.{
  let q=st-0.5;if length(q)>0.498{discard;}
  let angle=atan2(q.x,-q.y);
  let minHand=rot(q,-cam.extent.w*12.);let hour=rot(q,-cam.extent.w);
  let mark=length(q)>0.383&&cos(angle*12.)>0.984;
  if mark||length(q)>0.47||length(q)<0.041||(abs(minHand.x)<0.012&&minHand.y<=0.&&minHand.y> -0.376)||(abs(hour.x)<0.018&&hour.y<=0.&&hour.y> -0.262){base=vec3f(0.075,0.149,0.119);}
 }
 if k==14.{
   let q=abs(st-.5);
   let mat=max(q.x,q.y*.977);
   base=select(vec3f(.907,.857,.778),vec3f(.165,.095,.047),mat>.467);
   if mat<.413{
     base=coursePrint((st-.5)*vec2f(.986,1.128)+.5,i.attr.y,max(0.,mip-1.))*1.303;
     spec=.068;
   }
 }
 if k==1.||k==5.||k==15.||k==6.{
   let w=textureSampleLevel(wood,repeatTex,tc*vec2f(0.374,0.87),mip).rgb;
   base*=0.526+w*1.009;
   bump=(textureSampleLevel(surf,repeatTex,tc*vec2f(.374,.87),2,mip).rg-.5)*.91;
   if k==5.{base*=0.76+0.24*smoothstep(0.,0.075,fract(tc.y*6.5));}
   if k==6.{base*=0.72+0.29*smoothstep(0.,0.11,fract(tc.x*2.41));}
 }
 // Felt, birch slatwall, gloss walnut, tinted plaster, sports knit and veneer.
 if k==24.{
   let fiber=noise(tc*162.);
   let stitch=sin(tc.x*534.)*cos(tc.y*482.);
   base*=.828+.138*fiber+.058*(noise(tc*27.)-.5)+.058*stitch*(1.-smoothstep(1.4,4.,d));
   spec=.001;
 }
 if k==25.||k==30.{
   let grain=textureSampleLevel(wood,repeatTex,tc*vec2f(.248,1.247),mip).r;
   let units=select(vec2f(.718,.985),vec2f(.22,9.42),k==25.);
   let seam=abs(fract(tc*units)-.5);
   let joint=max(seam.x, seam.y);
   let gap=select(.493,.453,k==25.);
   base*=(.897+grain*.276)*(1.-.39*smoothstep(gap,.5,joint)*(1.-smoothstep(9.,26.,d)));
   spec=.044;
 }
 if k==26.{
   let knot=textureSampleLevel(wood,repeatTex,tc*vec2f(.475,1.455),mip).rgb;
   base*=.604+knot*.817;
   let gloss=pow(1.-clamp(dot(v,n),0.,1.),3.);
   base+=vec3f(.236,.193,.137)*gloss;
   spec=.18;
 }
 if k==27.{
   base*=.865+.084*noise(tc*43.);
   let coving=exp(-abs(p.y-i.attr.y)*3.94)*smoothstep(.15,.59,base.r-base.b);
   base+=vec3f(.414,.264,.137)*coving;
 }
 if k==28.{
   let weave=.961+.074*noise(tc*180.);
   let stripe=smoothstep(.73,.905,cos(tc.y*213.));
   let fleck=smoothstep(.796,.903,noise(tc*98.));
   let pattern=select(0.,stripe*.204,i.attr.y==2.||i.attr.y==5.)+select(0.,fleck*.39,i.attr.y==1.);
   base=mix(base,vec3f(.91,.921,.859),pattern*(1.-smoothstep(3.5,8.,d)))*weave;
   base*=1.+.061*cos(47.*st.x+sin(8.*st.y))*(1.-smoothstep(4.,9.,d));
 }
 if k==32.{
   let hem=length(st-.5);
   let seam=pow(abs(cos(atan2(st.y-.5,st.x-.5)*4.)),52.);
   base*=.934+.084*noise(tc*158.)-.169*seam-.04*hem;
 }
 if k==33.{
   let seam=abs(fract(tc/1.231)-.5);
   let slab=floor(tc/1.231);
   let aggregate=noise(tc*112.)*.149+noise(tc*24.)*.057;
   base*=(.749+hash(slab)*.056+aggregate)*(1.-.41*smoothstep(.492,.5,max(seam.x,seam.y)));
 }
 if k==36.{
   let scuff=noise(tc*6.15+vec2f(.471,.317));
   let clay=noise(tc*59.);
   let brushing=cos(local.x*17.3+sin(local.y*.87)*.7);
   base*=.95+.067*scuff+(.052*(clay-.5)+.007*brushing)*(1.-smoothstep(3.,12.,d));
   spec=.016;
 }
 if k==34.{
   let weave=cos(tc.x*476.)*cos(tc.y*476.);
   base*=.913+.268*weave*(1.-smoothstep(1.3,4.6,d));
   spec=.148;
 }
 if k==35.{
   base*=.59+.61*noise(tc*109.)+.322*noise(tc*37.);
   spec=.169;
 }
 if k==23.{
   let grains=textureSampleLevel(wood,repeatTex,tc*1.027,mip+.45).rgb;
   let chips=noise(floor(tc*72.)*.83);
   base*=.274+grains*.873+chips*.381;
 }
 if k==22.{
   let uv=tc*vec2f(.322,.399);
   let boards=textureSampleLevel(surf,repeatTex,uv,0,mip).rgb;
   bump=(textureSampleLevel(surf,repeatTex,uv,1,mip).rg-.5)*.986;
   base*=.209+boards*1.53;spec=.106;
 }
 if k==17.{
   let brick=textureSampleLevel(surf,repeatTex,tc*.555,4,mip).rgb;
   base*=.352+1.43*brick;
 }
 if k==18.{
    let w=textureSampleLevel(wood,repeatTex,tc.yx*vec2f(0.436,0.737),mip).rgb;
    base*=0.63+w*0.77;
    base*=1.-0.251*(1.-smoothstep(0.,0.111,fract(tc.x*5.4)))*(1.-smoothstep(24.,72.,d));
 }
 if k==19.{
    let loom=tc*vec2f(4.,4.);
    let diamond=abs(fract(loom.x+loom.y)-0.5)+abs(fract(loom.x-loom.y)-0.5);
    let motif=abs(sin(tc.x*9.73+i.attr.y)+cos(tc.y*12.71));
    base=mix(base,vec3f(.823,.728,.552),.268*smoothstep(.69,.75,diamond)+.14*motif);
    base*=.83+.19*noise(tc*139.);
 }
 if k==20.{
    let reel=cam.eye.w*.089+i.attr.y;
    let q=st;
    let still=coursePrint(q,floor(reel),0.);
    let next=coursePrint(q,floor(reel)+1.,0.);
    var display=mix(still,next,smoothstep(.875,.999,fract(reel)));
    if q.y>.822 && q.y<.945 && q.x>.048 && q.x<.459{
       display=label((q-vec2f(.048,.822))/vec2f(.411,.123),1.);
    }
    return vec4f(display*vec3f(1.108,1.17,1.214)+.027,1.);
 }
 if k==3.{
   base*=.35+1.25*textureSampleLevel(stone,repeatTex,tc*.76,mip).rgb;
   bump=(textureSampleLevel(surf,repeatTex,tc*.76,3,mip).rg-.5)*1.36;
 }
 if dot(bump,bump)>0.000001{
   let axis=vec3f(cos(i.attr.z),0,sin(i.attr.z));
   let tangent=select(axis,vec3f(-axis.z,0,axis.x),abs(dot(axis,n))>.75);
   let across=normalize(cross(n,tangent));
   n=normalize(n+(cross(across,n)*bump.x+across*bump.y)*(1.-smoothstep(17.,57.,d)));
 }
 if k==2.{spec=0.235;}
 if k==8.{
    base*=0.916+0.135*noise(tc*177.);
    if n.y>0.98 && d<16.{
      let pattern=abs(fract((local.x+local.y)*3.15)-0.5)+abs(fract((local.x-local.y)*3.15)-0.5);
      base*=0.916+0.126*smoothstep(0.39,0.45,pattern);
    }
 }
 let vis=shadow(p,n);let sun=cam.sun.xyz;
 let diffuse=max(0.,dot(n,sun))*vis;
 let hemi=n.y*.135+.591;
 let halfV=normalize(sun+v);
 let fresnel=pow(1.-clamp(dot(v,halfV),0.,1.),5.);
 let shine=pow(max(dot(n,halfV),0.),select(26.,87.,k==2.||k==22.))*(spec+fresnel*.326)*vis;
 var color=base*(skylight()*hemi+diffuse*sunshine()*.842*cam.fit.x)+sunshine()*shine;
 if k==2.{color+=mix(vec3f(.142,.11,.081),sky(reflect(-v,n)),.52)*(.096+.32*pow(1.-abs(dot(v,n)),3.));}
 if d<22.{
    var light=0.;
    for(var j=0;j<12;j++){
      let bulb=cam.bulbs[j];if bulb.w==0.{break;}
      let dp=bulb.xyz-p;let dst=dot(dp,dp);
      light+=bulb.w*(.178+max(0.,dot(n,normalize(dp))))*(1.-smoothstep(3.,15.,dst))/(.67+dst);
    }
    let fill=1.-smoothstep(10.,22.,d);
    color+=base*vec3f(1.79,1.297,.819)*min(light,1.19)*fill;
    let bounce=vec3f(1.018,0.926,0.794)*(.066+.043*cam.sun.w+.064*max(-n.y,0.));
    color+=base*bounce*(1.-vis)*fill;
 }
 if k>=24.&&k<=30.{
   let warm=vec3f(1.06,.987,.923);
   let level=select(select(.166,.092,k==24.||k==27.),.279,k==28.||k==25.);
   color+=base*warm*level*(1.-cam.sun.w*.285);
   if k==26.{
     let r=reflect(-v,n);
     color+=vec3f(.842,.637,.436)*pow(max(0.,r.y),9.)*.112;
   }
 }
 if k==32.{color+=base*vec3f(.29,.117,.071)*cam.sun.y;}
 if k==9.||k==11.{color=base*(0.844+0.25*diffuse);}
 return vec4f(fog(color,p),1.);
}
@vertex fn terrainV(@location(0) p:vec3f,@location(1) n:vec3f)->Vary{
 var o:Vary;o.p=p;o.n=n;o.clip=project(p);return o;
}
// Blend three independently translated samples on an oblique triangular grid.
// A common translation at each shared vertex keeps neighbouring cells continuous.
fn organic(tex:texture_2d<f32>,uv:vec2f,mip:f32)->vec3f{
 let lattice=vec2f(uv.x-.57735*uv.y,1.1547*uv.y)*.776;
 let f=fract(lattice);let flip=f.x+f.y>1.;
 let root=floor(lattice)+select(vec2f(0.),vec2f(1.),flip);
 let axis=select(1.,-1.,flip);
 let b=root+vec2f(axis,0.);let c=root+vec2f(0.,axis);
 let q=select(f,1.-f,flip);
 let raw=vec3f(1.-q.x-q.y,q);
 let weights=raw*raw/(dot(raw,raw)+.000001);
 let a0=textureSampleLevel(tex,repeatTex,uv+vec2f(hash(root),hash(root+12.71)),mip).rgb;
 let a1=textureSampleLevel(tex,repeatTex,uv+vec2f(hash(b),hash(b+12.71)),mip).rgb;
 let a2=textureSampleLevel(tex,repeatTex,uv+vec2f(hash(c),hash(c+12.71)),mip).rgb;
 return a0*weights.x+a1*weights.y+a2*weights.z;
}
@fragment fn terrainF(i:Vary)->@location(0) vec4f{
 let p=i.p;let d=distance(p,cam.eye.xyz);let n=normalize(i.n);
 let uv=(p.xz+vec2f(300,556))/1336.;
 let inside=min(min(uv.x,uv.y),min(1.-uv.x,1.-uv.y));
 let fine=vec2f(noise(p.xz*10.),noise(p.zx*7.41))-0.5;
 let map=textureSampleLevel(chart,linear,uv+fine*0.00015,0.);
 let cell=textureLoad(chart,clamp(vec2i(uv*3072.+fine*0.78),vec2i(0),vec2i(3071)),0);
 var k=round(cell.r*12.75);
 if k<4. && k!=0. && map.r<.043{k=0.;}
 let sunny=max(dot(n,cam.sun.xyz),0.);
 let vis=shadow(p,n);
 let mip=clamp(log2(max(1.,d*0.26)),0.,9.);
 var base=vec3f(0.302,0.406,0.205);
 if inside<0. || d>1600. {
    // Vary geology with aspect and treeline. The tilted projection keeps
    // rock bands readable even on near-vertical faces.
    let m=organic(slope,p.xz*.0057,clamp(mip-5.9,0.,7.));
    let tc=vec2f(p.x*.82+p.z*.604,p.y*1.81+p.z*.22-p.x*.19);
    let r=organic(stone,tc*.0043,clamp(mip-5.88,0.,8.));
    let cover=cloud(p.xz*.0021+tc*.00061);
    let tree=textureSampleLevel(slope,repeatTex,p.xz*0.0182,clamp(mip-4.61,0.,8.)).g;
    let line=smoothstep(840.,1250.,p.y+cover*188.+m.r*116.);
    let rock=smoothstep(.16,.35,1.-n.y+.167*(cover-.32)+line*.31+.148*(r.r-.5));
    let meadow=smoothstep(.504,.742,cover+.39*(tree-.384)+n.z*.109);
    let spruce=mix(vec3f(.074,.148,.115),vec3f(.217,.317,.174),smoothstep(.255,.611,tree));
    base=mix(spruce,vec3f(.54,.538,.308),meadow)*(.411+1.32*m);
    // The 2024 RGB+NIR cover survey uses the same east/south metre frame
    // as the elevation rings. Its snow ribbons mark summer openings.
    let km=(p.xz+vec2f(4000.,2000.))/8000.;
    let coverData=textureSampleLevel(surf,linear,clamp(km,vec2f(.001),vec2f(.999)),6,0.).rgb;
    let valid=select(0.,coverData.b,all(km>vec2f(0.))&&all(km<vec2f(1.)));
    let oxide=smoothstep(.074,.52,coverData.r)*valid;
    let piste=smoothstep(.08,.55,coverData.g)*valid;
    let strata=0.83+0.155*sin(p.y*.057+dot(p.xz,vec2f(.006,.014))+r.g*4.);
    let mineral=mix(vec3f(.842,.788,.709),vec3f(.942,.771,.649),smoothstep(.33,.729,cover));
    base=mix(base,(.163+r*1.061)*mineral*strata,rock);
    let bedding=.89+.085*sin(p.y*.49+.118*p.x+.26*p.z+2.8*r.g)+.091*(tree-.5);
    base=mix(base,vec3f(.735,.383,.248)*(.413+r*1.18)*bedding,oxide*.91);
    base=mix(base,vec3f(.52,.573,.307)*(.657+.955*m),piste*.87);
    base=mix(base,vec3f(.904,.927,.95),smoothstep(1525.,1753.,p.y+cover*208.)*smoothstep(.582,.95,n.y));
    let canopy=.834+.31*tree+.116*(noise(p.xz*.153)-.5);
    let cloudShade=.593+.407*smoothstep(.343,.659,noise(p.xz*.00146+17.)+cover*.162);
    let horizon=(skylight()*(.342+.103*n.y)+1.132*sunshine()*sunny*cloudShade)*canopy;
    return vec4f(fog(base*horizon,p),1.);
 }
 if k==9.{
    if cam.look.w>0.{discard;}
    let wave=vec2f(noise(p.xz*vec2f(1.3,9.3)+cam.eye.w*0.468),noise(p.xz*vec2f(2.9,17.7)-cam.eye.w*0.55))-0.5;
    let t=i.clip.xy/cam.extent.xy+wave*vec2f(0.008,0.017);
    let ray=normalize(p-cam.eye.xyz);
    let id=round(cell.g*255.)-96.;
    let layer=select(0,1,id==cam.mirrors.y);
    let amount=select(0.,cam.mirrors[2+layer],id==cam.mirrors[layer]);
    var reflected=vec3f(0.);
    if amount>0.{
       reflected=textureSampleLevel(waterView,linear,clamp(t,vec2f(0.001),vec2f(0.999)),layer,0.).rgb;
    }
    if amount<1.{
       let r=reflect(ray,normalize(vec3f(wave.x*.085,1.,wave.y*.116)));
       let environment=mix(vec3f(.118,.177,.124),sky(r),smoothstep(.0,.26,r.y));
       reflected=mix(environment,reflected,amount);
    }
    let shore=1.-smoothstep(0.48,0.974,map.b);
    let weight=clamp(0.169+0.747*pow(1.-abs(ray.y),3.),0.192,0.864)*(1.-.56*shore);
    let gravel=textureSampleLevel(stone,repeatTex,p.xz*0.533+wave*.027,mip).rgb;
    let lake=mix(vec3f(.055,.196,.175),gravel*vec3f(.716,.733,.489),shore*.76);
    let spec=pow(max(dot(reflect(ray,normalize(vec3f(wave.x*0.092,1.,wave.y*0.19))),cam.sun.xyz),0.),360.);
    return vec4f(mix(lake*(0.583+sunny*vis),reflected,weight)+sunshine()*spec*2.127+wave.y*.028,1.);
 }
 let field=organic(grass,p.xz*.24,mip);
 let grassDetail=dot(field,vec3f(0.25,0.6,0.15));
 let mowing=p.x*.695+p.z*.429+1.57*sin(p.z*.028)+1.11*sin(p.x*.02);
 let sweep=sin(mowing)+.41*sin(p.z*.757-p.x*.367);
 let nap=.37+.63*abs(dot(normalize(cam.eye.xyz-p),normalize(vec3f(.72,.02,.46))));
 let mask=.746+.313*noise(p.xz*.087)+.131*noise(p.xz*.713)+.083*noise(p.xz*10.217);
 if k==0.{
   let dry=smoothstep(.541,.765,map.g+noise(p.xz*.289)*.098);
   base=mix(base,vec3f(.617,.526,.294),dry*.834);
   base*=.967+.133*noise(p.xz*1.29);
 }
 if k==1.{base=vec3f(.334,.465,.216)*(1.+.081*sweep*nap);}
 if k==2.{base=vec3f(0.362,0.514,0.247)*(1.+0.059*sin(p.x*2.5));}
 if k==3.{base=vec3f(0.439,0.562,0.319)*(1.+0.028*sin(p.z*2.641));}
 if k<4.{
    if map.r<.216{
      let cut=smoothstep(.006,.104,map.r);
      let border=mix(vec3f(.296,.393,.194),vec3f(.339,.468,.226),cut);
      base=mix(border,base,smoothstep(0.,.48,abs(fract(map.r*12.75)-.5)));
    }
    base*=mask*(0.839+0.338*map.g)*mix(0.611+grassDetail*1.003,1.,select(0.01,0.33,k>0.));
    base=mix(base,vec3f(0.38,0.383,0.21),map.b);
 }else{
    base=vec3f(0.345,0.339,0.321);
    if k==4.{
       let groove=sin(86.*p.x+45.*p.z+5.26*noise(p.xz*.79));
       let grain=noise(p.xz*83.)-.5;
       let firm=smoothstep(.234,.311,map.r);
       base=mix(vec3f(.548,.455,.314),vec3f(.937,.835,.655),firm);
       base*=1.+(.045*groove+.169*grain)*(1.-smoothstep(2.,10.,distance(p,cam.eye.xyz)));
    }
    if k==5.{
       let gravel=noise(p.xz*47.6);
       let dry=.77+.26*noise(p.xz*.413)+.14*(gravel-.48);
       base=vec3f(.766,.731,.645)*dry;
    }
    if k==7.{base=vec3f(0.464,0.46,0.435);}
    if k==10.{
       let chips=noise(p.xz*24.)*.35+noise(p.zx*7.)*.65;
       base=mix(vec3f(.374,.332,.292),vec3f(.727,.668,.559),smoothstep(.24,.76,chips));
       base*=1.-.46*smoothstep(.02,.55,map.b);
    }
    if k==8.{base=vec3f(0.255,0.379,0.319);}
    base*=0.713+0.584*textureSampleLevel(stone,repeatTex,p.xz*0.27,mip).rgb;
 }
 base*=1.+(noise(p.xz*3.1)-0.5)*0.067;
 let softness=.787+.213*smoothstep(.301,.667,noise(p.xz*.0047+.724));
 let obscured=textureSampleLevel(crowns,linear,uv,0.).r;
 let lit=base*(skylight()*.533*(1.-.723*obscured)+sunshine()*(sunny+.074*cam.sun.w)*vis*softness);
 return vec4f(fog(lit,p),1.);
}

// The two triangles match the survey mesh and the CPU collision interpolant.
fn groundHeight(p:vec2f)->f32{
 let cell=clamp(p*.5+vec2f(250.,378.),vec2f(100.),vec2f(767.999));
 let i=vec2i(cell);let f=fract(cell);
 let a=f32(textureLoad(terrainHeight,i,0).r);
 let b=f32(textureLoad(terrainHeight,i+vec2i(1,0),0).r);
 let c=f32(textureLoad(terrainHeight,i+vec2i(0,1),0).r);
 let d=f32(textureLoad(terrainHeight,i+vec2i(1,1),0).r);
 return select(d*(f.x+f.y-1.)+c*(1.-f.x)+b*(1.-f.y),a*(1.-f.x-f.y)+b*f.x+c*f.y,f.x+f.y<=1.)/24.-450.;
}
struct Strand{
 @builtin(position) clip:vec4f,@location(0) p:vec3f,@location(1) color:vec3f,
}
@vertex fn bladeV(@builtin(vertex_index) vertex:u32,@builtin(instance_index) id:u32)->Strand{
 var o:Strand;
 let count=select(224u,152u,cam.fit.w>=2.);
 let spacing=.088;
 let grid=floor(cam.eye.xz/spacing)+vec2f(f32(id%count),f32(id/count))-f32(count)*.5;
 let seed=hash(grid);let jitter=hash(grid.yx+32.);
 let p=(grid+vec2f(seed,jitter))*spacing;
 let radial=distance(p,cam.eye.xz)/(spacing*f32(count)*.49);
 let uv=(p+vec2f(300,556))/1336.;
 let mask=textureLoad(chart,vec2i(uv*3072.),0);
 let k=round(mask.r*12.75);
 if k>1. || radial>=1. || any(uv<vec2f(0.)) || any(uv>=vec2f(1.)){
   o.clip=vec4f(-3.,0.,0.,1.);return o;
 }
 let y=groundHeight(p);
 let pos=vertex%3u;
 let tip=select(0.,1.,pos==2u);
 let tuft=.58+.53*noise(p*.849);
 let size=(1.-smoothstep(.62,1.,radial))*select((.033+seed*.082)*tuft,.018,k==1.);
 let side=select(cam.right.xz,vec2f(-cam.right.z,cam.right.x),vertex>=3u);
 let wind=sin(cam.eye.w*1.69+p.x*.89+p.y*.73)*.114;
 let offset=side*select(select(-.131,.131,pos==1u),jitter-.5,pos==2u)+vec2f(wind,.077)*tip;
 let q=p+offset*size;
 o.p=vec3f(q.x,y+tip*size-.008,q.y);o.clip=project(o.p);
 let blade=mix(vec3f(.234,.336,.139),vec3f(.529,.492,.23),mask.g*.486+.226*jitter);
 o.color=blade*(.577+.273*seed+.485*tip);
 return o;
}
@fragment fn bladeF(i:Strand)->@location(0) vec4f{
 let vis=shadow(i.p,vec3f(0.,1.,0.));
 let obscured=textureSampleLevel(crowns,linear,(i.p.xz+vec2f(300,556))/1336.,0.).r;
 return vec4f(i.color*(skylight()*.513*(1.-.723*obscured)+sunshine()*vis*(.263+.718*cam.sun.y)),1.);
}

// Ground-registered anisotropic Gaussian footprints, never collision geometry.
// The first 256 points per tile are resident. The second layer fades at range.
struct FieldPoint {
 @builtin(position) clip:vec4f,
 @location(0) pos:vec3f,
 @location(1) uv:vec2f,
 @location(2) color:vec4f,
}
override fieldDebug:bool=false;
override fineLayer:bool=false;
@vertex fn fieldV(@builtin(vertex_index) v:u32,@location(0) xz:vec2f,@location(1) rgba:vec4f)->FieldPoint{
 var o:FieldPoint;
 let q=array<vec2f,6>(vec2f(-1,-1),vec2f(1,-1),vec2f(-1,1),vec2f(-1,1),vec2f(1,-1),vec2f(1,1))[v];
 let delta=distance(cam.eye.xz,xz);
 let limit=select(102.,76.,cam.fit.w>=2.);
 let fade=1.-smoothstep(select(77.,limit*.22,fineLayer),select(105.,limit*.51,fineLayer),delta);
 let pebble=rgba.a<.2;
 let flower=rgba.a>.82;
 let h=select(.041+.33*rgba.a,.028,pebble);
 let radius=select(.042+h*.29,.049,flower);
 let root=groundHeight(xz);
 let center=vec3f(xz.x,root,xz.y);
 let right=cam.right.xyz*radius;
 let up=select(vec3f(0.,h*.64,0.),vec3f(-cam.right.z,.12,cam.right.x)*radius,pebble);
 let lift=select(h*.43,select(.012,.216,flower),pebble||flower);
 o.pos=center+vec3f(0.,lift,0.)+right*q.x+up*q.y*select(1.,.29,flower);
 o.clip=project(o.pos);o.uv=q;
 let ink=select(rgba.rgb,select(vec3f(0.,1.,.8),vec3f(1.,.16,.1),fineLayer),fieldDebug);
 o.color=vec4f(ink,fade*select(.68,1.,flower));return o;
}
@fragment fn fieldF(i:FieldPoint)->@location(0) vec4f{
 let alpha=i.color.a*max(0.,exp(-3.9*dot(i.uv,i.uv))-.021);
 if alpha<.007{discard;}
 let lit=skylight()*.493+sunshine()*shadow(i.pos,vec3f(0,1,0))*(.261+.693*cam.sun.y);
 return vec4f(fog(i.color.rgb*lit,i.pos),alpha);
}
