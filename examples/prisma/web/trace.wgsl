// Prisma compute/common + transport + Studio, adapted to Flint's native MAX
// packet. HEADER, NODE, TRI, MATERIAL and LIGHT come from accel.mojo.
@group(0) @binding(0) var<storage,read> scene: array<f32>;
@group(0) @binding(1) var<uniform> params: array<vec4f,6>;
@group(0) @binding(2) var<storage,read_write> sums: array<vec4f>;
@group(0) @binding(3) var screen: texture_storage_2d<rgba8unorm,write>;
const PI = 3.141592653589793;
const EPS = 0.001;
const FAR = 1e15;
const MISS = 0xffffffffu;
const FLOOR = 0xfffffffeu;
var<private> rng: u32;
fn param(k:u32) -> f32 { return params[k/4u][k%4u]; }
fn camera(k:u32) -> vec3f { return vec3f(param(k),param(k+1u),param(k+2u)); }
fn v(k:u32) -> vec3f { return vec3f(scene[k],scene[k+1u],scene[k+2u]); }
fn unit(a:vec3f) -> vec3f { return a*inverseSqrt(max(1e-30,dot(a,a))); }
fn area(x:f32, y:f32) -> f32 { return x*x/max(1e-20,x*x+y*y); }
fn ease(a:f32,b:f32,x:f32) -> f32 { let t=saturate((x-a)/(b-a)); return t*t*(3-2*t); }
fn rand() -> f32 {
  rng=rng*747796405u+2891336453u;
  let r=((rng>>((rng>>28u)+4u))^rng)*277803737u;
  return f32(((r>>22u)^r)>>8u)*(1.0/16777216.0);
}
fn triangles() -> u32 { return HEADER+NODE*u32(scene[13]); }
fn panorama() -> u32 { return triangles()+TRI*u32(scene[28]); }
struct Hit { t:f32, tri:u32, u:f32, w:f32, n:vec3f }
fn acceptPlane(h:ptr<function,Hit>,o:vec3f,d:vec3f,t:f32,n:vec3f,front:vec3f) {
  if t<=EPS || t>=(*h).t {return;}
  let p=o+d*t;
  if scene[34]>0 {
    if abs(p.z*front.x-p.x*front.z)>scene[17] || dot(p,front)>scene[17] {return;}
  } else if dot(p.xz,p.xz)>scene[17]*scene[17] {return;}
  *h=Hit(t,FLOOR,0,0,n);
}
fn ground(h:ptr<function,Hit>,o:vec3f,d:vec3f) {
  let front=vec3f(scene[31],0,scene[32]);
  let curve=scene[34];
  let x= -dot(o,front)-scene[33];
  let dx= -dot(d,front);
  if o.y>0 && d.y< -1e-6 {
    let t= -o.y/d.y;
    if curve==0 || x+t*dx<=0 {acceptPlane(h,o,d,t,vec3f(0,1,0),front);}
  }
  if curve==0 {return;}
  if dx>1e-6 {
    let t=(curve-x)/dx;
    if o.y+t*d.y>=curve {acceptPlane(h,o,d,t,front,front);}
  }
  let y=o.y-curve;
  let a=dx*dx+d.y*d.y;
  let c=x*dx+y*d.y;
  let det=c*c-a*(x*x+y*y-curve*curve);
  if a>1e-10 && det>=0 {
    let t=(sqrt(det)-c)/a;
    let u=x+dx*t; let w=y+d.y*t;
    if u>=0 && w<=0 {acceptPlane(h,o,d,t,unit(front*u-vec3f(0,w,0)),front);}
  }
}
fn trace(o:vec3f,d:vec3f,limit:f32,shadow:bool) -> Hit {
  var h=Hit(limit,MISS,0,0,vec3f(0));
  if scene[17]>0 {ground(&h,o,d);}
  let rd=1.0/select(d,vec3f(1e-20),abs(d)<vec3f(1e-20));
  var k=0u;
  while k<u32(scene[13]) {
    let i=HEADER+NODE*k;
    let a=(v(i)-o)*rd;
    let b=(v(i+3u)-o)*rd;
    let lo=min(a,b); let hi=max(a,b);
    if max(max(lo.x,lo.y),max(EPS,lo.z))>min(min(hi.x,hi.y),min(h.t,hi.z)) {
      k=u32(scene[i+6u]); continue;
    }
    k++;
    let first=u32(scene[i+7u]);
    let end=first+u32(scene[i+8u]);
    for (var j=first;j<end;j++) {
      let t=triangles()+j*TRI;
      let e=v(t+3u); let f=v(t+6u); let g=cross(d,f);
      let det=dot(e,g);
      if abs(det)<1e-10 {continue;}
      let s=o-v(t); let u=dot(s,g)/det;
      if u<0 || u>1 {continue;}
      let q=cross(s,e); let w=dot(d,q)/det;
      if w<0 || u+w>1 {continue;}
      let dist=dot(f,q)/det;
      if dist>EPS && dist<h.t {
        h=Hit(dist,t,u,w,vec3f(0));
        if shadow {return h;}
      }
    }
  }
  if h.tri<FLOOR {
    h.n=unit(v(h.tri+9u)*(1-h.u-h.w)+v(h.tri+12u)*h.u+v(h.tri+15u)*h.w);
  }
  return h;
}

fn bell(x:f32)->f32 {return exp(-x*x);}
fn atelier(mode:u32,origin:vec3f,d:vec3f)->vec3f {
  let o=origin*0.01;
  if mode==4 && d.z < -0.1 {
    let p=o+d*((-3.5-o.z)/d.z);
    let uv=fract(p.xy*2);
    if min(uv.x,uv.y)<0.082 {return vec3f(0.008);}
    return mix(vec3f(0.057,0.30,0.43),vec3f(1,0.56,0.15),ease(-0.08,0.08,p.x));
  }
  let rear=ease(0.45,0.69,-d.z);
  let q=o+d*((-4-o.z)/min(-0.12,d.z));
  let glow=bell((q.x+1.4)/3.25)*bell((q.y-1.15)/3.7)*(1-0.62*ease(-0.55,1.25,q.x-0.61*q.y));
  var wall=vec3f(0.047,0.014,0.009)+vec3f(1.48,0.91,0.44)*glow;
  var ground=vec3f(0.49,0.261,0.142);
  var tint=vec3f(1,0.32,0.015);
  var rim=vec3f(0.87,0.46,0.195);
  if mode==3 {
    wall=vec3f(0.008,0.015,0.034)+vec3f(0.077,0.166,0.225)*glow;
    ground=vec3f(0.029,0.048,0.067);
  } else if mode==2 {
    wall=vec3f(0.006,0.018,0.039)+vec3f(0.47,0.88,1.15)*glow;
    ground=vec3f(0.072,0.162,0.225);
    tint=vec3f(0.02,0.39,0.71);
    rim=vec3f(0.23,0.59,1.05);
  }
  let flags=vec3f(0.015,0.014,0.016)+vec3f(0.38,0.32,0.25)*ease(0.25,1,d.y);
  var result=mix(flags,wall,rear);
  if d.y < -0.0001 && o.y>=0 {
    let p=o-d*(o.y/d.y);
    let r2=dot(p.xz,p.xz);
    let shadow=bell(p.x/1.48)*bell(p.z/0.96);
    let edge=max(abs(p.x)-0.89,abs(p.z)-0.39);
    let contact=(1-ease(-0.1,0.3,edge))*select(0.84,0.1,mode==3);
    if mode!=3 {
      ground+=tint*(bell((p.x-0.13)/1.1)*bell((p.z-0.64)/0.39));
      if r2<60 {ground*=1+0.018*noise(p*98)+0.012*noise(p*31);}
    }
    ground*=(1-0.63*shadow)*(1-contact)*(1-0.49*ease(-0.5,1.25,p.x+0.54*p.z));
    result=mix(result,ground,ease(60,5,r2));
  }
  if mode<=2 && dot(o,o)<40 {result+=rim*(rear*bell((q.x+0.45)/1.4)*bell((q.y-0.15)/0.84));}
  return result;
}

fn sky(origin:vec3f,d:vec3f,primary:bool) -> vec4f {
  let w=u32(scene[29]); let h=u32(scene[30]);
  if w>0 {
    let x=u32(fract((atan2(d.x,d.z)-scene[20])/(2*PI)+0.5)*f32(w))%w;
    let y=min(h-1u,u32(acos(clamp(d.y,-1.0,1.0))*f32(h)/PI));
    let c=v(panorama()+3u*(y*w+x));
    return vec4f(c*scene[19],dot(c,vec3f(.2126,.7152,.0722))*scene[35]);
  }
  if scene[36]>0 {return vec4f(atelier(u32(scene[36]),origin,d)*scene[19],0);}
  let bg=v(25);
  if scene[16]!=0 || primary {return vec4f(bg*scene[19],0);}
  return vec4f(vec3f(.009,.012,.021)+vec3f(.16,.18,.22)*saturate(d.y+.22)+bg*(.25+1.6*saturate(.44-d.z)),0);
}
fn envDirection() -> vec3f {
  let w=u32(scene[29]); let h=u32(scene[30]);
  let start=panorama()+3u*w*h;
  let q=rand();
  var lo=0u; var hi=w*h-1u;
  while hi>lo {
    let mid=(hi+lo)/2u;
    if scene[start+mid]<=q {lo=mid+1u;} else {hi=mid;}
  }
  let y=lo/w;
  let a=((f32(lo%w)+rand())/f32(w)-.5)*2*PI+scene[20];
  let c=mix(cos(PI*f32(y)/f32(h)),cos(PI*f32(y+1u)/f32(h)),rand());
  let r=sqrt(max(0.0,1-c*c));
  return vec3f(r*sin(a),c,r*cos(a));
}

fn corner(p:vec3i) -> f32 {
  var x=(u32(p.x)*73856093u) ^ (u32(p.y)*19349663u) ^ (u32(p.z)*83492791u);
  x=(x^(x>>16u))*0x7feb352du;
  x=(x^(x>>15u))*0x846ca68bu;
  return f32((x^(x>>16u))>>8u)*(2.0/16777216.0)-1;
}
fn field(p:vec3f) -> vec4f {
  let q=vec3i(floor(p)); let d=fract(p); let t=d*d*(3-2*d);
  let a=corner(q); let b=corner(q+vec3i(1,0,0));
  let c=corner(q+vec3i(0,1,0)); let e=corner(q+vec3i(1,1,0));
  let f=corner(q+vec3i(0,0,1)); let g=corner(q+vec3i(1,0,1));
  let h=corner(q+vec3i(0,1,1)); let l=corner(q+vec3i(1));
  let r=mix(vec4f(a,c,f,h),vec4f(b,e,g,l),t.x);
  let base=mix(r.x,r.y,t.y); let top=mix(r.z,r.w,t.y);
  let grad=6*d*(1-d)*vec3f(mix(mix(b-a,e-c,t.y),mix(g-f,l-h,t.y),t.z),mix(r.y-r.x,r.w-r.z,t.z),top-base);
  return vec4f(grad,mix(base,top,t.z));
}
fn noise(p:vec3f) -> f32 {return field(p).w;}
fn texel(at:u32,p:vec3f,plane:u32,scale:f32) -> vec3f {
  let w=u32(scene[at]); let h=u32(scene[at+1u]);
  let uv=fract(.5+vec2f(select(p.x,p.y,plane==2u),-select(p.z,p.y,plane==0u))/scale)*vec2f(f32(w),f32(h))-.5;
  let delta=fract(uv);
  let start=vec2u(vec2i(floor(uv))+vec2i(i32(w),i32(h)));
  var result=vec3f(0);
  for(var j=0u;j<2u;j++) {
    for(var i=0u;i<2u;i++) {
      let k=at+2u+3u*(((start.y+j)%h)*w+(start.x+i)%w);
      result+=v(k)*select(1-delta.x,delta.x,i!=0u)*select(1-delta.y,delta.y,j!=0u);
    }
  }
  return result;
}

struct Finish { color:vec3f, f0:vec3f, ax:f32, ay:f32, spec:f32, n:vec3f, t:vec3f, b:vec3f }
fn finish(k:u32,p:vec3f,normal:vec3f,tri:u32) -> Finish {
  var col=v(k); var n=normal;
  let metal=scene[k+3u]; let coat=scene[k+7u];
  var rough=scene[k+4u]; let grain=scene[k+6u];
  let pattern=u32(scene[k+9u]);
  var x=vec3f(1,0,0); var y=vec3f(0,1,0);
  if tri<FLOOR {x=v(tri+29u); y=v(tri+32u);}
  let z=cross(x,y);
  let plane=u32(scene[k+11u]);
  let start=panorama()+4u*u32(scene[29])*u32(scene[30]);
  for(var i=0u;i<3u;i++) {
    let key=k+13u+i*2u;
    if scene[key]<=0 {continue;}
    let m=texel(start+u32(scene[key])-1u+65536u*u32(scene[key+1u]),p,plane,scene[k+10u]);
    if i==0u {
      col=select(col*m,mix(col,m,ease(0,.16,dot(n,z))),pattern==6u);
    } else if i==1u {rough=m.x;}
    else {
      let a=select(x,y,plane==2u); let b=select(z,y,plane==0u);
      let t=unit(a-n*dot(n,a));
      if dot(t,t)>.99 {
        let c=cross(n,t); let q=m*2-1;
        n=unit(t*q.x+select(c,-c,dot(c,b)<0)*q.y+n*max(.01,q.z));
      }
    }
  }
  var bump=vec3f(0);
  if pattern==1u {
    let warp=noise(p*vec3f(.085,.014,.085));
    let ring=length(p.xz+vec2f(6,2))+.95*warp+.3*noise(p*.17);
    let stripe=.5+.5*cos(5.7*ring);
    let pore=field(p*vec3f(6,.36,6)); let g=noise(p*vec3f(1.5,.037,1.5));
    col*=clamp(1+.52*g+.34*warp-.38*stripe*stripe-.56*ease(.25,.74,pore.w),.18,1.8);
    rough+=.06*(g+pore.w); bump=pore.xyz*vec3f(.023,.002,.023);
  } else if pattern==2u {
    rough+=.045*noise(p*vec3f(.03,9,9))+.024*noise(p*.26);
    bump=field(p*vec3f(.11,10,10)).xyz*vec3f(.0001,.0022,.0022);
  } else if pattern==3u {
    let g=field(p*1.6); rough+=.02*g.w; bump=.006*g.xyz;
  } else if pattern==4u {
    let r=length(p.xz); let a=.85*exp(-r*.08)+.22*noise(p*.13);
    let q=vec3f(cos(a)*p.x+sin(a)*p.z,p.y,cos(a)*p.z-sin(a)*p.x);
    let g=field(p*7.5);
    let m=.5*noise(q*.26)+.24*noise(q*.67)+.13*noise(p*2.3)+.11*g.w;
    let hue=saturate(.56+.7*m-.42*ease(22,26,r)-.6*(1-ease(1,4,r)));
    col*=vec3f(.24,.11,.05)+vec3f(1.01,1.45,1.25)*hue;
    rough=.14+.28*hue; bump=g.xyz*.031+field(q*.88).xyz*.034;
  } else if pattern==5u {
    let g=field(p*vec3f(2.9,.38,2.9)); col*=1+.53*g.w; bump=g.xyz*.042;
  } else if pattern==6u {
    let g=field(p*.45); col*=1+.025*g.w; bump=g.xyz*.025;
  } else if pattern==7u {
    col=vec3f(.012,.036,.19)+vec3f(.008,.484,.43)*ease(-240,250,p.y);
  } else if pattern==8u {
    col*=1+.056*noise(p*2.85);
  } else if pattern==9u {
    col*=.96+.04*noise(p*2.95);
  } else if grain>0 {
    let q=p*vec3f(.41,.025,.41);
    col*=1+grain*(.45*noise(q)+.28*noise(q*2.2)+.18*sin(length(q.xz)*17+noise(q)*6));
  }
  if tri==FLOOR && scene[18]>0 {
    let q=p*.0145;
    let vein=q.x+.61*q.z+.67*noise(q)+.28*noise(q*3.6)+.09*noise(q*11)+.024*noise(q*48);
    let line=abs(fract(vein*.36)-.5);
    col*=1-.32*exp(-line*line/.001024)-.32*exp(-line*line/.000036)+.09*noise(q*2)+.03*noise(q*28);
    bump=field(q*57).xyz*.004;
  }
  n=unit(n+x*bump.x+y*bump.y+z*bump.z);
  col=saturate(col); rough=saturate(rough*param(17));
  let f=mix(vec3f(.04),col,metal);
  let alpha=max(.003,rough*rough*(1-.55*coat));
  let aspect=sqrt(1-.9*scene[k+8u]);
  let axis=select(x,y,abs(dot(n,y))<.999);
  let t=unit(axis-n*dot(n,axis));
  return Finish(col*(1-metal),f+(1-f)*(.04*coat),alpha*aspect,alpha/aspect,.24+.76*metal,n,t,cross(n,t));
}
fn smith(m:Finish,r:vec3f,z:f32) -> f32 {
  let x=dot(m.t,r)*m.ax; let y=dot(m.b,r)*m.ay;
  return 2*z/(z+sqrt(x*x+y*y+z*z));
}
fn evaluate(m:Finish,wo:vec3f,wi:vec3f) -> vec4f {
  let ci=dot(m.n,wi); let co=dot(m.n,wo);
  if ci<=0 || co<=0 {return vec4f(0);}
  let h=unit(wi+wo);
  let q=vec3f(dot(h,m.t)/m.ax,dot(h,m.b)/m.ay,dot(h,m.n));
  let t=dot(q,q); let dist=1/(PI*m.ax*m.ay*t*t);
  let c=1-saturate(dot(wo,h)); let f=m.f0+(1-m.f0)*(c*c*c*c*c);
  let g=smith(m,wo,co)*smith(m,wi,ci);
  let pdf=(1-m.spec)*ci/PI+m.spec*dist*q.z/(4*max(1e-6,dot(wo,h)));
  return vec4f((1-f)*m.color*(ci/PI)+f*(g*dist/(4*co)),pdf);
}
fn scatter(m:Finish,wo:vec3f) -> vec3f {
  let a=rand()*2*PI; let u=rand();
  let x=m.t*cos(a); let y=m.b*sin(a);
  if rand()<m.spec {return reflect(-wo,unit(m.n+(x*m.ax+y*m.ay)*sqrt(u/(1-u))));}
  return (x+y)*sqrt(u)+m.n*sqrt(1-u);
}
fn dielectric(d:vec3f,n:vec3f,a:f32,b:f32) -> vec4f {
  let ci=saturate(-dot(d,n)); let eta=a/b; let k=1-eta*eta*(1-ci*ci);
  if k<=0 {return vec4f(0,0,0,1);}
  let ct=sqrt(k);
  let rs=(a*ci-b*ct)/(a*ci+b*ct); let rp=(a*ct-b*ci)/(a*ct+b*ci);
  return vec4f(unit(d*eta+n*(eta*ci-ct)),saturate(.5*(rs*rs+rp*rp)));
}
fn radiance(origin:vec3f,dir:vec3f,band:u32) -> vec3f {
  var o=origin; var d=dir;
  var result=vec3f(0); var weight=vec3f(1); var previous=0.0;
  let lights=u32(scene[15]);
  let depth=u32(scene[14]);
  for(var bounce=0u;bounce<depth;bounce++) {
    var h=trace(o,d,FAR,false);
    if scene[38]>0 {
      let selected=h.tri<FLOOR && scene[h.tri+27u]==scene[39];
      if scene[38]==1 {return vec3f(select(0.0,1.0,selected));}
      if h.tri>=FLOOR {return vec3f(.012,.016,.025);}
      let sx=rand();let sy=rand();
      let light=unit(camera(6)*(-.46+.48*(sx-.5))+camera(9)*(.65+.5*(sy-.5))-camera(3));
      let normal=select(-h.n,h.n,dot(h.n,d)<0);
      let cosine=dot(normal,light);
      let point=o+d*h.t+normal*.48;
      let visible=cosine>0 && trace(point,light,FAR,true).tri==MISS;
      let rim=1-saturate(-dot(normal,d));
      if selected {
        let sheen=bell(dot(unit(v(h.tri+3u)),unit(light-d))/.17);
        return v(MATERIAL+u32(scene[39])*32u)*select(.69,1.24,visible)+vec3f(1,.68,.52)*(select(.001,.015,visible)*sheen+.026*rim*rim);
      }
      return vec3f(.48,.51,.56)*(.23+select(0.0,.77,visible)*saturate(cosine))+vec3f(.09)*rim*rim;
    }
    var emitter=0u; var density=0.0;
    if bounce>0u {
      for(var j=0u;j<lights;j++) {
        let l=LIGHT+16u*j; let normal=v(l+3u);
        let cosine= -dot(d,normal);
        if cosine<=1e-6 {continue;}
        let diff=o-v(l); let t=dot(diff,normal)/cosine;
        if t<=EPS || t>=h.t {continue;}
        let delta=diff+d*t; let x=v(l+6u); let y=v(l+9u);
        if abs(dot(delta,x))*2<=dot(x,x) && abs(dot(delta,y))*2<=dot(y,y) {
          emitter=l; h.t=t; density=t*t/(cosine*scene[l+15u]*f32(lights));
        }
      }
    }
    if emitter>0u {return result+weight*v(emitter+12u)*select(1.0,area(previous,density),previous>0);}
    if h.tri==MISS {
      let bg=sky(o,d,bounce==0u);
      return result+weight*bg.rgb*select(1.0,area(previous,bg.w),previous>0);
    }
    let p=o+d*h.t; let enter=dot(h.n,d)<0; let n=select(-h.n,h.n,enter);
    var k=MATERIAL+256u*32u; var local=p;
    if h.tri<FLOOR {
      k=MATERIAL+u32(scene[h.tri+27u])*32u;
      local=v(h.tri+18u)*(1-h.u-h.w)+v(h.tri+21u)*h.u+v(h.tri+24u)*h.w;
    }
    var ior=scene[k+5u]; o=p+n*(EPS*2);
    if ior>1 {
      if band<3u {ior=scene[46u+band];}
      let split=dielectric(d,n,select(ior,1.0,enter),select(1.0,ior,enter));
      if !enter {weight*=exp((v(k)-1)*(.02*h.t*param(18)));}
      if split.w>=1 || rand()<split.w {d=reflect(d,n);}
      else {o=p-n*(EPS*2); d=split.xyz;}
      previous=0; continue;
    }
    let m=finish(k,local,n,h.tri);
    if lights>0u {
      let l=LIGHT+16u*min(lights-1u,u32(rand()*f32(lights)));
      let dx=rand()-.5; let dy=rand()-.5;
      let delta=v(l)+v(l+6u)*dx+v(l+9u)*dy-o;
      let dist=length(delta); let wi=unit(delta); let cosine= -dot(wi,v(l+3u));
      if cosine>0 && dot(n,wi)>0 && dist>EPS {
        let bs=evaluate(m,-d,wi);
        let pdf=dist*dist/(cosine*scene[l+15u]*f32(lights));
        if trace(o,wi,dist-EPS,true).tri==MISS {
          let mis=select(1.0,area(pdf,bs.w),bounce+1u<depth);
          result+=weight*bs.rgb*v(l+12u)*(mis/pdf);
        }
      }
    }
    if scene[35]>0 {
      let wi=envDirection();
      if dot(n,wi)>0 {
        let bs=evaluate(m,-d,wi); let env=sky(o,wi,false);
        if env.w>0 && trace(o,wi,FAR,true).tri==MISS {
          let mis=select(1.0,area(env.w,bs.w),bounce+1u<depth);
          result+=weight*bs.rgb*env.rgb*(mis/env.w);
        }
      }
    }
    let nextDir=scatter(m,-d);
    let bs=evaluate(m,-d,nextDir); previous=bs.w;
    if previous<=1e-10 {break;}
    weight*=bs.rgb/previous; d=nextDir;
    if bounce>=3u {
      let keep=clamp(max(weight.x,max(weight.y,weight.z)),.08,.95);
      if rand()>keep {break;}
      weight/=keep;
    }
  }
  return result;
}

fn plume(o:vec3f,d:vec3f,dist:f32,bg:vec3f) -> vec3f {
  let height=scene[43]; let seconds=scene[45];
  let delta=(o-v(40))/height-vec3f(0,.5,0);
  let mid= -dot(delta,d); let closest=delta+d*mid;
  let reach=.43-dot(closest,closest);
  if reach<=0 {return bg;}
  let a=max(0.0,mid-sqrt(reach)); let b=min(dist/height,mid+sqrt(reach));
  if b<=a {return bg;}
  let step=(b-a)/24; var depth=0.0;
  for(var i=0u;i<24u;i++) {
    var p=delta+d*(a+(f32(i)+.5)*step)+vec3f(0,.5,0);
    if p.y<=0 || p.y>=1 {continue;}
    let drift=p.y-.46*seconds;
    p.x-=.13*p.y*sin(7*drift+seconds); p.z+=.08*p.y*cos(9*drift);
    let r=.16+.08*p.y; let d2=dot(p.xz,p.xz)/(r*r);
    if d2>4 {continue;}
    let q=vec3f(p.x*10,drift*3.5,p.z*10);
    let m=saturate(.48+noise(q)+.4*noise(q*2.4));
    depth+=ease(0,.13,p.y)*ease(1,.18,p.y)*ease(4,2,d2)*exp(-d2)*m*m;
  }
  return mix(bg,vec3f(.84,.9,.98),1-exp(-depth*step*scene[44]));
}
fn display(inputColor:vec3f) -> vec3f {
  var c=max(inputColor*scene[21]*exp2(param(16)),vec3f(0));
  if scene[16]>0 {c=saturate(c*(2.51*c+.03)/(c*(2.43*c+.59)+.14));}
  else {c=select(c,1-.44*exp(-(c-.56)/.44),c>vec3f(.56));}
  return select(1.055*pow(c,vec3f(1/2.4))-.055,12.92*c,c<=vec3f(.0031308));
}
@compute @workgroup_size(8,8)
fn main(@builtin(global_invocation_id) id:vec3u) {
  let width=u32(param(15)); let start=u32(param(13)); let end=u32(param(14));
  if id.x>=width || id.y>=width {return;}
  let i=id.y*width+id.x;
  var sum=vec3f(0);
  var moment=0.0;
  if start>0u {sum=sums[i].rgb;moment=sums[i].w;}
  let right=camera(6); let up=camera(9);
  let scale=2*param(12)/f32(width);
  if start==0u && scene[24]>0 {
    let uv=(vec2f(id.xy)+.5-f32(width)*.5)*scale;
    let offset=right*uv.x-up*uv.y;
    let h=trace(camera(0)+offset*scene[37],select(unit(camera(3)+offset),camera(3),scene[37]>0),FAR,false);
    guides[i]=vec4f(select(h.n,vec3f(0,0,1),h.tri==MISS),h.t);
    slots[i]=h.tri;
    if h.tri<FLOOR {slots[i]=u32(scene[h.tri+28u]);}
  }
  for(var s=start;s<end;s++) {
    rng=i*2654435761u+s*2246822519u+1u;
    let rx=rand(); let ry=rand();
    let uv=(vec2f(id.xy)+vec2f(rx,ry)-f32(width)*.5)*scale;
    let offset=right*uv.x-up*uv.y;
    var d=select(camera(3)+offset,camera(3),scene[37]>0);
    var origin=camera(0)+offset*scene[37];
    let radius=scene[23]+param(19);
    if radius>0 {
      let angle=2*PI*rand(); let aperture=radius*sqrt(rand());
      let shift=(right*cos(angle)+up*sin(angle))*aperture;
      origin+=shift; d-=shift/scene[22];
    }
    d=unit(d);
    var sampleColor=vec3f(0);
    if scene[46]>0 {
      let seed=rng;
      for(var j=0u;j<3u;j++){rng=seed; sampleColor[j]=radiance(origin,d,j)[j];}
    } else {sampleColor=radiance(origin,d,3u);}
    if scene[44]>0 {sampleColor=plume(origin,d,trace(origin,d,FAR,false).t,sampleColor);}
    sampleColor=min(sampleColor,vec3f(10));
    sum+=sampleColor;
    let l=luminance(sampleColor); moment+=l*l;
  }
  sums[i]=vec4f(sum,moment);
  textureStore(screen,id.xy,vec4f(display(sum/f32(end)),1));
}

// A separate presentation pass lets the browser choose its preferred canvas format.
@group(0) @binding(4) var source: texture_2d<f32>;
@vertex fn vertex(@builtin(vertex_index) index:u32) -> @builtin(position) vec4f {
  let p=array<vec2f,3>(vec2f(-1,-1),vec2f(3,-1),vec2f(-1,3));
  return vec4f(p[index],0,1);
}
@fragment fn fragment(@builtin(position) p:vec4f) -> @location(0) vec4f {
  return textureLoad(source,vec2i(p.xy),0);
}

@group(0) @binding(9) var referenceImage: texture_2d<f32>;
@fragment fn difference(@builtin(position) p:vec4f) -> @location(0) vec4f {
  let px=vec2i(p.xy);
  return vec4f(16*abs(textureLoad(source,px,0).rgb-textureLoad(referenceImage,px,0).rgb),1);
}

// Three à trous passes using the pinhole normal, depth, material and variance
// guides from the native integrator. The unfiltered sums stay on the device.
@group(0) @binding(5) var<storage,read_write> guides:array<vec4f>;
@group(0) @binding(6) var<storage,read_write> slots:array<u32>;
@group(0) @binding(7) var<storage,read> inputFilm:array<vec4f>;
@group(0) @binding(8) var<storage,read_write> outputFilm:array<vec4f>;
override stride:u32=1u;
fn luminance(c:vec3f) -> f32 {return dot(c,vec3f(.2126,.7152,.0722));}
fn signal(i:u32) -> vec4f {
  let c=inputFilm[i];
  if stride!=1u {return c;}
  let count=param(14);
  let avg=c.rgb/count;
  let l=luminance(avg);
  return vec4f(avg,max(0.0,c.w/count-l*l)/max(1.0,count-1));
}
@compute @workgroup_size(8,8)
fn filterFilm(@builtin(global_invocation_id) id:vec3u) {
  let width=u32(param(15));
  if any(id.xy>=vec2u(width)) {return;}
  let i=id.x+width*id.y;
  let g=guides[i]; let col=signal(i);
  let bias=.002+.014*luminance(col.rgb);
  var total=1.0; var rgb=col.rgb;
  for(var y= -2;y<=2;y++) {
    for(var x= -2;x<=2;x++) {
      let p=vec2i(id.xy)+vec2i(x,y)*i32(stride);
      if (x==0 && y==0) || any(p<vec2i(0)) || any(p>=vec2i(i32(width))) {continue;}
      let j=u32(p.y)*width+u32(p.x);
      if slots[i]!=slots[j] {continue;}
      let h=guides[j]; let other=signal(j);
      let z=abs(g.w-h.w)/(.5+.018*g.w*f32(stride));
      let diff=col.rgb-other.rgb;
      let sigma=(col.w+other.w)*3/f32(stride)+bias*bias;
      let w=exp(-.55*f32(x*x+y*y)-12*(1-saturate(dot(g.xyz,h.xyz)))-z*z-dot(diff,diff)/(3*sigma));
      rgb+=other.rgb*w; total+=w;
    }
  }
  outputFilm[i]=vec4f(rgb/total,col.w);
  if stride==4u {textureStore(screen,id.xy,vec4f(display(rgb/total),1));}
}
