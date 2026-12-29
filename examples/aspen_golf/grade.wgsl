// Contact shadows, mild warm highlight roll-off, edge softening and lens shading.
@group(0) @binding(0) var color:texture_2d<f32>;
@group(0) @binding(1) var depth:texture_depth_2d;
@group(0) @binding(2) var linear:sampler;
@group(0) @binding(3) var tight:texture_2d<f32>;
@group(0) @binding(4) var wide:texture_2d<f32>;
struct Projection{
 eye:vec4f,right:vec4f,up:vec4f,look:vec4f,
 sun:vec4f,focus:vec4f,extent:vec4f,fit:vec4f,
}
@group(0) @binding(5) var<uniform> cam:Projection;
@group(0) @binding(6) var shadowMap:texture_depth_2d;
@group(0) @binding(7) var cmp:sampler_comparison;
@vertex fn vs(@builtin(vertex_index) i:u32)->@builtin(position) vec4f{
 return vec4f(f32((i<<1u)&2u)*2.-1.,f32(i&2u)*2.-1.,0,1);
}
fn zAt(q:vec2i,limit:vec2i)->f32{return 0.064/max(0.000001,textureLoad(depth,clamp(q,vec2i(0),limit),0));}
fn light(x:vec3f)->f32{return dot(x,vec3f(.258,.635,.107));}
fn taps(uv:vec2f,d:vec2f)->vec3f{
 let r=vec2f(-d.x,d.y);
 return .25*(textureSampleLevel(color,linear,uv+d,0.).rgb+textureSampleLevel(color,linear,uv-d,0.).rgb
    +textureSampleLevel(color,linear,uv+r,0.).rgb+textureSampleLevel(color,linear,uv-r,0.).rgb);
}
// Integrate light only over the visible ray segment. Use the cached broad
// shadow projection at quarter resolution, sharing the highlight pass.
fn mist(uv:vec2f,pixel:vec2f)->f32{
 let ndc=uv*2.-1.;
 let ray=cam.look.xyz+ndc.x*cam.right.xyz/cam.right.w-ndc.y*cam.up.xyz/cam.up.w;
 let mu=dot(normalize(ray),cam.sun.xyz);
 if mu<.34{return 0.;}
 let dims=vec2i(textureDimensions(depth));
 let end=min(89.,zAt(vec2i(uv*vec2f(dims)),dims-1));
 if end<1.{return 0.;}
 let x=normalize(cross(vec3f(0.,1.,0.),cam.sun.xyz));let y=cross(cam.sun.xyz,x);
 let texel=2.*cam.focus.w/f32(textureDimensions(shadowMap).x);
 let snap=round(vec2f(dot(x,cam.focus.xyz),dot(y,cam.focus.xyz))/texel)*texel;
 let start=((vec2f(dot(x,cam.eye.xyz),dot(y,cam.eye.xyz))-snap)/cam.focus.w)*vec2f(.5,-.5)+.5;
 let dz=.5-dot(cam.eye.xyz-cam.focus.xyz,cam.sun.xyz)/620.;
 let dir=vec2f(dot(x,ray),dot(y,ray))*vec2f(.5,-.5)/cam.focus.w;
 let jitter=fract(52.982*fract(dot(pixel,vec2f(.06711056,.00583715))));
 var lightSum=0.;
 for(var k=0;k<12;k++){
    let dist=(f32(k)+jitter)*end/12.;
    let st=start+dist*dir;
    let z=dz-dot(ray,cam.sun.xyz)*dist/620.;
    let sun=textureSampleCompareLevel(shadowMap,cmp,st,z-.000134);
    lightSum+=sun*max(.06,1.-dist*.01);
 }
 let haze=pow(smoothstep(.34,1.,mu),2.)*mix(.067,.21,cam.sun.w);
 return haze*lightSum/12.*end/89.;
}
@fragment fn highlights(@builtin(position) p:vec4f)->@location(0) vec4f{
 let size=textureDimensions(color);
 let uv=p.xy/vec2f(max(size/4u,vec2u(1)));
 let c=taps(uv,1./vec2f(size));
 return vec4f(c*smoothstep(.715,1.59,light(c)),mist(uv,p.xy));
}
@fragment fn blur(@builtin(position) p:vec4f)->@location(0) vec4f{
 let size=textureDimensions(color);
 let uv=p.xy/vec2f(max(size/2u,vec2u(1)));
 let d=1./vec2f(size);
 return vec4f(taps(uv,d*1.29)*.62+taps(uv,d*2.53)*.38,1.);
}
@fragment fn fs(@builtin(position) p:vec4f)->@location(0) vec4f{
 let sz=vec2f(textureDimensions(color));let t=1./sz;
 let uv=p.xy*t;let xy=vec2i(p.xy);let lim=vec2i(sz)-1;
 let z=zAt(xy,lim);var ao=0.;
 if z<95.{
    let radius=clamp(sz.y*0.44/z,3.,56.);
    var vec=vec2f(1.,0.);
    for(var j=0;j<6;j++){
      let sc=f32(j+1)/6.;
      let off=vec2i(round(vec*max(1.45,sc*sc*radius)));
      let dl=z-zAt(xy+off,lim);let dr=z-zAt(xy-off,lim);
      let bias=.006+.001*z;
      let a=smoothstep(bias,bias+.067,dl)*(1.-smoothstep(.4,1.7,dl));
      let b=smoothstep(bias,bias+.067,dr)*(1.-smoothstep(.4,1.7,dr));
      let plane=smoothstep(0.06,0.38,abs(dl+dr)/(abs(dl)+abs(dr)+.016));
      ao+=max(a,b)*plane;
      vec=vec2f(vec.x*0.326-vec.y*0.945,vec.y*0.326+vec.x*0.945);
    }
    ao*=1.-smoothstep(27.,95.,z);
 }
 var c=textureSampleLevel(color,linear,uv,0.).rgb;
 let a=textureSampleLevel(color,linear,uv+t*vec2f(-.65,-.65),0.).rgb;
 let b=textureSampleLevel(color,linear,uv+t*vec2f(.65,-.65),0.).rgb;
 let d=textureSampleLevel(color,linear,uv+t*vec2f(.65,.65),0.).rgb;
 let e=textureSampleLevel(color,linear,uv+t*vec2f(-.65,.65),0.).rgb;
 let avg=(a+b+d+e)*0.25;let dc=abs(light(c)-light(avg));
 c=mix(c,avg,smoothstep(0.036,0.17,dc)*0.57);
 c*=1.-0.078*ao;
 let lum=light(c);let shadows=1.-smoothstep(.13,.64,lum);
 let nearGlow=textureSampleLevel(tight,linear,uv,0.);
 let glow=nearGlow.rgb*.059+vec3f(1.,.696,.415)*nearGlow.a+textureSampleLevel(wide,linear,uv,0.).rgb*.094;
 c=mix(vec3f(lum),c,.952)+glow;
 c=(c-.36)*1.072+.376+vec3f(.014,.028,.037)*shadows;
 c*=vec3f(1.047,1.021,.985);
 let over=max(c-.755,vec3f(0.));
 c=min(c,vec3f(.755))+.245*over/(.245+over);
 let rel=(uv-.5)*vec2f(1.13,1.);
 c*=1.-dot(rel,rel)*0.259;
 return vec4f(c,1.);
}
