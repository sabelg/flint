#version 300 es
precision highp float;
precision highp sampler2D;
uniform sampler2D image,depthMap;
uniform vec2 screen,lens;
uniform float exposure,samples,phase,aperture;
uniform sampler2D previousFrame;
uniform bool bloom,compact,moving;
out vec4 outColor;
float hash(vec2 p){return fract(52.982*fract(dot(p,vec2(.06711056,.00583715))));}
vec3 pos(vec2 uv){
    float d=.046*169./(169.-textureLod(depthMap,uv,0.).r*(169.-.046));
    return vec3((uv*2.-1.)*lens,1.)*d;
}
// Project a view-space ray back onto the main depth buffer. Only the nearest
// glossy fixtures run this pass. Missing or off-screen hits keep the lighting
// already evaluated in scene.frag. No history, reflection atlas or extra target.
vec3 reflectedDetail(vec3 p,vec3 norm,vec3 col,float tag,float seed){
    vec3 ray=reflect(normalize(p),norm);
    float nv=dot(-normalize(p),norm);
    if(nv<.054||nv>.995)return col;
    vec3 origin=p+norm*(.006+.00171*p.z);
    vec2 uv=vec2(0.);
    float start=0.,end=0.;
    int steps=moving?4:(compact?7:14);
    for(int j=0;j<14;j++){
        if(j>=steps)break;
        float s=(float(j)+.631+.41*seed)/float(steps);
        float t=.021+3.28*s*s;
        vec3 q=origin+t*ray;
        if(q.z<.062)return col;
        uv=.5+.5*q.xy/(q.z*lens);
        if(max(abs(uv.x-.5),abs(uv.y-.5))>.491)return col;
        float error=q.z-pos(uv).z;
        if(error>0.){
            if(error>.079+t*.212)return col;
            end=t;
            break;
        }
        start=t;
    }
    if(end==0.)return col;
    // Refine the front crossing before filtering the reflected detail. A final
    // thickness test rejects false hits along the edge of an occluding object.
    for(int j=0;j<3;j++){
        float mid=(start+end)*.5;
        vec3 q=origin+mid*ray;
        vec2 u=.5+.5*q.xy/(q.z*lens);
        if(q.z>pos(u).z){end=mid;uv=u;}
        else start=mid;
    }
    float residual=abs(origin.z+end*ray.z-pos(uv).z);
    float fade=(1.-smoothstep(.021,.097,residual))*(1.-smoothstep(1.19,3.31,end));
    fade*=smoothstep(.0,.081,.5-max(abs(uv.x-.5),abs(uv.y-.5)));
    fade*=1.-smoothstep(4.5,7.5,length(p));
    float metal=step(48.,tag);
    float alpha=(tag-48.*metal+.5)/88.;
    float footprint=1.+.147*screen.y*alpha*alpha*end/max(.21,p.z*lens.y);
    vec3 hit=textureLod(image,uv,clamp(log2(footprint),.61,5.67)).rgb;
    float glazing=1.-smoothstep(.107,.162,alpha);
    float fresnel=mix(.071,.369,metal)+(.571+.294*glazing)*pow(1.-nv,4.);
    fresnel=min(.772,fresnel+.054*glazing);
    vec3 tint=mix(vec3(1.),sqrt(clamp(.18+1.75*col,0.,1.)),metal);
    return mix(col,min(hit,vec3(3.51))*tint,fade*fresnel*(1.-.935*alpha));
}
void main(){
    vec2 q=gl_FragCoord.xy/screen;
    vec3 p=pos(q);
    // Use the shallower depth difference across silhouettes, avoiding dark outlines.
    vec2 dp=1./screen;
    // Both users of this normal are inactive beyond the AO range.
    const float aoRange=39.;
    vec3 norm=vec3(0.);
    if(p.z<=aoRange){
        vec3 xp=pos(q+vec2(dp.x,0.))-p,xm=p-pos(q-vec2(dp.x,0.));
        vec3 yp=pos(q+vec2(0.,dp.y))-p,ym=p-pos(q-vec2(0.,dp.y));
        norm=normalize(cross(abs(yp.z)<abs(ym.z)?yp:ym,abs(xp.z)<abs(xm.z)?xp:xm));
    }
    vec4 mainSample=texelFetch(image,ivec2(gl_FragCoord.xy),0);
    float tag=round(255.*mainSample.a);
    vec3 key=vec3(0.);
    if(tag>=96.&&tag<240.){
        vec2 oct=(vec2(mod(tag-96.,12.),floor((tag-96.)/12.))-5.5)/5.5;
        vec3 v=vec3(oct,1.-abs(oct.x)-abs(oct.y));
        v.xy-=sign(v.xy)*max(0.,-v.z);
        key=normalize(v)*(1.-smoothstep(4.7,7.5,p.z));
    }
    float seed=hash(gl_FragCoord.xy);
    float ao=0.,ang=seed*6.283+phase*2.39996;
    vec3 bounce=vec3(0.);
    vec2 axis=vec2(cos(ang),sin(ang));
    // Spend part of the existing sample budget towards the dominant source.
    // The broad distribution softens angular quantization as the camera turns.
    vec2 toward=key.xy-key.z*(p.xy/p.z);
    int taps=moving?7:(compact?10:24);
    for(int i=0;i<24;i++){
        if(i>=taps||p.z>aoRange)break;
        float t=(float(i)+.5)/float(taps);
        vec2 dir=axis;
        if(i%3==0)dir=normalize(axis+.714*toward);
        vec2 duv=dir*(.0026+.148*t*t)/(lens*p.z);
        vec2 uv=clamp((floor((q+duv)*screen)+.5)*dp,.5*dp,1.-.5*dp);
        vec3 d=pos(uv)-p;
        float r=length(d);
        float form=max(0.,dot(norm,d)/(r+.0001)-.085)*(1.-smoothstep(.013,.416,r));
        // Accentuate near contacts under feet and ceramics. Full occlusion
        // falls away before a wall across a narrow passage can cause a halo.
        float contact=1.-smoothstep(.021,.168,r);
        // A nearby lamp casts more of the occlusion behind an object. Reuse
        // the same screen-space taps for a very broad local penumbra.
        float incident=max(0.,dot(d,key))/(r+.0001);
        ao+=form*(.756+.794*contact+.859*incident*incident);
        // A short-range diffuse return fills gaps between the static light
        // probes. Sample only occluders, and limit the influence of luminaires.
        if(!compact&&i%3==1&&form!=0.){
            vec3 nearRGB=textureLod(image,uv,min(2.25,.65+1.61*t)).rgb;
            bounce+=nearRGB*(form/(.63+dot(nearRGB,vec3(.28,.61,.11))));
        }
        axis=mat2(-.737369,.67549,-.67549,-.737369)*axis;
    }
    float localShade=clamp(1.-ao*(3.318/float(taps)),.193,1.);
    vec3 returnLight=min(vec3(.261),bounce*(2.11/float(taps)));
    vec3 col=mainSample.rgb*(localShade+returnLight);
    if(tag<96.&&p.z<7.5){
        col=reflectedDetail(p,norm,col,tag,fract(seed+phase*.618034));
    }
    if(bloom){
        vec3 light=vec3(0.);
        for(int i=1;i<=5;i++){
            if(moving&&(i==2||i==4))continue;
            vec2 o=exp2(float(i))*.83/screen;
            vec3 b=textureLod(image,q+o,float(i)).rgb+textureLod(image,q-o,float(i)).rgb;
            o.x=-o.x;
            b+=textureLod(image,q+o,float(i)).rgb+textureLod(image,q-o,float(i)).rgb;
            vec3 band=b*.25;
            float lum=dot(band,vec3(.2126,.7152,.0722));
            float shine=smoothstep(.493,1.557,lum)/(.81+.197*lum);
            light+=band*shine*(.386+.083*float(i))*(moving?1.64:1.);
        }
        col+=.071*light*vec3(1.021,.985,.937);
        vec3 halo=textureLod(image,q,5.45).rgb;
        col+=vec3(.062,.041,.022)*max(0.,halo.r-.69);
    }
    // Soften only high-contrast undersampled edges in the resolved frame.
    vec2 px=dp;
    vec3 a=texture(image,q+vec2(px.x,0.)).rgb;
    vec3 b=texture(image,q-vec2(px.x,0.)).rgb;
    vec3 c=texture(image,q+vec2(0.,px.y)).rgb;
    vec3 d=texture(image,q-vec2(0.,px.y)).rgb;
    float edge=smoothstep(.08,.51,length(a-b)+length(c-d));
    vec3 residual=(a+b+c+d)*.25-mainSample.rgb;
    col+=edge*.348*clamp(residual,vec3(-.18),vec3(.22));
    if(aperture>0.){
        // Thin lens on a 24 mm-high sensor. Meter across the center to stabilize focus at edges.
        float focus=pos(vec2(.5)).z;
        float l=pos(vec2(.469,.5)).z,r=pos(vec2(.531,.5)).z;
        focus=clamp(max(min(l,r),min(max(l,r),focus)),.731,33.);
        float focal=.012/lens.y;
        float radius=screen.y*focal*focal*abs(1.-focus/p.z)/(.048*aperture*(focus-focal));
        radius=min(radius,compact?3.1:6.49);
        if(radius>.36){
            float total=1.53;vec3 lensSum=mainSample.rgb*total;
            int ringSamples=moving?4:(compact?6:12);
            float a0=phase*2.39996;
            float lensLevel=max(0.,log2(radius)-1.23);
            for(int j=0;j<12;j++){
                if(j>=ringSamples)break;
                a0+=2.39996;
                vec2 ringOffset=vec2(cos(a0),sin(a0))*sqrt((float(j)+.431)/float(ringSamples));
                vec2 st=q+ringOffset*radius*1.347/screen;
                float z=pos(st).z;
                float keep=smoothstep(.797,.956,z/p.z);
                float weight=keep+(1.-keep)*(.09+.23*step(p.z,focus));
                lensSum+=textureLod(image,st,lensLevel).rgb*weight;
                total+=weight;
            }
            col+=(lensSum/total-mainSample.rgb)*max(localShade,.446)*smoothstep(.36,1.23,radius);
        }
    }
    // A wide local meter keeps lamp shades and snow from bleaching the room.
    // All radii are in image space, so changing phone orientation stays smooth.
    const vec3 luminosity=vec3(.2126,.7152,.0722);
    float meter=dot(textureLod(image,q,5.61).rgb,luminosity);
    float adaptation=1.093-.169*smoothstep(.041,.482,meter)-.106*smoothstep(.516,1.771,meter);
    col=max(col,vec3(0.))*exposure*adaptation;
    // Dampen heavy changes in chroma on the toe and shoulder of the curve.
    float energy=dot(col,luminosity);
    float lowKey=1.-smoothstep(.017,.192,energy);
    col*=mix(vec3(1.021,1.013,1.015),vec3(.943,1.002,1.059),lowKey);
    col=pow(col,vec3(1.061,1.057,1.053));
    float peak=max(col.r,max(col.g,col.b));
    float highlight=smoothstep(.681,3.114,peak);
    col=mix(col,vec3(dot(col,luminosity)),.192*highlight);
    vec3 film=(col*(2.51*col+.03))/(col*(2.43*col+.621)+.141);
    float white=energy*(2.51*energy+.03)/(energy*(2.43*energy+.621)+.141);
    film=mix(film,col*white/max(energy,.0001),.121*(1.-smoothstep(.354,1.159,energy)));
    col=pow(clamp(film,0.,1.),vec3(.462));
    float luma=dot(col,luminosity);
    col=mix(vec3(luma),col,.914-.094*smoothstep(.691,.978,luma));
    vec2 centre=q-vec2(.5,.519);
    float r2=dot(centre,centre);
    col*=1.-r2*(.252+.243*r2);
    col+=vec3(.004,.005,.008)+(.0054+.0051*(1.-luma))*(seed-.5);
    if(samples>0.){
        vec3 prior=texelFetch(previousFrame,ivec2(gl_FragCoord.xy),0).rgb;
        vec3 change=abs(col-prior);
        float motionWeight=smoothstep(.103,.498,dot(change,vec3(.29,.54,.17)));
        col=mix(col,prior,samples/(samples+1.)*(1.-.619*motionWeight));
    }
    outColor=vec4(col,1.);
}
