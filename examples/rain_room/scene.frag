#version 300 es
precision highp float;
precision highp sampler2D;
precision highp samplerCubeShadow;
in vec3 wp, wn, lp, unitPos;
flat in vec3 color,attrs,dims;
out vec4 outputColor;
uniform vec3 eye, lights[9], watts[9];
uniform vec2 screen;
uniform float time, rain, glow, haze, sky;
uniform float vu,playing,album;
uniform float flash;
uniform vec4 sash;
uniform vec3 pane;
uniform vec3 strike;
uniform sampler2D boltMap;
uniform bool mirrorPass, clay;
uniform samplerCubeShadow sh0,sh1,sh2,sh3;
uniform highp sampler3D density;
uniform sampler2D mirrored, grainMap;
#define PI 3.141592654
float sat(float v){return clamp(v,0.,1.);}
float hash(vec2 p){vec3 a=fract(vec3(p.xyx)*vec3(.1031,.1030,.0973));a+=dot(a,a.yzx+33.33);return fract((a.x+a.y)*a.z);}
float noise(vec2 p){vec2 a=floor(p),f=fract(p);f=f*f*(3.-2.*f);
 return mix(mix(hash(a),hash(a+vec2(1,0)),f.x),mix(hash(a+vec2(0,1)),hash(a+1.),f.x),f.y);}
float grain(vec2 p){return texture(grainMap,p).r-.5;}
float cloud(vec2 p){return noise(p)*.55+noise(p*2.04)*.26+noise(p*4.3)*.13+noise(p*9.1)*.06;}
float band(float x,float w){return 1.-smoothstep(w,w+max(.0005,fwidth(x)),abs(x));}
float box2(vec2 p,vec2 size){vec2 d=abs(p)-size;return min(max(d.x,d.y),0.)+length(max(d,0.));}
float arc(vec2 q,float r,float w){return band(length(q)-r,w);}
float dash(vec2 p,vec2 center,vec2 size){return 1.-smoothstep(0.,.007,box2(p-center,size));}

// A custom neon record-shop blade sign. Each bar is real angular size in a city plane.
float neon(vec2 p){
    float f=arc(p-vec2(0,1.29),.273,.028)+arc(p-vec2(0,1.29),.116,.017);
    f+=dash(p,vec2(-.20,.61),vec2(.025,.264))+dash(p,vec2(0,.37),vec2(.20,.024));
    f+=dash(p,vec2(-.16,-.085),vec2(.025,.282))+dash(p,vec2(-.06,.174),vec2(.116,.023));
    f+=arc(p-vec2(.042,.029),.145,.024)*step(.04,p.x);
    f+=dash(p,vec2(-.06,-.115),vec2(.116,.023));
    for(int j=0;j<2;j++){
        vec2 q=p-vec2(0,-.74-float(j)*.604);
        f+=band(abs(q.y)-.218,.022)*step(abs(q.x),.16)+dash(q,vec2(.036,0),vec2(.12,.022));
        f+=dash(q,vec2(.144,0),vec2(.022,.218));
    }
    return f;
}
vec3 skyline(vec3 p,vec3 ray){
    float iz=1./max(.08,-ray.z);
    vec3 skyC=vec3(.058,.212,.268)*(.62+1.05*exp(-abs(ray.y+.015)*6.));
    vec3 c=skyC*(.79+.28*cloud(ray.xy*8.+vec2(time*.009,0.)));
    // The channel is behind the skyline. Refraction moves it with the rain,
    // and the buildings below occlude it before the foreground neon is added.
    vec3 cold=vec3(.57,.672,1.);
    float sheet=0.;
    if(flash>0.){
        vec3 heading=normalize(strike-p);
        vec2 angle=vec2(atan(ray.x,-ray.z)-atan(heading.x,-heading.z),asin(clamp(ray.y,-1.,1.)));
        vec2 uv=vec2(.5+angle.x*1.65,.91-angle.y*1.51);
        float channel=textureLod(boltMap,uv,.65).r;
        float corona=textureLod(boltMap,uv,3.).r*3.3+textureLod(boltMap,uv,5.).r*4.;
        float cloudLight=.48+.71*cloud(angle*10.+vec2(4.,time*.01));
        sheet=flash*cloudLight*(.235+.87*exp(-2.35*length(angle-vec2(0,.17))));
        c+=cold*sheet+flash*(vec3(.89,.94,1.)*channel*11.+cold*corona*1.56);
    }
    for(int j=0;j<5;j++){
        float l=float(j);
        vec2 q=(p.xy+ray.xy*iz*(94.-l*20.7))/vec2(9.-l*.73,1.);
        q.x+=l*4.748;
        float block=floor(q.x), u=fract(q.x);
        float seed=hash(vec2(block,9.+l));
        float top=(seed-.46)*(52.-l*8.2)+1.1; if(j==4 && u>.1)top-=5.8;
        // The towers step down along a cross street. Shape each building
        // by its centre rather than cutting a gap that follows the camera.
        float street=abs((block+.5-l*4.748)*(9.-l*.73)/(94.-l*20.7)+.277);
        float setback=1.-smoothstep(.057,.198,street);
        top=mix(top,min(top,.55+(.23+.77*seed)*(3.75-l*.79)),setback);
        float width=.64+.31*hash(vec2(l,block));
        if(u>width)continue;
        float y=top-q.y;
        if(y<0.){
            if(y>-2.9 && abs(u-.21)<.009)c*=.32;
            if(y>-1.3 && abs(u-.45)<.14)c*=.58;
            c+=vec3(3.,.09,.016)*exp(-length(vec2((u-.21)*6.,y+2.9))*7.)*(.55+.45*sin(2.6*time+block));
            continue;
        }
        vec2 g=vec2(u*mix(9.,16.,seed),y/1.49);
        vec2 id=floor(g),f=fract(g);
        float n=hash(id+block*13.+l);
        float mask=step(.14,f.x)*step(f.x,.87)*step(.24,f.y)*step(f.y,.72);
        float lit=step(.73,n)*mask*(.2+.82*n*n);
        vec3 lamp=mix(vec3(.27,.65,.69),vec3(1.,.48,.15),step(.742,hash(id+block)));
        float fac=step(.72,u/width);
        vec3 wall=vec3(.013,.041,.055)*(.4+.6*seed)*(1.-.55*fac);
        wall+=vec3(.035,.085,.079)*band(f.y-.84,.02);
        wall+=vec3(.021,.064,.071)*band(f.x-.085,.039);
        if(fract(g.x*.25)<.053)wall*=.16;
        if(fract(g.y*.23)<.018)wall*=.32;
        wall+=lamp*lit*(.56+.44*step(.45,f.x))*(.56+.44*step(.12,fract(f.y*7.)));
        float mist=.115+.139*(4.-l);
        c=mix(wall,skyC,mist);
        if(flash>0.){
            // Distant blocks dissolve into rain haze, nearer edges catch a hard rim.
            float rim=.26*exp(-y*1.29)+.083*exp(-abs(u-.02)*24.);
            c+=cold*sheet*(mist*.52+.035+rim+.041*fac);
        }
    }
    vec2 q=(p.xy+ray.xy*iz*6.8-vec2(.23,1.88))*vec2(1.73,1.045);
    // Dark powder-coated uprights and brackets behind the enamel housing.
    if(abs(abs(q.x)-.363)<.038 && q.y<1.77)c*=.158;
    if(q.x>.4 && q.x<3.1&&abs(abs(q.y)-1.39)<.033)c*=.168;
    float bd=box2(q,vec2(.421,1.805));
    if(bd<0.)c=vec3(.062,.026,.028);
    float n=neon(q);
    n*=.974+.018*sin(time*6.3)+.009*sin(time*21.);
    c+=vec3(1.,.134,.042)*(2.8*n+.13*exp(-abs(bd)*4.)+1.18*band(bd+.057,.012));
    c+=vec3(.372,.072,.026)*exp(-abs(q.x)*1.55)*sat(2.6-abs(q.y));
    vec2 fly=vec2(mod(time*.021,2.)-1.,.135+.031*sin(time*.18));
    c+=vec3(1.4,.45,.168)*exp(-length((ray.xy-fly)*vec2(130.,450.)));
    return c;
}
// Rain falls in the air beyond the opening. There is no film of water,
// refraction, or reflection of indoor lamps where the glass has slid away.
vec3 outdoors(vec3 p,vec3 ray){
    vec3 c=skyline(p,ray);
    if(rain>0.){
        for(int k=0;k<3;k++){
            float layer=float(k);
            vec2 q=p.xy+ray.xy*(.36+layer*1.53)/max(.09,-ray.z);
            q.x+=q.y*.095;
            q*=vec2(36.+layer*18.,3.85+layer);
            float drift=hash(vec2(floor(q.x),layer+19.));
            q.y+=time*(12.+drift*6.);
            vec2 id=floor(q),a=fract(q);
            float stripe=band(a.x-.16-.68*hash(id),.016)*(1.-smoothstep(.018,.262,abs(a.y-.54)));
            c+=vec3(.16,.21,.265)*stripe*step(.81,hash(id+2.4))*(.39+flash);
        }
    }
    return c*sky;
}
vec3 glass(vec3 p,vec3 ray,vec2 uv){
    vec2 grad=vec2(0);float shine=0.;
    for(int j=0;j<3;j++){
        float i=float(j);
        vec2 g=uv*vec2(41.,31.)*(1.+i*.525)+i*34.9;
        float seed=hash(vec2(floor(g.x),i));
        g.y+=seed*18.+(j==1?time*(2.4+seed*6.)+sin(time*1.74+seed*20.)*.82:0.);
        vec2 id=floor(g);
        float life=hash(id+13.5);
        vec2 a=fract(g)-.18-.64*vec2(hash(id),hash(id+89.));
        a.y*=1.14;
        float d=length(a);
        float r=.042+.14*life*life;
        float drop=(1.-smoothstep(r*.75,r,d))*step(.30,life);
        grad+=a*drop;
        shine+=drop*(sat(-a.y/r)+.48*band(d-r*.66,.02));
        if(j==1)shine+=.123*band(a.x,.012)*smoothstep(.08,.41,a.y);
    }
    vec2 drip=uv*vec2(76.,2.8);
    float streak=pow(abs(noise(drip+vec2(0,time*.5))-.5)*2.,5.);
    vec3 col=skyline(p,normalize(ray+vec3(grad*.233+streak*.016,0)*rain));
    // Catch oblique streaks in the shop lights, leaving clear glass between trails.
    vec2 lane=vec2(uv.x*31.,uv.y*2.);
    float fall=hash(vec2(floor(lane.x),61.1));
    float trail=band(fract(lane.x+sin(uv.y*13.+fall*54.)*.029)-.53,.016);
    trail*=pow(fract(lane.y*.73+time*(.61+fall*.89)+fall*11.),4.)*step(.405,fall);
    col+=rain*trail*(vec3(.124,.26,.28)+.61*col);
    col+=vec3(.35,.69,.72)*rain*(.133*shine+.111*streak);
    // Faint virtual images of the room's lamps behind the wet pane.
    for(int i=0;i<2;i++){
        vec3 refl=lights[i];refl.z=2.*p.z-refl.z;
        float r=length(normalize(refl-eye)-ray)*length(refl-eye);
        col+=glow*vec3(.24,.098,.028)*(.5*exp(-r*2.)+1.-smoothstep(.21,.35,r));
    }
    if(flash>0.)col+=flash*vec3(.31,.52,.89)*rain*(.49*shine+.22*streak);
    return col*sky;
}
float shadow(samplerCubeShadow tex,vec3 delta,vec3 N){
    vec3 d=delta+N*.013;
    float z=max(abs(d.x),max(abs(d.y),abs(d.z)))-.008;
    float ref=(24.-24.*.07/max(.07,z))/(24.-.07);
    float r=.006+.006*z;
    vec3 v=normalize(d),t=normalize(cross(v,abs(v.y)>.98?vec3(1,0,0):vec3(0,1,0))),b=cross(t,v);
    float result=0.;
    for(int i=0;i<8;i++){
        float a=2.39996*float(i);
        result+=texture(tex,vec4(d+(cos(a)*t+sin(a)*b)*sqrt(float(i)+.4)*r,ref));
    }
    return result*.125;
}
vec3 printArt(vec2 uv,float id){
    vec2 p=uv;
    vec3 ink=vec3(.078,.151,.144),paper=vec3(.846,.757,.572),verm=vec3(.731,.205,.105);
    vec3 c=paper;
    if(id<2.5){
        if(id>.5&&id<1.5){
            p.x=-p.x;
            c=ink;
            if(length(p-vec2(-.082,.11))<.282)c=paper;
            float u=fract((p.x+.16*sin(6.*p.y)+p.y*.48)*9.);
            if(u<.46&&p.y<.096)c=verm;
            if(abs(p.y+.372)<.023&&abs(p.x)<.215)c=paper;
            return c*(.86+.25*noise(uv*177.));
        }
        p.x+=.07*sin(7.*id);
        float r=length((p-vec2(.068,.139))*vec2(1.,1.17));
        if(r<.245)c=verm;
        for(int i=0;i<5;i++){
            float k=float(i),x=p.x*4.1+k*32.;
            float y=.053-k*.079+.17*sin(x*.71)+.11*(cloud(vec2(x*2.,k))-.49);
            if(p.y<y)c=mix(ink,vec3(.59,.63,.54),.77-k*.16);
        }
        c+=.074*band(fract(uv.y*48.)-.5,.057);
        if(p.x<-.312&&p.x>-.365&&p.y>.156&&p.y<.423)c=mix(ink,verm,step(.376,p.y));
        if(id>1.5 && abs(p.y)<.475)c=mix(c,ink,.163);
    }else{
        float t=id*1.37;
        p=mat2(cos(t),sin(t),-sin(t),cos(t))*uv;
        c=mix(ink,verm,step(.5,fract(id*.63))); if(fract(id)>.67)c=vec3(.68,.479,.185);
        if(length(p-vec2(-.11,.09))<.278)c=paper;
        if(abs(p.x+.04)<.165&&p.y<.21)c=mix(ink,verm,step(0.,sin(id)));
        if(p.y<-.24)c=paper; if(id>4.&&id<5.)c=mix(vec3(.17,.32,.378),vec3(.758,.62,.448),step(.125,p.y+.24*sin(14.*p.x)));
        if(id>5.&&id<6.)c=mix(vec3(.823,.623,.302),ink,step(.51,fract(length(uv+vec2(.19,.02))*11.)));
        if(id>6.&&id<7.)c=mix(verm,paper,step(.25,fract(uv.y*7.+sin(uv.x*14.))));
        if(id>7.&&id<8.)c=mix(ink,vec3(.699,.497,.201),step(.324,length(p)));
        if(id>=8.)c=mix(paper,vec3(.069,.137,.134),step(.209,length(abs(uv)-.21)));
        if(length(p)<.402&&p.x>.048)c*=.71+.33*step(.46,fract(length(p)*39.));
        if(uv.y>.332&&uv.x<.28&&uv.x>-.417)c=mix(ink,paper,step(.49,fract(uv.x*23.)));
    }
    return c*(.92+.16*noise(uv*203.));
}
vec3 textile(vec2 uv){
    vec2 p=abs(uv);
    float d=max(p.x,p.y);
    vec2 q=abs(fract((p+.037)*vec2(9.,11.))-.5);
    float f=q.x+q.y;
    vec3 sand=vec3(.76,.525,.292),wine=vec3(.51,.161,.097),blue=vec3(.112,.225,.214);
    vec3 c=mix(wine,wine*.684,step(.365,f));
    if(d>.366)c=mix(blue,sand,step(.31,abs(f-.46)));
    if(abs(d-.37)<.02||abs(d-.475)<.014)c=mix(sand,wine,step(.495,fract(d*197.)));
    if(d>.489)c=blue;
    if(f<.203)c=mix(sand,blue,step(.083,f));
    float diamond=dot(p,vec2(1.34,1.09));
    if(diamond<.283)c=mix(blue,sand,step(.44,fract(diamond*16.))*.69);
    if(diamond<.194)c=mix(wine,sand,step(.295,f));
    return c*(.97+.077*sin(uv.y*335.));
}
float voxel(vec3 p,float level){
    return textureLod(density,(p+vec3(4.5,.125,3.75))/vec3(9.,3.5,7.5),level).r;
}
float nearField(vec3 n){
    float q=voxel(wp+n*.054,1.)*.5+voxel(wp+n*.112,2.1)*.76+voxel(wp+n*.225,3.2)*.87
            +voxel(wp+n*.39,4.)*.72;
    return .182+.818*exp(-2.02*max(0.,q-.13));
}
// Cast the clerestory and mullions along the same line through the dust and onto the set.
float frameDistance(vec2 q){
    float dx=abs(q.x-sash.x);
    float fixedBars=abs(fract((q.x+4.)/.88333+.5)-.5)*.88333;
    if(abs(q.y-sash.y)>pane.y)return fixedBars;
    float sliding=min(abs(dx-sash.w),abs(dx-(pane.x+sash.w)));
    // Above and below the sliders the central post remains fixed.
    return min(sliding,dx<pane.x*.5?pane.x-dx:fixedBars);
}
float aperture(vec3 p){
    vec2 q=p.xy+vec2(.51,.316)*(p.z+3.65);
    float frame=smoothstep(.0,.09,2.63-abs(q.x+1.35))*smoothstep(.0,.12,1.14-abs(q.y-1.68));
    float gap=smoothstep(.012,.094,frameDistance(q));
    float blind=.32+.68*smoothstep(-.82,.52,sin(137.*q.y));
    return frame*gap*mix(1.,blind,smoothstep(2.28,2.36,q.y));
}
// Project a distant source through the actual bay, steel bars and blinds.
// The occupancy mip chain supplies softer shadows behind the furniture.
float lightningWindow(vec3 p,vec3 l){
    float depth=max(p.z+3.65,0.);
    vec2 q=p.xy+l.xy*(depth/max(.13,-l.z));
    float softness=.014+.011*depth;
    float frame=smoothstep(0.,softness,2.65-abs(q.x+1.35))*smoothstep(0.,softness,1.127-abs(q.y-1.677));
    float mullion=frameDistance(q);
    float rail=min(abs(q.y-.99),abs(q.y-2.458));
    float gap=smoothstep(.018,.038+softness,min(mullion,rail));
    float slats=.19+.81*smoothstep(-.55,.51,sin((q.y-2.75)*151.767));
    return frame*gap*mix(1.,slats,smoothstep(2.25,2.31,q.y));
}
float stormShadow(vec3 p,vec3 l){
    float optical=0.,d=.105;
    for(int k=0;k<8;k++){
        vec3 q=p+l*d;
        if(q.z< -3.48)break;
        optical+=voxel(q,min(3.2,.45+.41*float(k)));
        d=d*1.59+.057;
    }
    return exp(-2.23*optical);
}
void main(){
    int tag=int(attrs.x+.5),m=tag;
    if(tag==38)m=0;
    if(tag==31||tag==33)m=1;
    if(tag==32||tag==34||tag==36||tag==37)m=2;
    if(tag==25)m=14;
    if(tag==26)m=12;
    if(tag==28)m=13;
    if(tag==29)m=11;
    vec3 n=normalize(wn),v=normalize(eye-wp);
    if(dot(n,v)<0.)n=-n;
    if(mirrorPass&&wp.y<.001)discard;
    vec3 a=abs(n);
    vec2 uv=a.y>.67?wp.xz:(a.x>a.z?wp.zy:wp.xy);
    vec2 local=a.y>.67?unitPos.xz:(a.x>a.z?unitPos.zy:unitPos.xy);
    float r=attrs.z, pat=attrs.y, occ=1.;
    vec3 base=color;
    float rough=.68, metal=0.,broad=cloud(uv*5.),fine=grain(uv*1.5),gn=grain(uv*.37);
    if(tag==27&&!clay){
        float level=playing*(1.-smoothstep(.12+.75*vu,.16+.75*vu,pat));
        outputColor=vec4(mix(vec3(.038,.092,.076),mix(vec3(1.,.51,.085),vec3(1.,.086,.036),step(.8,pat))*2.7,level),1.);return;
    }
    if((m==9||m==35)&&!clay){
        vec3 ray=-v;
        float iz=1./max(.02,-ray.z);
        vec3 city=wp+ray*((wp.z-pane.z)*iz);
        vec2 atSash=wp.xy+ray.xy*((wp.z-sash.z)*iz);
        vec2 offset=abs(atSash-sash.xy);
        if(m==9&&offset.y<pane.y&&offset.x<sash.w){
            outputColor=vec4(outdoors(city,ray),1.);return;
        }
        vec2 drops=m==35?wp.xy-vec2(pat*sash.w,0.):wp.xy;
        outputColor=vec4(glass(city,ray,drops),0.);return;
    }
    if(m==4&&!clay){outputColor=vec4(color*color*glow*max(3.4,pat),1.);return;}
    if(m==5&&!clay){
        float rib=.96+.054*sin(unitPos.y*208.)+.021*sin(atan(unitPos.x,unitPos.z)*46.);
        rib*=.72+.37*cloud(lp.xy*18.)+.18*fine;
        rib*=1.-.19*band(fract(acos(clamp(unitPos.y*1.998,-.999,.999))*5.73)-.5,.038);
        outputColor=vec4(glow*vec3(1.,.564,.23)*rib*(.739+2.94*pow(sat(dot(n,v)),1.4))*(1.+gn*.31),1.);return;
    }
    if(m==0){
        base*=.86+.18*broad+.08*gn+.1*fine;
        if(dims.y>2.&&min(dims.x,dims.z)>.14){
            vec2 panel=fract(uv/vec2(1.1,.797));
            base*=1.-.24*band(min(panel.x,panel.y),.004);
            float pin=length(abs(panel-.5)-vec2(.361,.321));
            base*=1.-.42*(1.-smoothstep(.009,.023,pin));
        }
    }
    if(m==1||m==7){
        vec2 p=uv;
        if(m==1){
            if(dims.y>max(dims.x,dims.z)&&a.y<.67)p=p.yx;
            if(dims.z>dims.x&&a.y>.67)p=p.yx;
            p+=r*33.;
        }else{
            p=wp.zx;
            float index=floor(p.y/.174);
            p.x+=hash(vec2(index,11.))*1.85;
            vec2 tile=vec2(p.x/1.86,p.y/.174);
            base*=.795+.299*hash(floor(tile));
            vec2 edges=(.5-abs(fract(tile)-.5))*vec2(1.86,.174);
            base*=1.-.72*band(min(edges.x,edges.y),.00115);
            p.x+=index*2.;
        }
        float swirl=cloud(p*vec2(.91,7.34));
        p.y+=.025*swirl+.0021*sin(p.x*8.)+.007*noise(p*2.);
        float grain1=noise(p*vec2(3.,112.)),grain2=noise(p*vec2(12.,385.));
        base*=.625+.381*swirl+.255*grain1+.16*grain2+.1*fine;
        rough=.355+.169*grain1;
    }
    if(m==2){rough=.32+.085*broad;metal=.72;base*=.88+.147*broad+.116*fine;}
    if(m==16&&pat!=0.){
        // Textile grain stays attached to the moving cloth.
        uv=lp.xy;
        broad=cloud(uv*5.);fine=grain(uv*1.5);gn=grain(uv*.37);
        base*=.87+.18*smoothstep(-.31,.36,unitPos.z);
        base*=1.-.23*band(unitPos.y+.478,.003);
    }
    if(m==3||m==16||m==21||m==6){
        if(m==21){base*=.84+.286*step(.392,fract((local.x+local.y)*12.));base+=.08*band(abs(local.y)-.349,.026);}
        if(m==6)base=mix(textile(unitPos.xz),vec3(.333,.219,.15),.125);
        base*=.876+.147*broad+.179*fine+.141*gn+.041*sin(uv.x*1227.)*sin(uv.y*1122.);
        rough=.67;
    }
    if(m==10||m==11)base=printArt(local,m==10?pat:3.+pat+r*3.);
    if(m==12||m==18){base*=.926+broad*.102;rough=.19;metal=.11;}
    if(m==13){base*=.818+.118*cos(uv.x*788.)*cos(uv.y*789.)+.26*gn;rough=.55;}
    if(m==14){base*=.76+.356*sin(length(lp.xz)*2690.);rough=.168;metal=.68;}
    if(tag==26 && a.y>.9){
        // Off-centre geometric ink stamp makes the rotating label legible.
        vec2 q=unitPos.xz;
        vec3 ink=.46+.32*cos(vec3(.2,2.4,4.6)+album*1.17);
        base=mix(ink,vec3(.96,.81,.54),max(arc(q,.405,.012),step(.05,q.x)*step(abs(q.y),.27)));
        base=mix(base,ink,band(q.y-.074,.021)*step(.11,q.x));
    }
    if(m==15){
        base*=.74+.48*broad+.142*gn+.079*fine;
        if(dims.y>.85){
            vec2 tile=uv*vec2(9.,4.5);
            vec2 f=.5-abs(fract(tile)-.5);
            base*=.78+.325*hash(floor(tile));
            base=mix(base,vec3(.362,.331,.28),band(min(f.x,f.y),.012));
        }
        rough=.31;
    }
    if(m==17){
        vec2 leaf=unitPos.xy;float k=leaf.y*24.-abs(leaf.x)*4.1+leaf.x*leaf.x*1.1;
        base*=.79+.28*noise(vec2(k*3.,r))+.196*band(leaf.x,.016)+.075*band(fract(k)-.5,.053);
        rough=.36;
    }
    if(m==19){
        base*=.94+.102*gn;
        if(abs(local.y)<.338&&abs(local.x)<.24)base*=.64+.489*step(.45,fract(local.y*31.+r*6.));
        if(abs(local.y)>.366&&abs(local.y)<.398)base=mix(base,vec3(.825,.65,.32),.76);
    }
    if(clay){base=vec3(.76);rough=.87;metal=0.;}
    vec3 albedo=pow(max(base,vec3(.002)),vec3(2.12));
    vec3 dpos=vec3(wp.x,wp.y,wp.z+3.65);
    float vn=sat(dot(n,v));
    float dist=length(eye-wp);
    vec3 lit=vec3(.037,.043,.043)+vec3(.074,.052,.028)*(.65+.35*n.y)*glow;
    vec3 spec=vec3(0);
    float w=sat((1.815-wp.x)*1.91);
    float humid=exp(-max(0.,dpos.z)*.385);
    vec3 window=vec3(clamp(wp.x,-3.85,1.16),clamp(wp.y,.935,2.27),-3.76);
    vec3 ld=normalize(window-wp);
    vec3 env=vec3(.178,.657,.816)*sky*humid*w;
    lit+=env*(.142+.62*max(0.,dot(n,ld)));
    vec3 R=reflect(-v,n);
    vec3 behind=wp+R*(dpos.z/max(.01,-R.z));
    float hwin=sat(3.-abs(behind.x+1.35))*sat(1.61-abs(behind.y-1.68))*step(R.z,0.);
    spec+=hwin*vec3(.091,.326,.421)*(.28+.86*metal)*(1.1-rough)*sky*w;
    for(int i=0;i<9;i++){
        vec3 delta=lights[i]-wp;
        float d2=dot(delta,delta);
        vec3 l=delta*inversesqrt(d2+.0001);
        float nl=dot(n,l);
        float vis=1.;
        if(i>=4&&d2>6.)continue;
        if(i==0)vis=shadow(sh0,-delta,n);
        if(i==1)vis=shadow(sh1,-delta,n);
        if(i==2)vis=shadow(sh2,-delta,n);
        if(i==3)vis=shadow(sh3,-delta,n);
        if(i==6||i==7)vis*=w;
        if(i>=4)vis*=1.-smoothstep(3.,6.,d2);
        float fall=1./(.208+d2);
        vec3 energy=glow*watts[i]*fall;
        float nd=max(0.,nl);
        if(m==17||m==16)nd+=.31*max(0.,-nl);
        lit+=energy*(vis*nd+.061+.036*nd);
        float ndh=max(0.,dot(n,normalize(l+v)));
        float power=2./(rough*rough*rough*rough+.006);
        vec3 fres=mix(vec3(.042),albedo,metal)+.22*pow(1.-vn,4.);
        spec+=energy*vis*nd*fres*((power+2.)*.118)*pow(ndh,power);
    }
    float edge=min(4.45-abs(wp.x),3.65-abs(wp.z));
    if(a.y<.67)occ*=.63+.37*smoothstep(.0,.43,min(wp.y,3.18-wp.y));
    else occ*=.51+.49*smoothstep(.0,.365,edge);
    // Concealed headboard strip and worktop wash are finite linear luminaires.
    vec3 head=vec3(clamp(wp.x,2.17,4.31),1.16,-3.306)-wp;
    vec3 rail=vec3(clamp(wp.x,.234,4.24),1.839,3.23)-wp;
    lit+=glow*step(1.89,wp.x)*step(wp.z,0.)*vec3(.314,.129,.039)
        *(.24+max(0.,dot(n,normalize(head))))/(.179+dot(head,head));
    lit+=glow*step(.1,wp.x)*step(2.5,wp.z)*step(wp.y,1.94)*vec3(.35,.204,.081)
        *(.16+max(0.,dot(n,normalize(rail))))/(.155+dot(rail,rail));
    float contact=nearField(n);
    vec3 shaft=normalize(vec3(.51,.316,-1.));
    float beam=aperture(wp)*exp(-.25*dpos.z)*w;
    // Reflected red light from the vertical sign, attenuated along the bay.
    float spill=exp(-.82*abs(wp.x-.45)-.58*abs(dpos.z));
    lit+=vec3(.64,.057,.018)*spill*(.4+max(0.,-n.z))*sky;
    // Linear accents pick out the receiver controls and metalwork.
    if(m==2||m==12||m==14||m==18){
        float strip=exp(-33.*abs(R.z+.14))*max(R.y,0.);
        spec+=vec3(.65,.38,.18)*glow*strip*(.28+metal);
    }
    lit+=vec3(.352,.664,.74)*sky*beam*max(dot(n,shaft),0.);
    if(flash>0.){
        vec3 ice=vec3(.52,.711,1.);
        vec3 src=strike-wp;
        // The bright section extends vertically above the strike.
        vec3 l=normalize(vec3(src.x,.26*length(src.xz),src.z));
        float direct=lightningWindow(wp,l)*w;
        if(direct>.001)direct*=stormShadow(wp+n*.066,l);
        float diffusion=(.056+.31*exp(-.32*dpos.z))*(.15+.85*w);
        float wrap=sat(.5+.5*dot(n,ld));
        lit+=flash*ice*(direct*(.15+2.7*max(0.,dot(n,l)))+
             diffusion*(.66+2.3*wrap)+.016);
        float glint=pow(sat(dot(R,l)),mix(104.,8.,rough));
        spec+=flash*ice*(.095+metal+.17*(1.-rough))*(direct*glint*3.7+hwin*.87*w);
    }
    float rim=pow(1.-vn,3.);
    if(m==3||m==16||m==17||m==21)spec+=.245*rim*(lit+env)*base;
    if(m==3||m==21||m==6){
        float nap=grain(uv*2.21);
        albedo*=.92+.116*cloud(uv*13.)+.19*nap;
        spec+=.048*rim*(.61+.39*nap)*lit;
    }
    vec3 col=(albedo*lit*(1.-metal*.47)+spec)*occ*contact;
    if(!clay){
        if(tag>=22&&tag<=24)col+=albedo*(tag==24?.59:.221);
        if(tag==26)col+=albedo*.22;
        if(tag==29&&abs(pat-album)<.1)col+=playing*(.12*albedo+vec3(.048,.018,.003));
        if(tag==25)col+=vec3(.091,.066,.04)*pow(abs(normalize(lp.xz+vec2(.0001)).x),19.)*playing;
    }
    if(m==7&&!mirrorPass&&!clay){
        vec2 q=gl_FragCoord.xy/screen;
        vec2 offset=vec2(gn*.004,fine*.006+.004*(broad-.5));
        vec3 ref=textureLod(mirrored,q+offset,2.4+vn*1.75+fine*.72).rgb;
        col+=ref*(.163+.481*pow(1.-vn,3.))*(.81+.25*broad);
    }
    float fog=1.-exp(-dist*haze);
    col=mix(col,vec3(.048,.104,.115)*(w*.75+.26)*sky,fog);
    if(!mirrorPass){
        float mist=0.; float offset=hash(floor(gl_FragCoord.xy));
        for(int k=0;k<18;k++){
            vec3 sampleP=eye-v*(float(k)+offset)*dist/18.;
            mist+=aperture(sampleP)*exp(-.47*(sampleP.z+3.65))*sat((1.61-sampleP.x)*1.35);
        }
        col+=mist*(dist/18.)*vec3(.019,.046,.051)*sky;
        if(flash>0.)col+=flash*vec3(.043,.081,.156)*fog*(.43+2.6*humid)*w;
    }
    for(int i=0;i<5;i++){
        vec3 l=lights[i]-eye;
        float t=clamp(dot(l,-v),0.,dist);
        float d=length(l+v*t);
        col+=watts[i]*glow*.085*exp(-3.27*d);
    }
    outputColor=vec4(max(col,vec3(0)),1.);
}
