#version 300 es
precision highp float;
precision highp sampler2D;
precision highp sampler2DShadow;
precision highp usampler3D;
in vec3 wp,wn,lp,unitPos,lc;
flat in vec3 color,attrs,dims;
uniform vec3 eye,grade,viewer;
uniform vec3 rightV,upV,forwardV;
uniform vec2 screen,vanityPlane;
uniform float time,plane,day;
uniform bool mirrorPass,clay,compact,summer,reuseFloor;
uniform vec3 priorEye,priorRight,priorUp,priorForward;
uniform sampler2D leafMap,rugMap,printMap;
uniform sampler2D lights,mirrored,grainMap,signs;
uniform highp samplerCube rangeProbe;
uniform usampler3D clusters;
uniform highp sampler2DArray materials,decor;
void surface(int index,vec2 uv,vec3 T,vec3 B,vec3 mean,float pigment,float strength,
             inout vec3 c,inout vec3 N,inout float rough){
    vec2 t=uv*vec2(1.,-1.);
    vec2 dx=dFdx(t),dy=dFdy(t);
    vec3 albedo=textureGrad(materials,vec3(t,float(2*index)),dx,dy).rgb;
    vec3 data=textureGrad(materials,vec3(t,float(2*index+1)),dx,dy).rgb;
    vec3 pattern=albedo/mean;
    pattern=mix(vec3(dot(pattern,vec3(.26,.6,.14))),pattern,.4);
    c*=mix(vec3(1.),clamp(pattern,.29,1.94),pigment);
    vec2 bump=(data.xy*2.-1.)*strength;
    N=normalize(N+T*bump.x+B*bump.y);
    rough=clamp(mix(rough,data.b,.61),.12,.96);
}
uniform sampler2DShadow sunDepth,lampDepth;
uniform ivec4 lampIds;
float localShadow(int index,vec3 delta,vec3 N,float nl){
    if(delta.y<.112||nl<.012)return 1.;
    int k=lampIds.x==index?0:lampIds.y==index?1:lampIds.z==index?2:lampIds.w==index?3:-1;
    if(k<0)return 1.;
    vec3 v=delta-N*.019;
    vec2 st=vec2(-v.x,v.z)/(2.031*v.y);
    float fade=smoothstep(.783,.958,max(abs(st.x),abs(st.y)));
    if(fade>=1.)return 1.;
    vec2 uv=(st*.5+.5+vec2(float(k%2),float(k/2)))*.5;
    float z=169./(169.-.046)*(1.-.046/max(.047,v.y-.007));
    float d=(1.824+.934*v.y)/float(textureSize(lampDepth,0).x);
    vec2 r=vec2(.0,d);
    float sum=0.;
    int taps=compact?4:8;
    for(int j=0;j<8;j++){
        if(j==taps)break;
        sum+=textureLod(lampDepth,vec3(uv+r*sqrt((float(j)+.47)/float(taps)),z),0.);
        r=mat2(-.73737,.67549,-.67549,-.73737)*r;
    }
    return mix(.075+.925*sum/float(taps),1.,fade);
}
uniform highp sampler3D density,indirectMap,windows;
vec4 lightField(vec3 p){
    vec3 uv=(p+vec3(42.,4.,34.))/vec3(84.,18.,68.);
    bool paired=textureSize(indirectMap,0).y==72;
    vec3 tc=clamp(uv,0.,1.);
    if(paired)tc.y=clamp(tc.y,.5/36.,35.5/36.)*.5;
    vec4 q=textureLod(indirectMap,tc,0.);
    vec3 indirect=q.rgb*q.rgb*1.381;
    if(paired){
        vec3 skylight=textureLod(indirectMap,tc+vec3(0.,.5,0.),0.).rgb;
        indirect+=skylight*skylight*1.381*mix(.105,1.16,day);
    }
    vec3 d=abs(uv-.5)*2.;
    float exterior=smoothstep(.95,1.,max(d.x,max(d.y,d.z)));
    return mix(vec4(indirect,q.a),vec4(0.,0.,0.,1.),exterior);
}
float volume(vec3 p,float lod){
    if(abs(p.x)>41.9||abs(p.z)>33.8)return 0.;
    return textureLod(density,(p+vec3(42.,4.,34.))/vec3(84.,18.,68.),max(0.,lod-(textureSize(density,0).x<504?1.:0.))).r;
}
out vec4 pixel;
#define PI 3.14159265
float sat(float v){return clamp(v,0.,1.);}
float hash(vec2 p){vec3 a=fract(vec3(p.xyx)*vec3(.1031,.1030,.0973));a+=dot(a,a.yzx+33.33);return fract((a.x+a.y)*a.z);}
float noise(vec2 p){return texture(grainMap,(p+.5)/512.).r;}
float cloud(vec2 p){return noise(p)*.55+noise(p*2.04)*.26+noise(p*4.3)*.13+noise(p*9.1)*.06;}
// A differential height in metres, in the object's own fabric chart. Recover
// its tangent gradient in world space across rotations and folds. The cap on
// the gradient keeps undersampled yarn and grazing silhouettes well behaved.
vec3 relief(vec3 N,float h){
    vec3 u=dFdx(wp),v=dFdy(wp);
    vec3 gu=cross(v,N),gv=cross(N,u);
    float area=dot(u,gu);
    vec3 slope=(gu*dFdx(h)+gv*dFdy(h))*sign(area)/max(1.e-9,abs(area));
    return normalize(N-slope*min(1.,.413*inversesqrt(max(1.e-7,dot(slope,slope)))));
}
// Interpolate between offset slices of the grain texture. This avoids shear
// and projection stretches where the mountain slope changes abruptly.
float terrainNoise(vec3 p){
    vec2 i=floor(p.z)*vec2(31.,57.)+p.xy;
    float f=fract(p.z);
    return mix(noise(i),noise(i+vec2(31.,57.)),f*f*(3.-2.*f));
}
float weaveBand(float phase){
    return sin(phase)*(1.-smoothstep(.894,3.142,fwidth(phase)));
}
float grid(vec2 p,float line){
    vec2 d=abs(fract(p)-.5);
    vec2 w=max(fwidth(p),vec2(.0001));
    vec2 q=smoothstep(.5-line-w*.5,.5-line+w*.5,d)*(1.-smoothstep(.12,.85,w));
    return max(q.x,q.y);
}
vec3 scenery(vec3 ray){
    vec3 ground=mix(vec3(.516,.572,.664),vec3(.214,.196,.162),float(summer));
    return mix(ground*(.24+.76*day),textureLod(rangeProbe,ray,0.).rgb,smoothstep(-.21,.015,ray.y));
}
vec3 flames(vec2 uv){
    float t=time*1.394;
    float y=uv.y;
    vec2 q=uv*vec2(8.,2.782);
    float wind=cloud(vec2(q.x*1.831,q.y-t))-.5;
    y=y*(.91+.28*noise(vec2(q.x*1.372,t*.579)));
    q.x+=y*(wind*1.49+.263*sin(t*2.+q.x*1.6));
    float wisps=cloud(vec2(q.x*3.197,q.y*1.774-t*2.54));
    float detail=noise(vec2(q.x*14.19+wisps*4.13,q.y*4.81-t*5.147));
    float h=cloud(vec2(q.x*.798,q.y*.75-t*.771));
    float edge=smoothstep(.0,.095,min(uv.x,1.-uv.x));
    float flame=clamp((wisps*.673+h*.527+.082*detail-.339-y*.772)*4.16,0.,1.51);
    float embers=(.586+.64*detail)*exp(-10.9*y);
    vec3 hot=mix(vec3(1.768,.178,.011),vec3(3.041,1.278,.158),sat(flame-.122));
    vec3 fire=hot*flame*flame+vec3(2.43,.551,.076)*embers;
    fire+=vec3(.312,.046,.007)*exp(-y*3.84)*h;
    return mix(vec3(.008,.006,.004),fire+.003,edge*(1.-smoothstep(.802,1.,uv.y)));
}
// Normal-incidence reflectance of a dielectric with a finite GGX lobe.
// Treat the sun as an extended source; avoid a singular highlight on wet stone.
vec3 sunGlint(vec3 R,vec3 L,float nv,float f0,float rough,vec3 tint){
    float a=max(.052,rough*rough);
    float sin2=max(0.,1.-dot(R,L))*.5;
    float e=a*a+sin2*(1.-a*a);
    float lobe=a*a/(e*e*4.*PI);
    vec3 F=mix(tint*f0,vec3(1.),pow(1.-nv,5.));
    return min(vec3(2.68),F*lobe/(.49+.57*nv));
}
float shadow(vec3 coord){
    // Nine bilinear depth samples approximate a soft solar edge.
    vec2 d=1./vec2(textureSize(sunDepth,0));
    float s=0.;
    // A screen-space rotation avoids repeating the same taps on every wall.
    float turn=fract(52.982*fract(dot(gl_FragCoord.xy,vec2(.06711056,.00583715))))*6.2831853;
    vec2 u=vec2(cos(turn),sin(turn));
    int samples=compact||mirrorPass?4:9;
    for(int j=0;j<9;j++){
        if(j>=samples)break;
        vec2 offset=u*sqrt(float(j)+.35)*(compact?.623:.847)*d;
        s+=textureLod(sunDepth,coord+vec3(offset,-.00124),0.);
        u=mat2(-.73737,.67549,-.67549,-.73737)*u;
    }
    return s/float(samples);
}
// Directional inscattering through a low, stratified haze. Evaluate optical
// visibility in the actual solar depth field, including awnings and trees.
float volumeSun(vec3 end,float span){
    vec3 start=vec3((eye.x-.56*eye.y)/64.,(eye.z-.44*eye.y)/61.,(9.-eye.y)*.044)*.5+.5;
    float jitter=fract(52.982*fract(dot(gl_FragCoord.xy,vec2(.06711056,.00583715))));
    float weight=0.;
    int count=compact?3:6;
    for(int j=0;j<6;j++){
        if(j==count)break;
        float t=(float(j)+jitter)/float(count);
        vec3 pos=mix(start,end,t);
        float height=mix(eye.y,wp.y,t);
        weight+=textureLod(sunDepth,pos,0.)*exp(-.076*max(0.,height));
    }
    return (1.-exp(-.00431*min(span,69.)))*weight/float(count);
}
// The outdoor scene is metered brighter when viewed from an interior.
// Fade through the actual balcony plane as the camera walks out. This
// remains zero when the camera is already outside or on a different floor.
float viewThroughWindow(){
    if(day<.01||abs(viewer.z-wp.z)<.137)return 0.;
    ivec3 cell=ivec3(floor(viewer.x)+52.,floor(viewer.z)+48.,floor(viewer.y/3.2)+1.);
    vec4 pane=texelFetch(windows,clamp(cell,ivec3(0),ivec3(103,95,4)),0);
    float inside=(pane.y-viewer.z)*pane.w;
    float outside=(wp.z-pane.y)*pane.w;
    return day*smoothstep(.08,1.882,inside)*smoothstep(.043,.94,outside);
}
// Oriented solid angle of a rectangular light. Integrating the four arcs
// on the unit sphere gives a vector whose projection is diffuse irradiance.
// The argument stays well conditioned even at a grazing view of a tall pane.
vec3 apertureEdge(vec3 a,vec3 b){
    // Rational fit of acos(x)/sqrt(1-x*x) on the positive half, with
    // < 0.000002 absolute error. Avoid four transcendental calls per panel.
    float c=clamp(dot(a,b),-.99999,1.);
    float x=abs(c);
    float k=(1.5707963+x*(.90607033+.02606423*x))/(1.+x*(1.21340514+.2895234*x));
    if(c<0.)k=PI*inversesqrt(1.-c*c)-k;
    return cross(a,b)*k;
}
vec3 apertureMoment(vec3 delta,float halfWidth){
    vec3 u=vec3(halfWidth,0.,0.), v=vec3(0.,1.087,0.);
    vec3 a=normalize(delta-u-v), b=normalize(delta+u-v);
    vec3 c=normalize(delta+u+v), d=normalize(delta-u+v);
    return (apertureEdge(a,b)+apertureEdge(b,c)+apertureEdge(c,d)+apertureEdge(d,a))*(sign(delta.z)/6.2831853);
}
void main(){
    int m=int(attrs.x+.5);
    bool wallMirror=vanityPlane.y!=0.;
    float clipDistance=wallMirror?(wp.x-vanityPlane.x)*vanityPlane.y:wp.y-plane;
    if(mirrorPass&&(clipDistance<.01||m==13||m==27||m==21))discard;
    vec3 V=normalize(eye-wp),N=normalize(wn);
    if(dot(N,V)<0.)N=-N;
    vec3 geomN=N;
    vec3 A=abs(N);
    float dist=length(eye-wp);
    // Resolve wind-deformed cutouts before doing any opaque material samples.
    if(m==30){
        vec4 sprig=texture(leafMap,vec2(.5+unitPos.x,.5-unitPos.y));
        if(sprig.a<.412)discard;
        float sunVis=shadow(lc);
        float canopy=.47+.51*attrs.y+.19*attrs.z;
        vec3 sunRay=normalize(vec3(.56,1.,.44));
        float through=pow(sat(dot(-V,sunRay)),3.);
        float litFace=dot(sunRay,N);
        // A soft retroreflecting upper surface and warmer light through the blades.
        float extraLight=sat(.48-.57*litFace)*(.38+.62*through);
        vec3 leaf=pow(max(sprig.rgb,vec3(.0)),vec3(2.06))*vec3(.467,.56,.841);
        leaf*=mix(vec3(.784,.953,1.128),vec3(1.246,1.045,.816),attrs.z);
        float sunlit=smoothstep(.28,.72,cloud(wp.xz*.53+wp.y*.22));
        canopy*=.648+.719*sunlit;
        float rim=pow(1.-sat(abs(dot(N,V))),2.);
        leaf+=vec3(.017,.023,.006)*(sunlit+.31)*rim;
        vec3 diffuse=mix(vec3(.183,.259,.362),vec3(.367,.524,.683),day)*(.85+.27*abs(N.y));
        diffuse+=sunVis*(.29+1.19*day)*(vec3(1.,.879,.677)*(.61+.45*abs(litFace))+extraLight*vec3(.789,.754,.232));
        float wax=pow(sat(dot(reflect(-V,N),sunRay)),21.)*sunVis*(.025+.094*day);
        float air=1.-exp(-max(dist-6.,0.)*grade.z*.699);
        pixel=vec4(mix(leaf*diffuse*canopy*(1.+.856*viewThroughWindow())+vec3(.97,.99,.881)*wax,vec3(.127,.186,.284)*(1.+day*.441),air),1.);
        return;
    }
    bool flatY=A.y>.68;
    vec2 uv=flatY?wp.xz:A.x>A.z?wp.zy:wp.xy;
    vec3 T=flatY||A.x<=A.z?vec3(1.,0.,0.):vec3(0.,0.,1.);
    vec3 B=flatY?vec3(0.,0.,1.):vec3(0.,1.,0.);
    vec3 c=color;
    float micro=noise(uv*285.);
    float g=noise(uv*57.);
    float broad=noise(uv*2.64);
    float rough=.78;
    float spec=.032;
    float ao=1.;
    float variation=0.;
    vec3 emission=vec3(0.);
    if(m==49||m==50){
        // Mid-distance ridges and forest. These samples are outside the hotel
        // light grid and its shadow footprint, so never clamp the site lighting
        // to the edges of the field. Slope and aspect drive the snow line.
        vec3 sunDir=normalize(vec3(.56,1.,.44));
        float lee=.627*terrainNoise(wp*.113)+.373*terrainNoise(wp*.314);
        float grit=.67*terrainNoise(wp*1.73)+.33*terrainNoise(wp*3.66);
        float up=sat(N.y);
        float sunFace=dot(sunDir,N);
        float rock=1.-smoothstep(.324,.755,up+.717*(grit-.5)+.348*(lee-.5));
        vec3 base;
        if(m==49){
            // A layered tree line on steep terrain. Use a separate chart for
            // crowns to keep them visible on faces pointing down the valley.
            vec3 stand=wp*vec3(1.,.657,1.);
            float crowns=terrainNoise(stand*2.92+grit*.45);
            float grove=smoothstep(.338,.663,.54*lee+.26*grit+.386*crowns-.101);
            float needles=terrainNoise(stand*8.52+grit*2.);
            vec3 grass=color*mix(vec3(.857,.986,.653),vec3(1.062,1.124,.751),lee);
            vec3 forest=mix(vec3(.106,.206,.163),vec3(.332,.441,.205),smoothstep(.249,.754,crowns));
            vec3 meadow=mix(grass,forest,grove);
            float dry=smoothstep(.21,.86,sunFace-.319*(lee-.5));
            vec3 scree=mix(vec3(.206,.221,.214),vec3(.443,.393,.331),dry);
            float layer=.744+.512*noise(vec2(wp.x*.533+wp.z*.591,wp.y*2.319+grit));
            if(!summer)meadow=mix(vec3(.113,.181,.272),vec3(.289,.36,.43),crowns);
            base=mix(meadow,scree*layer,rock);
            base*=.582+.357*crowns+.464*needles;
            float frost=smoothstep(.392,.777,up+.41*(lee-.5)+.39*(grit-.5)-.24*dry+.008*wp.y);
            if(summer)frost*=smoothstep(27.,33.,wp.y)*.511;
            base=mix(base,vec3(.819,.869,.921)*(.91+.181*grit),frost);
            base*=.765+.406*grit+.073*lee;
        }else{
            float whorl=cloud(vec2(dot(lp.xz,vec2(.327,-.733)),lp.y*2.413));
            float bough=smoothstep(.34,.68,.46*whorl+.298*grit+.24*up+.129*unitPos.y);
            float tips=terrainNoise(wp*vec3(3.38,6.73,3.38));
            base=color*(.563+.284*unitPos.y+.311*grit+.452*whorl+.394*tips);
            base+=vec3(.043,.053,.046)*smoothstep(.49,.812,whorl+.354*unitPos.y);
            if(!summer)base=mix(base*vec3(.661,.774,1.017),vec3(.719,.788,.901)*(.92+.186*grit),bough);
            up=.387+.287*up+.194*unitPos.y;
            sunFace=.316+.562*sunFace;
        }
        vec3 sky=mix(vec3(.168,.214,.298),vec3(.522,.675,.884),day);
        vec3 light=sky*(.43+.479*up)+
            mix(vec3(.312,.218,.143),vec3(.886,.694,.476),day)*sat(sunFace)*(.52+.68*lee);
        float distanceAir=1.-exp(-grade.z*max(0.,dist-16.)*(summer?.528:.843));
        vec3 horizon=mix(vec3(.112,.158,.242),vec3(.244,.357,.534),day);
        horizon+=vec3(.073,.037,.017)*smoothstep(9.,28.,wp.y)*(1.-day);
        pixel=vec4(mix(pow(max(base,vec3(.001)),vec3(2.16))*light,horizon,distanceAir),1.);
        return;
    }else if(m==33){
        float center=length(unitPos.xz);
        c*=.694+.387*center+.278*micro;
        float petal=mix(.41,1.16,smoothstep(-.37,.278,unitPos.y));
        c*=petal;
        emission=pow(color,vec3(2.2))*(.071+.109*petal)*petal;
        rough=.584;
    }else if(m==36||m==37){
        float grit=noise(wp.xz*271.);
        float aggregate=cloud(wp.xz*87.17);
        float wet=smoothstep(.272,.716,cloud(wp.xz*1.34+aggregate*.318));
        float tire=smoothstep(.82,.997,abs(cos((wp.z-36.8)*1.616)));
        c*=(.738+.291*grit+.267*aggregate)*(1.-.163*tire-.168*wet);
        if(m==36)c*=.719+.349*step(.307,grit);
        if(m==37){
            float band=abs(wp.z-(wp.z>0.?37.52:-33.961));
            float seal=abs(sin(wp.x*.416+.067*noise(wp.xz*5.67)+.051*cloud(wp.xz*38.)));
            float repair=1.-smoothstep(.006,.021+fwidth(seal),seal);
            c*=(.93+.098*noise(uv*2.53))*(1.-.259*repair)*(.75+.25*(1.-smoothstep(2.89,3.56,band)));
            wet=sat(wet*.82+.49*smoothstep(2.154,3.534,band));
        }
        rough=mix(.756,.238,wet);spec=.061;
        variation=.127*(grit-.5)+.128*(aggregate-.5);
    }else if(m==31||m==32){
        float bark=cloud(uv*vec2(38.,6.1)+noise(uv*4.113));
        if(m==31){
            float knots=smoothstep(.678,.849,noise(uv*vec2(8.,24.)+bark*.391));
            float scar=smoothstep(.731,.89,noise(uv*vec2(4.13,82.)+bark*.297));
            vec3 pearl=vec3(.693,.676,.611)*(.81+.294*bark);
            c=mix(c,pearl,smoothstep(.069,.171,dims.x)*.872);
            c*=(1.-.633*knots)*(1.-.421*scar);
        }
        c*=.513+.826*bark;
        c*=1.-.222*smoothstep(.64,.79,noise(uv*vec2(3.61,44.1)));
        rough=.89;
    }else if(m==1||m==6||m==15||m==19){
        if(m==6){
            rough=.379;
            surface(1,uv.yx/2.07,B,T,vec3(.635,.463,.329),.877,.752,c,N,rough);
            // Directional abrasion stays local to the plank grain.
            float fibre=noise(uv*vec2(186.,3.7));
            c*=.952+.096*fibre;
            rough=rough*.764+.081*(fibre-.5);
            spec=.066;
        }else{
            bool vertical=!flatY&&(m==19||m==15||dims.y>max(dims.z,dims.x));
            vec2 p=vertical?uv.yx:uv;
            p+=vec2(hash(floor(dims.xy*71.)),hash(floor(dims.yz*81.)));
            rough=.426;
            surface(2,p/vec2(1.48,1.17),vertical?B:T,vertical?T:B,vec3(.447,.431,.412),1.,.66,c,N,rough);
            if(m==1||m==19){
                // A finish that follows the long grain, with a broad lobe
                // across the fibres and open pores below the top coat.
                float ring=noise(p*vec2(1.791,63.1)+.534*noise(p*2.84));
                float pore=noise(p*vec2(27.6,418.7));
                c*=.894+.138*ring+.079*pore;
                rough=clamp(.722*rough+.183*ring+.058*pore,.235,.574);
                N=normalize(N+(vertical?T:B)*(.073*(ring-.5)+.029*(pore-.5)));
                spec=.047;
            }
            if(m==15){
                // Fine open grain below the satin clearcoat of the entry doors.
                float streak=noise(uv*vec2(129.,2.347));
                float pore=noise(uv*vec2(521.,51.78));
                c*=.851+.137*streak+.087*pore;
                rough=rough*.857+.124*streak;
                N=normalize(N+T*(pore-.5)*.054);
            }
            if(m==19){
                float slot=fract(uv.x*17.);
                float groove=(1.-smoothstep(.055,.144,min(slot,1.-slot)))*(1.-smoothstep(.12,.52,fwidth(uv.x)*17.));
                c*=(1.-.62*groove)*(.921+.149*hash(vec2(floor(uv.x*17.),8.11)));
                N=normalize(N+T*groove*sign(slot-.5)*.51);
            }
        }
    }else if(m==29){
        float brush=noise(vec2(uv.x*384.,uv.y*1.18));
        c*=.848+.23*brush+.093*cos(wp.x*7.67);
        rough=.32+.084*brush;spec=.219;
        N=normalize(N+T*(brush-.5)*.068);
    }else if(m==2||m==25){
        bool brass=c.r>c.b*1.29;
        float stria=noise(uv*vec2(2.41,378.));
        float patina=smoothstep(.419,.74,cloud(uv*3.04));
        c*=.9+.081*stria+.044*g;
        c=mix(c,c*vec3(.689,.813,.943),patina*(brass?.48:.21));
        rough=(brass?.279:.333)+.12*(stria-.5)+.08*patina;
        spec=brass?.417:.277;
        N=normalize(N+B*.031*(stria-.5));
    }else if(m==10){
        surface(0,uv/1.84,T,B,vec3(.420,.400,.388),.99,.91,c,N,rough);
        float salt=cloud(uv*vec2(.822,1.276));
        float wash=smoothstep(.551,.849,salt)*.151;
        c*=vec3(1.216,1.113,1.086)*(.908+.177*broad);
        c=mix(c,vec3(.709,.667,.613),wash);
        float wet=1.-smoothstep(.04,.818,wp.y+salt*.312);
        c*=1.-.228*wet;rough*=1.-.299*wet;
    }else if(m==3||m==18||m==12){
        if(m==3){
            surface(3,uv/1.83,T,B,vec3(.373,.271,.188),.773,.87,c,N,rough);
            c*=mix(vec3(.939,.958,1.06),vec3(1.075,.992,.937),broad);
            if(attrs.y<0.)rough=mix(rough,-attrs.y,.63);
        }else if(m==18){
            surface(4,uv/2.85,T,B,vec3(.498,.424,.337),.884,.87,c,N,rough);
            float wet=smoothstep(.246,.637,cloud(uv*.83));
            c*=1.-.165*wet;
            rough=mix(.67,.208,wet);spec=.058+.049*wet;
        }else{
            vec2 q=uv/vec2(.313,.137);
            q.x+=mod(floor(q.y),2.)*.5;
            // Glazed ceramic has a thin rounded arris and a soft variation
            // in firing and pitch from tile to tile. The grout stays matte.
            vec2 tile=floor(q);
            float glaze=hash(tile);
            float grout=grid(q,.011);
            surface(5,uv/.864,T,B,vec3(.694,.616,.475),.278,.116,c,N,rough);
            c*=vec3(.973,1.,1.037)*(.959+.095*glaze)*(1.-.55*grout);
            vec2 gap=fract(q)-.5;
            vec2 ridge=smoothstep(vec2(.472,.448),vec2(.49,.483),abs(gap));
            vec2 tilt=vec2(glaze,hash(tile+vec2(.4,.7)))-.5;
            vec2 curve=.279*sign(gap)*ridge+.017*tilt+.023*gap;
            N=normalize(N+T*curve.x+B*curve.y);
            rough=.132+.069*glaze+.387*grout;spec=.065-.037*grout;
        }
    }else if(m==28){
        bool roundTop=flatY&&dims.x==dims.z&&dims.x>.7;
        vec2 slabUV=roundTop?mat2(.91,.414,-.414,.91)*unitPos.xz*.201+vec2(.151,.161):uv/1.86;
        // The honed slab spans the entire workspace, including sink returns.
        // Keep its grain continuous across split geometry and avoid tile joints.
        surface(5,slabUV,T,B,vec3(.694,.616,.475),roundTop?.812:.184,.114,c,N,rough);
        rough=.163+.081*g+.021*broad;spec=.071;
        if(!roundTop){
            vec2 stone=vec2(wp.x+wp.z*.58,wp.z-wp.x*.417)+wp.y*.179;
            float bedding=noise(stone*vec2(1.34,3.63));
            float crack=abs(noise(stone*vec2(3.251,1.436)+bedding+.036*g)-.496);
            float vein=1.-smoothstep(.003,.052+fwidth(crack),crack);
            c*=.944+.103*bedding+.046*(g-.5)-.136*vein;
            rough+=.044*vein;
        }
        if(roundTop){
            vec2 p=unitPos.xz*vec2(2.1,4.4);
            float vein=cloud(p+cloud(p*1.83)*1.741);
            c*=.94+.16*vein-.114*exp(-abs(vein-.533)*69.);
        }
    }else if(m==4||m==24){
        emission=pow(c,vec3(2.08))*(m==24?6.5:2.117+1.15*abs(dot(N,V)));
        if(m==4&&dims.y>.151){
            // Preserve the weave and rolled edges of diffusing shades.
            float normalized=clamp(.5+unitPos.y,0.,1.);
            float edge=min(normalized,1.-normalized);
            float seam=smoothstep(.003,.053,edge);
            float thread=noise(vec2(dot(wp.xz,vec2(311.,323.)),wp.y*16.));
            emission*=mix(.829,1.,seam)*(.944+.112*thread)*(.901+.171*(1.-normalized));
        }
        if(m==4&&dims.x>.18&&dims.y>.139){
            emission*=mix(.532,1.081,smoothstep(.053,.941,abs(dot(N,V))));
            emission*=.945+.047*micro;
        }
        if(m==4&&dims.x>.156&&dims.y>.219&&dims.x<.83&&dims.z>.149){
            // A transmissive shade has a hot centre, dark binding and a thread
            // texture. Pendants and linen drums use the same local chart.
            float u=atan(unitPos.x,unitPos.z)*dims.x*.5;
            float fibre=noise(vec2(u*281.,lp.y*17.));
            float linen=noise(vec2(u*53.,lp.y*354.));
            float edge=min(.5-abs(unitPos.y),.094);
            float rolled=smoothstep(.008,.064,edge);
            float bulb=1.02-.489*abs(unitPos.y+.052);
            emission*=vec3(.833,.741,.621)*(.721+.288*fibre+.251*linen);
            emission*=bulb*(.511+.455*rolled)*(.911+.089*abs(dot(N,V)));
        }
        if(dims.x>1.4&&dims.y<.034&&dims.z<.072)emission*=.272;
        emission*=1.-.296*day;
        c*=.37;
    }else if(m==5||m==9||m==22||m==20||m==35){
        bool hide=m==5&&c.r>c.b*1.51&&c.g<.55;
        if(hide){
            surface(7,uv/.81,T,B,vec3(.318,.176,.063),.64,.601,c,N,rough);
            rough=.445;spec=.07;
        }else if(m!=20){
            surface(6,uv/.895,T,B,vec3(.286,.412,.525),.664,.413,c,N,rough);
            float thread=noise(uv*vec2(134.,382.))*.47+micro*.53;
            rough=.924;
            c*=.938+.124*thread;
            if(m==22||m==35){
                // Bias the nap in the direction of the nearest seam. The grain
                // and creases follow the cushion when chairs are turned.
                vec2 face=dims.z<.374||abs(unitPos.z)>.44?unitPos.xy:abs(unitPos.y)>.442?unitPos.xz:unitPos.zy;
                vec2 uvw=face+attrs.z*1.79;
                vec2 edge=.5-abs(face);
                float flank=smoothstep(.271,.49,max(abs(face.x),abs(face.y)));
                vec2 warp=edge.x<edge.y?uvw.yx:uvw;
                float pleat=(noise(warp*vec2(39.,2.718)+noise(warp*11.)*.753)-.5)*flank;
                float pile=noise(uvw*vec2(28.,31.))-.5;
                float weave=(thread-.5)*.097+pile*.051;
                c*=1.+.123*pleat+weave;
                float pressure=exp(-15.*max(.0,min(edge.x,edge.y)));
                float cord=noise(uvw*vec2(46.,8.)+pile*.479)-.5;
                float wrinkle=pleat+.37*cord+.32*pile;
                float quilt=(.00102+.00257*pressure)*wrinkle;
                float diagonal=weaveBand(dot(face,vec2(141.,-109.))+4.51*pressure+pleat);
                c*=1.+.036*diagonal*(.5+thread);
                N=relief(N,quilt+.000239*thread+.000223*diagonal);
                ao*=1.-.124*pressure;
            }
            if(m==5&&dims.y>2.1){
                float back=abs(dot(N,V));
                float loom=noise(vec2(unitPos.x*127.,unitPos.y*1.71));
                float sewn=min(abs(lp.y+dims.y*.5-.103),abs(dims.y*.5-lp.y-.092));
                float hem=1.-smoothstep(.002,.007,sewn);
                c*=(.834+.204*back+.074*loom)*(1.-.123*hem);
                float fold=sat(.59+unitPos.z*sign(N.z)*1.039);
                float sheerness=1.-smoothstep(.171,.331,dims.z);
                c*=.823+.218*fold;
                float band=1.-smoothstep(.001,.005,abs(sewn-.014));
                float press=1.-smoothstep(.019,.084,sewn);
                c*=1.-.076*band-.062*press;
                float lining=(.238+.762*fold)*(.387+.613*back)*(.611+.913*sheerness);
                emission+=c*vec3(.104,.111,.122)*(.206+1.562*day)*lining;
                float grain=noise(vec2(lp.x*49.,lp.y*6.7)+unitPos.z*1.5);
                N=relief(N,grain*.00323+loom*.000629);
            }
            if(m==9&&dims.z>2.43&&dims.z<7.16&&dims.x<6.){
                vec2 st=(dims.x>dims.z?unitPos.xz:unitPos.zx)+.5;
                vec3 yarn=texture(rugMap,st).rgb;
                float grey=dot(yarn,vec3(.275,.62,.105));
                yarn=mix(vec3(grey),yarn,.71);
                yarn=clamp(.567+(yarn-vec3(.65,.544,.414))*1.66,.146,.956);
                if(attrs.y>.5){
                    vec3 carpet=texture(decor,vec3(st,round(attrs.y)-1.)).rgb;
                    float fibre=.82+.242*thread+.098*g;
                    float comb=cloud(uv*vec2(3.56,9.63));
                    float nap=.0021*comb+.00079*thread+.00046*g;
                    N=relief(N,nap);
                    c=mix(.027+carpet*fibre,c,.045)*(.941+.115*comb);
                    rough=.829+.157*comb;
                }else c*=.266+1.122*yarn;
                vec2 edge=(.5-abs(unitPos.xz))*dims.xz;
                float hem=min(edge.x,edge.y);
                c*=1.-.22*(1.-smoothstep(.034,.049,hem))-.157*(1.-smoothstep(.005,.023,abs(hem-.129)));
            }
            if(m==9||m==22){
                bool runner=m==9&&abs(wp.z-20.)<1.12;
                vec2 p=uv*(m==9?2.82:5.16);
                vec2 stripes=abs(fract(p+.5)-.5);
                if(runner){
                    float weave=noise(uv*vec2(139.,1.97));
                    float streak=noise(uv*vec2(14.2,1.85));
                    float dye=noise(uv*vec2(31.,.743));
                    c*=.526+.506*weave+.113*g+.207*streak+.089*dye;
                    c*=.843+.157*(1.-smoothstep(.71,1.14,abs(wp.z-20.)));
                }else{
                    float plaid=dot(smoothstep(vec2(.255),vec2(.29),stripes),vec2(.077,.097));
                    float pin=grid(p,.023)+grid(p+.431,.012);
                    if(m==22){
                        vec2 st=lp.xy;
                        float bias=noise(st*7.8+attrs.z*14.848)-.5;
                        if(attrs.z<.333)c*=1.046-plaid-.109*pin;
                        else if(attrs.z<.677){
                            float stripe=abs(fract(st.x*9.1+.3+bias*.045)-.5);
                            float ribbon=1.-smoothstep(.033,.072,stripe);
                            float border=1.-smoothstep(.142,.167,stripe);
                            c=mix(c,vec3(.776,.709,.613),.268*ribbon+.102*border);
                        }else{
                            vec2 diamond=abs(fract(vec2(st.x+st.y,st.x-st.y)*9.99+.012*bias)-.5);
                            c*=.934+.118*smoothstep(.035,.099,min(diamond.x,diamond.y));
                        }
                    }
                    else if(dims.x>6.)c*=.973+.054*noise(uv*vec2(73.,2.21));
                }
            }
            if(m==35){
                float boucle=cloud(uv*281.+noise(uv*137.)*.783);
                c*=.907+.193*boucle;
                if(dims.y<.4)c*=1.-.16*(1.-smoothstep(.0,.023,abs(abs(unitPos.y)-.364)));
                rough=.841;
            }
            if(m==22){
                float seam=min(.5-abs(unitPos.x),.5-abs(unitPos.y));
                float rib=(1.-smoothstep(.009,.032,abs(seam-.042)))*(1.-smoothstep(3.,11.,dist));
                c*=1.-.136*abs(rib)+.06*abs(rib)*step(.53,fract((uv.x+uv.y)*95.));
            }
            c+=.052*pow(1.-sat(dot(N,V)),3.);
        }else{
            surface(8,uv/1.955,T,B,vec3(.69,.659,.612),.511,.43,c,N,rough);
            c*=(.975+.05*g)*(.97+.059*broad);
            rough=.88;
        }
    }else if(m==7)emission=flames(vec2(unitPos.z,unitPos.y)+.5);
    else if(m==8){
        // The eighteen prints are inset in a cut mat. Crop the paper to fit each frame.
        float seed=mod(round(attrs.y),9.);
        vec2 tile=vec2(mod(seed,3.),floor(seed/3.));
        vec2 margin=(.5-abs(unitPos.xy))*dims.xy;
        float ratio=dims.x/dims.y/1.5;
        vec2 uvp=unitPos.xy*vec2(min(1.,ratio),-min(1.,1./ratio));
        vec3 pigment=attrs.z>.493?
            texture(decor,vec3(.5+uvp*.965,15.+seed)).rgb:
            texture(printMap,(tile+vec2(.5)+uvp*.956)/3.).rgb;
        float matWidth=min(dims.x,dims.y)*.058;
        float bevel=min(margin.x,margin.y)-matWidth;
        vec3 paper=vec3(.935,.912,.861)*(1.-.186*exp(-abs(bevel)*391.));
        c=mix(paper,pigment,smoothstep(-.001,.001,bevel));
        c*=.86+.14*smoothstep(0.,.028,min(margin.x,margin.y));
        rough=.37;spec=.057;
    }else if(m==38||m==39){
        // Cotton percale and a thicker, cross-woven folded blanket.
        vec2 st=uv;
        float fibre=.53*noise(st*vec2(441.,93.))+.47*noise(st*vec2(114.,535.));
        float crease=noise(st*vec2(11.,72.)+g*.28)-.5;
        float grazing=pow(1.-sat(dot(N,V)),3.);
        if(m==39){
            vec2 local=lp.xz;
            // Follow the hanging side of the blanket instead of projecting
            // a horizontal stripe all the way down to the bed frame.
            float drop=max(0.,.149-lp.y)*smoothstep(.287,.456,abs(unitPos.z));
            local.y+=sign(unitPos.z)*drop;
            float strands=noise(local*vec2(227.,18.)+.511*attrs.z);
            float t=unitPos.x+.009*noise(local*8.);
            float border=abs(t);
            float band=1.-smoothstep(.007,.013,abs(border-.351));
            float pin=1.-smoothstep(.003,.006,abs(border-.318));
            float twill=abs(fract(local.x*15.)-.5)*2.;
            float diagonal=weaveBand(local.y*493.+twill*8.381);
            float embroider=weaveBand(local.y*341.+twill*4.194);
            float hem=1.-smoothstep(.003,.009,abs(border-.422));
            float stripe=attrs.z>.68?
                1.-smoothstep(.006,.013,abs(border-.382)):
                attrs.z>.24?pin:1.-smoothstep(.0,.043,abs(border-.318));
            c=mix(c,vec3(.908,.847,.746),.681*band+.457*stripe);
            if(attrs.y>.5){
                vec3 stitch=texture(decor,vec3(.5+unitPos.z,.5+unitPos.x*.43,attrs.y-1.)).rgb;
                c=mix(c,stitch,.73);
            }
            c*=1.-.153*hem;
            N=relief(N,.00039*strands+.000282*diagonal+.00071*band-.000963*hem);
            c*=.872+.118*fibre+.116*strands+.058*diagonal+.041*embroider;
            c+=.086*grazing;
        }else{
            // Warped rows of softly compressed down, with narrow sewn valleys,
            // changing tension where the cloth rolls past the mattress edge.
            bool sham=dims.z<.34;
            vec2 cloth=sham?lp.xy:lp.xz;
            if(!sham){
                vec2 flatten=smoothstep(vec2(.315),vec2(.452),abs(unitPos.xz));
                cloth+=sign(cloth)*flatten*max(0.,.154-lp.y);
            }
            vec2 phase=vec2(attrs.z*13.74,attrs.z*8.51);
            float ripple=noise(cloth*vec2(6.31,4.56)+phase)-.5;
            cloth+=.0081*vec2(ripple,noise(cloth*6.1+phase.yx)-.5);
            float fine=noise(cloth*vec2(47.3,8.6)+ripple*1.41+phase)-.5;
            float crossgrain=noise(cloth*vec2(7.7,44.)+ripple*1.47+phase)-.5;
            float microFold=noise(cloth*vec2(104.,21.81)+phase+ripple*2.34)-.5;
            float rise;
            if(sham){
                vec2 edge=(.5-abs(unitPos.xy))*dims.xy;
                float hem=min(edge.x,edge.y);
                float seam=1.-smoothstep(.001,.004,abs(hem-.017));
                float cord=1.-smoothstep(.001,.005,abs(hem-.023));
                float bunch=exp(-max(hem,0.)*14.37);
                float radial=mix(crossgrain,fine,smoothstep(-.07,.07,edge.x-edge.y));
                rise=(.00174+.0108*bunch)*radial+.0061*ripple-.000894*seam+.000926*cord;
                c*=1.-.134*seam-.059*bunch+.027*radial+.058*cord;
            }else{
                vec2 tuft=(cloth+vec2(.013*ripple,.023*ripple))*vec2(2.713,3.163);
                vec2 cell=abs(fract(tuft+.5)-.5);
                float join=min(cell.x,cell.y);
                float gather=1.-smoothstep(.014,.116,join);
                float stitch=1.-smoothstep(.001,.013,join);
                float wave=weaveBand(131.*cloth.x+2.421*ripple+.88*microFold);
                rise=.0083*ripple+.0026*fine+.0019*crossgrain-.0051*gather-.000742*stitch+.000277*wave;
                c*=.992-.049*gather-.058*stitch+.012*wave;
            }
            rise+=.00086*microFold+.000227*fibre;
            N=relief(N,rise);
            c*=.929+.098*fibre+.037*crease+.049*microFold;
            c+=.033*grazing;
        }
        N=normalize(N+B*crease*.072+T*(fibre-.5)*.069);
        rough=m==39?.907:.752+.119*fibre;spec=.029;
    }else if(m==41||m==42){
        float brush=noise(uv*vec2(9.,635.));
        float hair=noise(uv*vec2(61.,517.));
        if(m==41){
            c*=.899+.109*brush+.079*hair;
            N=normalize(N+B*(brush-.5)*.042);
            float satin=smoothstep(.151,.453,max(dims.y,max(dims.x,dims.z)));
            rough=.132+.13*satin+.062*hair;spec=.556;
        }else{
            rough=.085+.019*micro;spec=.058;
        }
    }else if(m==40){
        c*=.974+.04*broad;rough=.218;spec=.081;
    }else if(m==11){
        surface(9,uv/1.147,T,B,vec3(.651,.647,.655),.913,.703,c,N,rough);
        float crust=smoothstep(.31,.821,cloud(uv*3.37));
        c*=mix(vec3(.748,.811,.942),vec3(1.014,.992,.977),.361+crust*.585);
        spec=.083+.142*smoothstep(.773,.941,micro);
        rough=.713-.146*crust;
        emission=vec3(.021,.027,.044)*sat(N.y);
        if(summer){c=vec3(.236,.302,.143)*(.81+.4*g);emission=vec3(0.);}
    }else if(m==13){
        float spa=step(.5,attrs.y);
        vec2 p=wp.xz;
        // Four crossing gravity waves, short capillary ripples, and circular
        // wakes starting at the waterfall and spa jets. All lengths in metres.
        vec2 margin=(.5-abs(unitPos.xz))*dims.xz;
        float boundary=min(margin.x,margin.y);
        float rim=1.-smoothstep(.015,.73,boundary);
        vec4 angle=vec4(dot(p,vec2(7.23,4.74)),dot(p,vec2(-5.87,13.25)),
                        dot(p,vec2(13.13,-16.31)),dot(p,vec2(-23.21,-8.671)));
        angle-=time*vec4(9.21,11.92,14.32,15.594)*.562;
        vec4 slope=cos(angle+vec4(.37,.81,.29,.74)*sin(angle.yzwx*.53));
        vec2 q=vec2(.87,.5)*slope.x*.037+vec2(-.41,.9)*slope.y*.029+
               vec2(.62,-.79)*slope.z*.019-vec2(.94,.35)*slope.w*.012;
        vec2 flow=p*vec2(2.731,4.947);
        vec2 ripple=vec2(cloud(flow-time*.92),cloud(flow.yx*.83+time*.72))-.5;
        float inlet=(1.-spa)*exp(-max(0.,wp.x+18.74)*1.33);
        float outlet=length(vec2(abs(lp.x)-.884,abs(lp.z)-1.421));
        float jet=spa*exp(-outlet*2.07);
        q+=ripple*(.193+.263*spa+.304*inlet+.602*jet);
        q.x+=.092*inlet*cos((wp.x+18.74)*28.-time*9.18+sin(wp.z*4.1));
        q+=sign(lp.xz)*.049*jet*cos(outlet*39.17-time*8.1);
        q+=vec2(noise(p*vec2(33.,57.)+time*.84),noise(p*vec2(72.,19.)-time*.91))*.012-.006;
        N=normalize(vec3(q.x,1.,q.y));
        rough=.127+spa*.039;spec=.021;
        // Refract to the first submerged wall or the pool floor. Beer attenuation
        // preserves the true optical path when looking almost across the surface.
        vec3 refracted=refract(-V,N,.75019);
        vec2 reach=(.5-sign(refracted.xz)*unitPos.xz)*dims.xz;
        vec2 tSide=reach/max(abs(refracted.xz),vec2(.001));
        float bottom=mix(1.267,.769,spa);
        float tFloor=bottom/max(.17,-refracted.y);
        float path=min(tFloor,min(tSide.x,tSide.y));
        vec3 hit=wp+refracted*path;
        vec2 tileUV=path>=tFloor?hit.xz:(tSide.x<tSide.y?hit.zy:hit.xy);
        float grout=grid(tileUV*8.27,.013);
        float tiles=.904+hash(floor(tileUV*8.27))*.172-.236*grout;
        float shallow=exp(-1.52*path);
        vec3 tint=exp(-vec3(2.54,.53,.36)*path);
        vec2 ca=hit.xz+ripple*.082+vec2(sin(time*.517),cos(time*.58))*.079;
        vec2 fine=ca*vec2(6.892,8.617);
        float sunlace=abs(sin(fine.x+cos(fine.y*.73+time*.572)*1.51)+
                           cos(fine.y+sin(fine.x*.79+time*.413)*1.39));
        float lace=pow(sat(1.-sunlace*.733),7.);
        vec3 basin=vec3(.074,.197,.206)*tiles*(.77+.678*lace)*(.732+.516*day);
        vec3 liquid=mix(vec3(.004,.068,.081)*(.654+.617*day),basin,tint);
        liquid+=vec3(.005,.033,.031)*smoothstep(.08,.73,shallow);
        float spray=noise(flow*7.+vec2(time*1.53,time));
        float foam=smoothstep(.382,.791,spray)*max(inlet,jet+rim*spa*.179);
        vec2 st=gl_FragCoord.xy/screen;
        vec2 bend=q*vec2(.209,.428)*smoothstep(.0,.29,boundary);
        vec2 ruv=clamp(st+bend,.002,.998);
        vec3 reflection=reuseFloor?scenery(reflect(-V,N)):textureLod(mirrored,ruv,.346+.731*spa+.869*inlet).rgb;
        // The distant reflected architecture should remain legible on calm water.
        float fresnel=.0204+.9796*pow(1.-sat(dot(N,V)),5.);
        float reflectionWeight=.098+.828*fresnel;
        emission=mix(liquid,reflection,reflectionWeight)+vec3(.411,.552,.591)*foam;
        c=vec3(.047,.239,.281)*(.72+rim*.416);
    }else if(m==14){
        int id=int(attrs.y+.5);
        float u=unitPos.x;
        if(dot(wn,V)<0.)u=-u;
        if(wn.z<-.5)u=-u;
        vec2 t=vec2(u+.5,.5-unitPos.y);
        int slot=id>=500?id-500+144:(id/100-1)*36+id%100-1;
        float l=texture(signs,(vec2(float(slot%8),float(slot/8))+clamp(t,vec2(.002),vec2(.998)))/vec2(8.,21.)).r;
        c=vec3(.136,.123,.117);emission=vec3(1.86,1.041,.405)*l*(id<500?.42:1.);
    }else if(m==44){
        // Display behind a glass plane set back from the mullions. The sky and
        // street lamps move over the display as the viewer crosses the street.
        vec2 st=vec2(unitPos.x*sign(wn.z),-unitPos.y);
        if(dot(wn,V)<0.)st.x=-st.x;
        vec2 slope=vec2(-V.x*sign(N.z),V.y)/max(.53,abs(V.z));
        vec2 q=clamp(.5+.907*st+slope*vec2(.042,.068),.006,.994);
        vec3 display=texture(decor,vec3(q,9.+round(attrs.y))).rgb;
        vec3 reflected=scenery(reflect(-V,N));
        float edge=1.-smoothstep(.37,.505,max(abs(st.x),abs(st.y)));
        float fresnel=.042+.57*pow(1.-sat(abs(dot(N,V))),4.);
        emission=pow(display,vec3(2.23))*(.63+.55*edge)*(1.-.12*day);
        emission+=reflected*(.17+.43*day)*fresnel;
        c=vec3(.084,.106,.112);rough=.131;spec=.156;
    }else if(m==46){
        // Baked crust, irregular flour dust and diagonal scoring.
        vec2 q=unitPos.xz;
        float crust=noise(q*24.+attrs.z*16.);
        float band=abs(fract((q.x+.36*q.y+.026*crust)*3.32)-.5);
        float cut=(1.-smoothstep(.04,.136,band))*smoothstep(.15,.46,unitPos.y);
        c*=.73+.284*crust+.184*micro;
        c=mix(c,vec3(.96,.761,.419),cut*.86);
        c+=vec3(.248,.193,.152)*smoothstep(.68,.908,micro)*smoothstep(-.14,.33,unitPos.y);
        rough=.81;
    }else if(m==45){
        float theta=atan(unitPos.x,unitPos.z);
        float facet=abs(fract(theta*1.9098593)-.5);
        float seam=smoothstep(.472,.496,facet);
        float weave=.947+.074*micro+.038*g;
        c*=weave*(1.-.16*seam)*(.97+.052*cos(theta*12.));
        emission=vec3(.196,.094,.012)*(day+.27)*(1.-.6*seam);
        rough=.844;
    }else if(m==16){
        // Recessed rooms behind distant glazing. Resolve the reveal
        // in window space on both street axes, including the side streets.
        vec2 q=unitPos.xy;
        float seed=attrs.z;
        float aa=clamp(max(fwidth(q.x),fwidth(q.y))*.55,.004,.077);
        float border=min(.458-abs(q.x),.471-abs(q.y));
        float sash=min(abs(q.x)-.014,abs(q.y-.178)-.011);
        // A built sash supplies its own muntins, glass and cloth in front
        // of the recess. Shade only the interior behind those meshes.
        bool builtSash=attrs.y>.5;
        float pane=smoothstep(-aa,aa,builtSash?border:min(sash,border));
        float incidence=max(.12,abs(dot(N,V)));
        vec2 parallax=-vec2(A.x>A.z?-V.z:V.x,V.y)/incidence/dims.xy;
        vec2 inset=q+.137*parallax;
        float reveal=smoothstep(-aa,aa,min(.472-abs(inset.x),.476-abs(inset.y)));
        // Independent positions for the two curtains and the drop blind.
        // The per-opening seed stays fixed across mips and device profiles.
        vec3 treatment=fract(vec3(17.431,26.793,31.367)*seed+vec3(.641,.139,.243));
        float openGlass=1.-step(.268,seed);
        vec2 drape=q+parallax*(.182+.185*treatment.y);
        float wave=sin(drape.x*(47.+37.*treatment.x)+.562*sin(7.*drape.y+seed));
        vec2 folded=vec2(.067)+.371*treatment.xy;
        folded+=.039*sin(5.*drape.y+seed);
        float cloth=max(smoothstep(folded.x-aa,folded.x+aa,-drape.x),
                        smoothstep(folded.y-aa,folded.y+aa,drape.x));
        cloth*=step(.268,seed)*(1.-step(.747,seed));
        vec2 room=q+parallax*(.713+.951*treatment.z);
        float wall=smoothstep(.397,.549,max(abs(room.x),abs(room.y)));
        float lit=smoothstep(.42,.86,c.r);
        vec3 lamp=vec3(1.,.591,.307)*lit*(.86-.758*day);
        vec3 roomTone=(vec3(.012,.017,.025)+lamp*(.163+.226*treatment.z))*(1.-.692*wall);
        vec2 shade=room-vec2(.293*sin(seed*43.),.063+.203*treatment.x);
        float bulb=1.-smoothstep(.046,.108,length(shade*vec2(.84,1.63)));
        roomTone+=lamp*(bulb*2.77+.43*exp(-6.*length(shade)))*step(.177,treatment.y);
        vec3 fabric=mix(vec3(.031,.046,.06),vec3(.127,.109,.088),treatment.z)+lamp*.531;
        if(!builtSash)roomTone=mix(roomTone,fabric*(.724+.261*wave+.043*g),cloth);
        float height=.342-.756*treatment.x;
        float blind=step(.747,seed)*smoothstep(height-aa,height+aa,inset.y);
        float slats=weaveBand(inset.y*(79.+66.*treatment.z));
        if(!builtSash)roomTone=mix(roomTone,(.061+lamp*.284)*(.847+.156*slats),blind);
        float fresnel=builtSash?0.:.047+.09*openGlass+.63*pow(1.-incidence,4.);
        vec3 reflected=reflect(-V,N);
        float skyVisibility=.264+.736*smoothstep(-.097,.217,reflected.y);
        emission=pane*(roomTone*reveal*(1.-fresnel)+scenery(reflected)*fresnel*skyVisibility);
        c=mix(vec3(.143,.138,.124),vec3(.065,.087,.103),pane);
        rough=.203;spec=.044;
    }else if(m==43){
        c*=.907+.211*smoothstep(-.4,.34,unitPos.y)+.057*(g-.5);
        rough=.562;
    }else if(m==17){
        float n=cloud(wp.xz*5.3+wp.y*9.41);
        vec2 spray=vec2(length(lp.xz)*21.-lp.y*18.,(lp.x+lp.z)*76.);
        float needles=noise(spray)+.323*noise(spray*1.82);
        float b=smoothstep(.53,.721,n*.73+sat(wn.y)*.37+unitPos.y*.137+.093*(needles-.5));
        if(summer)b=0.;
        if(needles<.354-.241*b&&dist<22.)discard;
        c=mix(c*(.619+needles*.634),vec3(.86,.902,.949)*(.936+.113*g),b);
        ao=.82+unitPos.y*.301;
        rough=.81;
    }else if(m==26){
        float vein=abs(unitPos.x+.017*sin(unitPos.y*11.1));
        float stripe=sin((unitPos.y-vein*.74)*63.);
        c*=.882+.21*g+.063*stripe;
        c+=vec3(.127,.14,.056)*(1.-smoothstep(.002,.021,vein));
        rough=.461;spec=.095;
    }else if(m==21||m==27){
        vec3 r=reflect(-V,N);
        vec3 refl=scenery(r);
        float f=pow(1.-sat(abs(dot(V,N))),3.);
        if(m==27){
            float paneShade=smoothstep(.1,.691,lightField(wp+N*.42).a);
            refl*=.381+.619*paneShade;
            vec2 rim=(.5-abs(unitPos.xy))*dims.xy;
            float trim=1.-smoothstep(.001,.038,min(rim.x,rim.y));
            float streaks=(noise(wp.xy*vec2(41.,2.6))-.5)*.031;
            float reflectance=.048+f*.56+trim*.141+streaks;
            vec3 glass=refl*vec3(.882,1.016,1.134)+vec3(.014,.034,.042)+trim*.041;
            pixel=vec4(glass,reflectance);
            return;
        }
        if(wallMirror&&abs(wp.x-vanityPlane.x)<.018){
            vec3 reflection=textureLod(mirrored,gl_FragCoord.xy/screen,.251).rgb;
            pixel=vec4(reflection*vec3(.884,.917,.919)+.012,1.);
            return;
        }
        if(wp.y<0.){
            vec2 p=unitPos.xy;
            float bar=1.-smoothstep(.01,.04,abs(p.y-.21));
            c=vec3(.264,.287,.294);
            emission=vec3(.066,.071,.077)*(.64+bar);
        }else{
            // Dark architectural glass. The reflected terrain fades into a
            // local reflection near the sill, where the ray sees pavement.
            float skyWeight=smoothstep(-.284,.153,r.y);
            float vision=.131+.283*f+.113*skyWeight;
            vec3 tint=vec3(.886,.988,1.043);
            c=vec3(.187,.209,.228);
            emission=refl*vision*tint;
            if(!compact&&abs(N.z)>.91){
                vec3 origin=wp+N*.19;
                float enclosure=volume(origin+r*1.19,1.83)+volume(origin+r*2.4,2.41);
                emission*=1.-.41*sat(enclosure);
                emission+=lightField(origin+r*.94).rgb*.132;
            }
        }
        rough=.193;spec=.295;
    }else if(m==23){
        float flow=time*4.52+wp.y*4.419;
        float lace=cloud(vec2(wp.z*16.4,flow));
        float n=noise(vec2(wp.z*107.+.43*lace,wp.y*7.+time*6.));
        vec3 stone=vec3(.386,.324,.274);
        surface(3,wp.zy/1.83,T,B,vec3(.373,.271,.188),.88,.46,stone,N,rough);
        c=mix(stone,c*(.12+.51*n+.245*lace),.659*lace+.147);
        float stream=pow(noise(vec2(wp.z*31.7,flow*.41)),5.);
        emission+=vec3(.218,.283,.326)*stream;
        emission+=vec3(.064,.111,.152)*n*(.46+lace);
        emission+=vec3(.241,.29,.327)*(1.-smoothstep(.129,.59,wp.y))*n;
        rough=.198;spec=.28;
    }
    if((m==1||m==19||m==28||m==2||m==41)&&dist<6.6){
        // A cut edge catches a highlight between the two adjacent faces.
        // The middle of the three distances is the nearest box edge.
        vec3 margin=(.5-abs(unitPos))*dims;
        float edge=max(min(margin.y,margin.z),min(margin.x,max(margin.y,margin.z)));
        float radius=min(.0043,.132*min(dims.x,min(dims.y,dims.z)));
        float rim=1.-smoothstep(.0,max(radius,.0001),edge);
        float profile=-.273*radius*rim;
        N=relief(N,profile);
        rough*=1.-.112*rim;
    }
    N=normalize(N+variation*vec3(.653,.974,-.779));
    c=pow(max(c,vec3(.0)),vec3(2.16));
    if(clay)c=vec3(.669);
    vec3 L=normalize(vec3(.56,1.,.44));
    float sun=shadow(lc);
    vec4 field=lightField(wp+geomN*.283);
    float openAir=pow(field.a,.64);
    float inside=1.-smoothstep(.035,.53,field.a);
    float hemi=.613+.367*N.y;
    vec3 sky=mix(vec3(.162,.235,.408),vec3(.516,.685,.93),day);
    vec3 bounce=field.rgb*vec3(.403,.506,.658)*(1.-.254*day);
    // Gradients in visibility are a bent-direction estimate for occluded skylight.
    // Keep these lookups off the touch and reflection paths.
    float ambientFacing=1.;
    if(!compact&&!mirrorPass&&field.a>.009&&field.a<.996){
        float offsetSky=lightField(wp+geomN*.717).a;
        ambientFacing=clamp(1.+(offsetSky-field.a)*.691,.774,1.253);
    }
    vec3 diffuse=sky*(.123+.761*openAir)*(.519+.727*hemi)*ambientFacing+bounce;
    diffuse+=vec3(.029,.025,.021)*(1.-openAir);
    float lambert=max(0.,dot(L,N));
    vec3 sunlight=sun*mix(vec3(.136,.153,.219),vec3(1.633,1.355,.988),day);
    diffuse+=sunlight*(.077+.923*lambert);
    if(m==26||m==43||m==33){
        // Thin leaves and petals transmit a little irradiance from the far side.
        diffuse+=sunlight*sat(-dot(L,N))*vec3(.474,.507,.173);
    }
    float edgeDist=wp.z>0.?min(29.22-wp.z,wp.z-10.83):min(wp.z+26.42,-10.49-wp.z);
    float aperture=exp(-.532*max(edgeDist,0.))*smoothstep(-.1,.62,edgeDist)*inside;
    aperture*=smoothstep(-.1,.42,wp.y)*(1.-smoothstep(37.8,40.,abs(wp.x)));
    diffuse+=sky*aperture*(.297+.534*day)*(.712+.421*max(0.,N.y));
    // Broad window source plus an interior return. Integrate over the solid
    // angle of the opening and attenuate it along the path to the glazing.
    vec3 base=wp+geomN*.046;
    float storey=floor(base.y/3.2);
    ivec3 bay=ivec3(floor(base.x)+52.,floor(base.z)+48.,storey+1.);
    vec4 win=texelFetch(windows,clamp(bay,ivec3(0),ivec3(103,95,4)),0);
    vec3 opening=vec3(win.x,storey*3.2+1.31,win.y);
    vec3 toWindow=opening-wp;
    vec3 viewReflect=reflect(-V,N);
    vec3 gloss=vec3(0.);
    // First moment of incident direct light, in world space. The near-field
    // shadow pass uses this to find the illuminated side of small objects.
    vec3 key=L*(sunlight.g*lambert);
    if(rough<.71&&lambert>.01&&sun>.01){
        vec3 tint=(m==2||m==25||m==29||m==41)?mix(c,vec3(1.),.141):vec3(1.);
        gloss+=sunlight*lambert*sunGlint(viewReflect,L,sat(dot(N,V)),m==13?.021:spec,rough,tint)*(.088+.91*day);
    }
    float inBay=0.;
    if(win.z>.1){
        float farZ=toWindow.z*win.w;
        // The glazing is partially shaded by the deck above. Sample the
        // upper and lower portions separately so a chair or sill can block
        // the warm return from the balcony without cutting off the entire sky.
        vec3 delta=vec3(toWindow.xy,win.w*max(.092,farZ));
        vec3 cone=apertureMoment(delta,win.z);
        float omega=clamp(length(cone),.00001,1.);
        vec3 dirW=cone/omega;
        vec3 offset=wp+geomN*.167;
        vec3 target=opening;
        target.x+=clamp(.328*(wp.x-opening.x),-.695*win.z,.695*win.z);
        vec3 upper=target+vec3(0.,.588,0.);
        float mask=volume(mix(offset,upper,.307),.834)+volume(mix(offset,upper,.677),1.216);
        float skyVis=exp(-2.339*max(.0,mask-.062));
        float deckVis=skyVis;
        if(!compact&&!mirrorPass){
            vec3 lower=target-vec3(0.,.597,0.);
            float deck=volume(mix(offset,lower,.251),.633)+volume(mix(offset,lower,.675),1.064);
            deckVis=exp(-2.271*max(.0,deck-.062));
        }
        float visibility=.673*skyVis+.327*deckVis;
        float radius=sqrt(omega);
        float cosine=dot(dirW,N);
        float edge=max(0.,radius-abs(cosine));
        float projected=max(0.,cosine)+.25*edge*edge/radius;
        inBay=smoothstep(-.018,.266,farZ)*(1.-smoothstep(9.47,13.61,farZ));
        vec3 incoming=mix(vec3(.631,.792,1.052),vec3(4.324,4.981,5.860),day);
        float beam=inBay*omega*(.053+.947*visibility)*projected;
        key+=dirW*(incoming.g*beam);
        diffuse+=incoming*beam;
        // A room's hemispherical return reaches both the ceiling and the
        // shaded faces of furniture, with a small contribution from the floor.
        float roomFill=(.755+.245*visibility)*(.797+.202*N.y);
        diffuse+=inBay*mix(vec3(.059,.072,.094),vec3(.178,.215,.272),day)*roomFill;
        diffuse+=inBay*omega*deckVis*vec3(.327,.256,.211)*(.357+.643*day)*(.69-.306*N.y);
        // Deep rooms receive a cooler, indirect return even where the lowest
        // part of the window is occluded by the foot of a bed or a low wall.
        diffuse+=day*vec3(.073,.084,.097)*smoothstep(3.16,10.4,farZ)*(.794+.206*N.y);
        // Reflection of this room's window in glass, enamel and polished metal.
        if(rough<.66&&viewReflect.z*win.w>.016){
            vec3 hw=wp+viewReflect*max(0.,farZ)/(viewReflect.z*win.w);
            vec2 d=abs(hw.xy-opening.xy);
            float blur=.036+farZ*rough*rough*.723;
            vec2 w=vec2(win.z,1.069);
            vec2 panel=1.-smoothstep(w-blur,w+blur,d);
            float bar=smoothstep(.0,.054+blur,abs(d.x-.53*win.z));
            vec3 tint=(m==2||m==29)?mix(c,vec3(1.),.21):vec3(1.);
            gloss+=inBay*incoming*panel.x*panel.y*visibility*tint*(.52+.48*bar)*(.025+.296*spec);
        }
    }
    vec3 probe=wp+geomN*.044;probe.y=3.2*floor(probe.y/3.2)+clamp(mod(probe.y,3.2),.56,2.57);ivec3 cell=ivec3(floor(probe))+ivec3(52,4,48);
    vec3 biased=wp+geomN*.123;
    if(m!=13&&m!=4&&m!=24&&m!=17){
        float damp=volume(wp+geomN*.209,1.12)+volume(wp+geomN*.418,2.23)+volume(wp+geomN*.723,3.19);
        ao*=.394+.606*exp(-1.568*max(0.,damp-.135));
        // Occlusion above floors and rugs is important under raised furnishings.
        // Integrate a low cone over the support hemisphere, including space just
        // outside the current screen. Back off the voxelized supporting surface.
        if(m==6||m==9||m==18||m==12){
            float facing=smoothstep(.68,.934,geomN.y)*(1.-smoothstep(6.,12.,dist));
            if(facing>0.){
                vec3 origin=wp+vec3(0.,.238,0.);
                float near=volume(origin,.283);
                if(!compact&&!mirrorPass){
                    float cone=volume(origin+vec3(.168,.026,.134),.836)+
                               volume(origin+vec3(-.134,.026,.168),.836)+
                               volume(origin+vec3(-.168,.026,-.134),.836)+
                               volume(origin+vec3(.134,.026,-.168),.836);
                    near=.563*near+.10925*cone;
                }
                ao*=1.-.719*smoothstep(.028,.736,near)*facing;
            }
        }
    }
    cell=clamp(cell,ivec3(0),ivec3(103,19,95));
    cell.x*=2;
    uvec4 ids=texelFetch(clusters,cell,0);
    for(int k=0;k<8;k++){
        if(k==4&&mirrorPass)break;
        if(k==4)ids=texelFetch(clusters,cell+ivec3(1,0,0),0);
        int index=int(ids[k%4]);
        if(index==0)break;
        vec3 delta=texelFetch(lights,ivec2(0,index),0).xyz-wp;
        // Clusters cover a whole cell. A light can have zero weight at
        // this fragment. Keep its slot so the four shadowed lights and
        // their cheaper successors retain exactly the original ordering.
        float d2=dot(delta,delta)+.0003;
        float attenuation=1.-smoothstep(2.6,16.64,d2);
        if(attenuation==0.)continue;
        vec3 power=texelFetch(lights,ivec2(1,index),0).rgb;
        float height=mod(wp.y+delta.y,3.2);
        if(height>.61&&height<.82&&power.r>1.39&&power.r>1.43*power.g){
            float dance=sin(time*5.18+float(index))*sin(time*8.57+height)+.59*sin(time*11.36);
            power*=vec3(1.091,.931,.847)*(.989+.117*dance);
        }
        float ceiling=abs(floor((wp.y+geomN.y*.034)/3.2)-floor((wp.y+delta.y)/3.2));
        power*=1.-.837*inside*min(1.,ceiling);
        if(wp.y>3.16&&wp.z>25.23&&wp.z<29.27){
            float warmBay=hash(vec2(floor((wp.x+1.3)/6.1),floor(wp.y/3.2)));
            power*=mix(vec3(.764,.601,.48),vec3(1.54,1.202,.913),warmBay);
        }
        vec3 lv=delta*inversesqrt(d2);
        vec3 value=power*attenuation/(.347+d2)*grade.x*(1.-.382*day);
        // Open shades cast a pair of soft pools and transmit warmer light
        // across the fabric. A recessed downlight has a single wide cone.
        if(inside>.01&&height>.91&&height<1.81&&power.r<1.37){
            float lobe=smoothstep(.437,.91,abs(lv.y));
            vec3 shade=mix(vec3(.794,.757,.711),vec3(1.648,1.566,1.431),lobe);
            value*=mix(vec3(1.),shade,inside);
        }else if(inside>.01&&abs(height-2.64)<.015){
            float cone=smoothstep(.387,.947,lv.y);
            value*=mix(1.,.684+.831*cone,inside);
        }
        float wrap=max(0.,dot(N,lv));
        if(m==38||m==35||m==22){
            // A fibrous, airy surface scatters some light across the terminator.
            wrap=sat((dot(N,lv)+.144)/1.144);
        }
        if(k>=4){
            float thin=volume(mix(biased,wp+delta,.54),1.73);
            diffuse+=value*(.041+.603*wrap)*(.91-.83*thin);
            continue;
        }
        if(d2>.095 && m!=4 && m!=24){
            vec3 dest=wp+delta;
            float loss=volume(mix(biased,dest,.213),.37)+volume(mix(biased,dest,.418),.67)+
                 volume(mix(biased,dest,.618),.89)+volume(mix(biased,dest,.831),.484);
            float transfer=.069+.931*exp(-1.858*max(0.,loss-.103));
            if(m==38||m==22)transfer=.151+.849*transfer;
            value*=mix(1.,transfer,smoothstep(.095,.891,d2));
        }
        if(!mirrorPass&&m!=4&&m!=24)value*=localShadow(index,delta,geomN,wrap);
        // Finite sources broaden the GGX peak at short range.
        vec3 halfV=normalize(V+lv);
        float nh=sat(dot(N,halfV)),nv=max(.045,dot(N,V)),vh=sat(dot(V,halfV));
        float alpha=clamp(rough*rough+.084*inversesqrt(.26+d2),.055,.985);
        float a2=alpha*alpha,denom=nh*nh*(a2-1.)+1.;
        float D=a2/(PI*denom*denom);
        float vis=.5/max(.034,wrap*sqrt(nv*nv*(1.-a2)+a2)+nv*sqrt(wrap*wrap*(1.-a2)+a2));
        float baseF=m==13?.023:clamp(spec,.022,.56);
        vec3 F=vec3(baseF+(1.-baseF)*pow(1.-vh,5.));
        if(m==2||m==29||m==25)F*=mix(vec3(1.),c,.609);
        key+=lv*(value.g*wrap);
        diffuse+=value*(.053+.922*wrap);
        gloss+=value*min(vec3(1.01),D*vis*F*wrap)*1.306;
    }
    if(flatY&&N.y>.65&&!mirrorPass&&!wallMirror&&abs(wp.y-plane)<.263&&(m==6||m==18||m==12||m==37||m==36)){
        vec2 delta=vec2(micro-.5,g-.5)*.002+N.xz*.018;
        // Map roughness to a growing elliptical footprint on the reflected floor.
        vec2 reflectedUV=gl_FragCoord.xy/screen+delta;
        float nv=sat(dot(N,V));
        float lod=.374+4.29*rough;
        float valid=1.;
        if(reuseFloor){
            // Intersect the reflected ray with a representative furnishing
            // height, then project through the previous virtual camera.
            vec3 ray=reflect(-V,vec3(0.,1.,0.));
            vec3 prior=wp+ray*min(8.,1.37/max(V.y,.025))-priorEye;
            float z=dot(priorForward,prior);
            vec2 q=vec2(dot(priorRight,prior),dot(priorUp,prior))/max(.01,z);
            valid=step(.01,z)*(1.-smoothstep(.81,.998,max(abs(q.x),abs(q.y))));
            reflectedUV=.5+.5*q+delta;
        }
        vec3 reflected=textureLod(mirrored,reflectedUV,lod).rgb;
        if(reuseFloor)reflected=mix(.31*diffuse,reflected,valid);
        if(!compact&&rough>.25){
            vec2 smear=vec2(0.,(.003+.031*rough*rough)*(1.12-.73*nv));
            reflected=reflected*.5+.25*(textureLod(mirrored,reflectedUV+smear,lod).rgb+
                                      textureLod(mirrored,reflectedUV-smear,lod).rgb);
        }
        float schlick=.034+.513*pow(1.-nv,4.);
        float wetGloss=m==37?(.871-.845*rough):1.221-.861*rough;
        gloss+=reflected*schlick*wetGloss;
        diffuse*=1.-.33*schlick;
    }
    if(wp.y>3.18&&abs(wp.z-20.)<1.139&&abs(wp.x)<39.8){
        float pool=pow(.5+.5*cos(wp.x*2.048),3.);
        diffuse+=vec3(.04,.068,.092);
        if(N.y<-.91)diffuse+=vec3(.273,.241,.184);
        else if(m==9)diffuse+=vec3(.098,.096,.068)*(.77+.967*pool);
        if(m==20&&N.y>-.91)diffuse*=vec3(.713,.802,.791);
        if(m==15||m==19||m==1)diffuse+=vec3(.201,.193,.129);
        if(m==9)diffuse*=.834+.388*pool;
        diffuse*=vec3(.993,1.057,1.019);
    }
    if(m==41||m==42){
        // Broad-band reflections from the worktop, overhead light and the
        // room itself. Polished metal carries a much sharper image than foil.
        vec3 R=reflect(-V,N);
        float width=.011+.267*rough*rough;
        float strip=exp(-abs(R.y-.458)/width)+exp(-abs(R.y+.242)/width)*.377;
        float local=smoothstep(-.147,.068,R.y);
        vec3 env=vec3(.988,.935,.871)*(.057+.304*local+.966*strip);
        env+=vec3(.193,.225,.277)*smoothstep(.26,.617,abs(R.z));
        if(!compact&&!mirrorPass&&m==41){
            vec4 source=lightField(wp+geomN*.119+R*.921);
            env+=source.rgb*.381+source.a*sky*.471;
        }
        float metallic=m==41?.893:.041;
        gloss+=env*mix(c,vec3(1.),m==41?.283:.939)*metallic;
        diffuse*=1.-.769*metallic;
    }
    if(m==2||m==29||m==25||m==28||m==40){
        vec3 dir=reflect(-V,N);
        vec3 env=scenery(dir);
        vec3 localEnv=vec3(.223,.177,.122)*(.51+.435*dir.y)+diffuse*.137;
        localEnv+=vec3(.329,.298,.237)*exp(-abs(dir.y-.63)/(.014+.375*rough*rough));
        vec3 fresnel=mix(c,vec3(1.),.147+.85*pow(1.-sat(dot(N,V)),4.));
        float polish=(m==28||m==40)?.088:.472;
        gloss+=mix(env,localEnv,inside)*fresnel*polish*(1.-.47*rough);
    }
    // White-point adaptation is strongest for lamp-lit interiors.
    vec3 balance=mix(vec3(1.),vec3(1.012,1.173,1.412),inside*(1.-.589*day));
    if(m==22||m==35||m==38||m==39||m==9){
        // Grazing light catches the fibres facing away from the strongest
        // source. The sheen follows the colour of the yarn and the room.
        float energy=length(key);
        vec3 H=normalize(key+V*(energy+.0001));
        float nh=sat(dot(N,H));
        float nap=(1.-nh*nh)*(.374+.626*pow(1.-sat(dot(N,V)),2.));
        gloss+=nap*(.053+.113*min(1.,energy))*sqrt(c)*min(diffuse,vec3(1.23));
    }
    if(m==38){
        diffuse+=vec3(.096,.109,.12)*(.867+.133*sat(N.y));
        // Satin glints stay broad across the grazing edges of the folded linen.
        float nap=pow(1.-sat(dot(N,V)),2.6);
        gloss+=nap*mix(vec3(.041,.037,.032),vec3(.088,.098,.119),day);
    }
    vec3 shaded=(c*diffuse*ao+gloss*(.48+.52*ao))*balance+emission;
    if(abs(wp.z)>34.&&wp.y<.17){
        // Warm spill from the storefronts along the pavement.
        float v=abs(wp.z)-(wp.z>0.?45.1:42.1);
        float pool=exp(-abs(v)*.54)*(.613+.387*cos(wp.x*.7516));
        shaded+=pool*vec3(.293,.144,.048)*(.71+.29*noise(uv*11.));
    }
    // Integrate a thin valley haze along the viewing ray. Bright surfaces
    // lose contrast with distance, with a warm forward-scattering lobe.
    float outdoors=max(1.-inside,smoothstep(13.,35.,dist));
    float valley=exp(-.064*max(0.,(eye.y+wp.y)*.5));
    float optical=grade.z*max(dist-4.,0.)*(.222+outdoors*(.539+.394*valley));
    float sunWard=pow(sat(dot(-V,L)),5.);
    float air=(1.-exp(-optical))*(.94+.324*day);
    vec3 horizon=mix(vec3(.163,.208,.322),vec3(.393,.473,.584),day);
    horizon+=vec3(.51,.313,.168)*sunWard*(.54+.46*day);
    shaded=mix(shaded,horizon,min(.694,air));
    if(!mirrorPass&&day>.5&&dist>2.){
        float airLight=volumeSun(lc,dist);
        shaded+=vec3(.306,.242,.143)*airLight*(.451+1.413*sunWard)*smoothstep(2.,5.,dist);
    }
    // The opaque alpha channel encodes either a near-surface reflection
    // (0..95) or an octahedral direction for fine shadows (96..239). 255 is
    // the neutral sentinel. This packing also works in an RGBA8 framebuffer.
    // The separate glass/precipitation pass preserves destination alpha.
    bool conductor=m==2||m==25||m==29||m==41;
    bool coated=m==12||m==28||m==40||m==42||m==8;
    float tag=1.;
    if(!mirrorPass&&!clay&&dist<7.5){
        if(rough<.54&&(coated||conductor)){
            tag=((conductor?48.:0.)+floor(rough*88.))/255.;
        }else if(dot(key,key)>.004&&inside>.183&&m!=4&&m!=24&&m!=7){
            vec3 v=vec3(dot(key,rightV),dot(key,upV),dot(key,forwardV));
            v/=dot(abs(v),vec3(1.));
            vec2 oct=v.z<0.?(1.-abs(v.yx))*mix(vec2(-1.),vec2(1.),step(vec2(0.),v.xy)):v.xy;
            vec2 code=round(oct*5.5+5.5);
            tag=(96.+code.x+12.*code.y)/255.;
        }
    }
    shaded*=1.+viewThroughWindow()*vec3(2.486,2.754,2.991);
    pixel=vec4(shaded,tag);
}
