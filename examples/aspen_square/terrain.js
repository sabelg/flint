// The distant landscape uses its own near and far planes so the 14.5 km
// sight line never costs a bit of the depth precision used on the furniture.
const sky=makeProgram(`#version 300 es
layout(location=0) in vec3 position;
layout(location=1) in vec3 normal;
uniform vec3 eye,forwardV,rightV,upV;
uniform vec2 lens;
uniform bool relief;
out vec3 point,nrm;
void main(){
 if(!relief){
   vec2 uv=vec2(float(gl_VertexID==2),float(gl_VertexID==1))*4.-1.;
   point=forwardV+rightV*uv.x*lens.x+upV*uv.y*lens.y;
   nrm=vec3(0.,1.,0.);
   gl_Position=vec4(uv,1.,1.);
 }else{
   point=position;nrm=normal;
   vec3 d=position-eye;
   float w=dot(d,forwardV);
   const float n=2.,f=17000.;
   gl_Position=vec4(dot(d,rightV)/lens.x,dot(d,upV)/lens.y,((f+n)*w-2.*f*n)/(f-n),w);
 }
}`,`#version 300 es
precision highp float;
in vec3 point,nrm;
uniform vec3 eye;
uniform sampler2D grainMap,treeShadows;
uniform float day;
uniform bool summer,relief;
out vec4 rgba;
const vec3 L=vec3(.456,.815,.359);
float field(vec2 x){
 vec2 f=fract(x);
 return textureLod(grainMap,(floor(x)+f*f*(3.-2.*f)+.5)/512.,0.).r;
}
float fbm(vec2 p){
 const mat2 octave=mat2(1.77,1.12,-1.12,1.77);
 float v=.523*field(p);p=octave*p;
 v+=.261*field(p);p=octave*p;
 v+=.133*field(p);p=octave*p;
 return v+.083*field(p);
}
vec3 air(vec3 v){
 float a=max(0.,v.y),g=max(0.,dot(v,L));
 float west=clamp(v.x*.5+.5,0.,1.);
 vec3 rim=mix(mix(vec3(.336,.291,.386),vec3(.902,.455,.294),west),vec3(1.15,1.41,1.62),day);
 vec3 blue=mix(vec3(.043,.082,.195),vec3(.145,.395,.855),day);
 return mix(rim,blue,1.-exp(-a*4.63))+day*(.089*pow(g,7.)+1.27*pow(g,170.)+8.*smoothstep(.99988,.99998,g))*vec3(1.,.885,.718);
}
vec3 skyRadiance(vec3 v){
 vec2 p=v.xz/(max(v.y,0.)+.073);
 p=mat2(.66,.52,-.52,.66)*p;
 float density=fbm(p*vec2(.925,1.32)+vec2(28.,9.));
 float spread=fbm(p*vec2(2.8,3.92)+density*1.82);
 float textureCloud=fbm(p*15.1+spread*2.25);
 float cloud=smoothstep(.452,.673,density*.705+spread*.219+textureCloud*.076);
 float shadow=smoothstep(.351,.653,spread*.71+textureCloud*.29);
 float streaks=fbm(p*vec2(1.78,7.12)+.536*density);
 vec3 steam=mix(vec3(.545,.678,.903),vec3(2.18,2.31,2.39),shadow);
 steam=mix(mix(vec3(.159,.144,.237),vec3(.68,.366,.271),shadow),steam,day);
 vec3 c=air(v);
 return mix(c,steam,(cloud+.19*smoothstep(.47,.79,streaks)*(1.-cloud))*smoothstep(.016,.184,v.y));
}
vec3 terrain(vec3 p,vec3 v){
 vec3 N=normalize(nrm);
 float dist=length(p-eye);
 vec2 st=p.xz+vec2(.236,-.566)*p.y;
 float crag=fbm(st*.0085);
 float bare=fbm(p.xz*.00275+2.71*crag);
 float drift=fbm(st*.043+bare);
 // Filter subpixel foliage across distant slopes. Use metric texture
 // coordinates rather than a displacement by rapidly varying normals.
 vec2 treeSpace=(p.xz+vec2(.153,.084)*p.y)*.196;
 float leaf=texture(grainMap,treeSpace/512.).r;
 float needles=texture(grainMap,treeSpace*2.19/512.).r;
 float rock=texture(grainMap,st*.423/512.).r;
 float scree=fbm(vec2(p.x-.34*p.z,.65*p.y+p.z*.073)*vec2(.038,.205)+crag*4.91);
 float slope=1.-N.y;
 float light=clamp(dot(N,L)+.637*(crag-.5)+.253*(drift-.5),0.,1.);
 // Subalpine spruce, broken timberline, glades and exposed stone. Sun
 // catches the crown tips first. The two seasons share the same stands.
 float timber=(1.-smoothstep(856.,1112.,p.y+481.*(bare-.5)+241.*(crag-.5)));
 timber*=1.-smoothstep(.157,.287,slope+.137*(.5-crag));
 float glade=smoothstep(.521,.771,bare+.29*(drift-.5)+.251*(crag-.5));
 float trails=0.;
 if(p.z < -180. && p.z > -3420. && abs(p.x)<1650.){
   float track=sin(p.z*.0064)*73.+140.*sin(p.z*.0018)+23.*sin(p.z*.013);
   float run=min(abs(p.x-track-.081*p.z),abs(p.x+.319*p.z+track*.661-142.));
   trails=(1.-smoothstep(18.,38.,run+12.*(drift-.5)))*smoothstep(-3420.,-2600.,p.z);
 }
 float grove=timber*(1.-max(glade,trails));
 float tree=smoothstep(.173,.821,grove*(.516+.449*leaf+.175*needles+.131*(drift-.5)));
 float shale=smoothstep(.073,.272,slope+.083*(rock-.5)+.118*(crag-.5));
 float variation=.703+.566*(drift-.5)+.594*rock;
 vec3 stone=mix(vec3(.127,.091,.068),vec3(.436,.346,.251),smoothstep(.264,.761,scree))*variation;
 vec3 grass=mix(vec3(.119,.178,.051),vec3(.315,.292,.134),bare)*variation;
 vec3 spruce=mix(vec3(.009,.032,.031),vec3(.091,.123,.049),leaf)*(.42+.91*needles);
 vec3 land=mix(grass,stone,shale);
 float snowline=summer?1486.:148.;
 float snow=smoothstep(snowline-189.,snowline+32.,p.y+351.*(crag-.5)+161.*(drift-.5)-498.*slope);
 snow*=1.-smoothstep(.115,.351,slope+.102*(rock-.5));
 if(!summer){
   snow=max(snow,.948*(1.-shale));
   spruce+=vec3(.166,.214,.284)*smoothstep(.251,.773,leaf*.323+needles*.229+drift*.448);
   spruce+=vec3(.034,.05,.068)*variation;
 }
 land=mix(land,vec3(.896,.945,1.)*(.85+.227*drift),snow);
 land=mix(land,spruce,tree);
 float pool=smoothstep(.263,.648,fbm(p.xz*.00076+3.12));
 vec3 ambient=mix(vec3(.176,.235,.392),vec3(.42,.551,.733),day);
 vec3 direct=mix(vec3(.298,.131,.067),vec3(1.44,1.286,1.08),day);
 vec2 uv=(p.xz-p.y*vec2(.56,.44))/4550.+.5;
 float shadow=texture(treeShadows,uv).r*(1.-smoothstep(.453,.499,max(abs(uv.x-.5),abs(uv.y-.5))));
 float understory=fbm(p.xz*.271+drift*2.312);
 land*=.782+.436*understory;
 vec3 c=land*(ambient*(.41+.338*N.y)*(1.-.213*shadow)+direct*light*(.224+.776*pool)*(1.-.92*shadow));
 float haze=1.-exp(-dist*mix(.000174,.000128,day)*max(.51,1.-p.y*.00024));
 return mix(c,air(v)*mix(.432,.686,day),haze);
}
void main(){
 vec3 v=normalize(relief?point-eye:point);
 rgba=vec4(relief?terrain(point,v):skyRadiance(v),1.);
}`,'sky');
// Two intersecting whorls per spruce. All four sides have depth and are
// rooted inside a surveyed triangle. Stable IDs keep crowns still in motion.
const spruce=makeProgram(`#version 300 es
layout(location=0) in vec3 root;
uniform vec3 eye,forwardV,rightV,upV;
uniform vec2 lens;
uniform bool shade;
flat out float dye;
out vec3 branch;
out float needles;
void main(){
 int j=gl_VertexID;
 float crown=float(j/12);
 int corner=j%3;
 float seed=float(gl_InstanceID);
 dye=fract(seed*.618034);
 float height=5.46+10.78*fract(seed*.329647+1.133*dye);
 float a=(float((j%12)/3)+float(corner))*1.57079633+3.51*dye+.76*crown;
 vec2 axis=vec2(cos(a),sin(a));
 float width=height*mix(.226,.154,crown)*(.79+.42*fract(seed*.4142135));
 float y=corner==2?.779+.221*crown:-.163+.49*crown;
 vec3 p=root+vec3(0.,y*height,0.);
 if(corner!=2)p.xz+=axis*width;
 branch=vec3((p.xz-root.xz)/width,y);
 if(shade){gl_Position=vec4((p.xz-p.y*vec2(.56,.44))/2275.,0.,1.);return;}
 needles=.613+.37*y+.138*dot(axis,vec2(.7,.71));
 vec3 d=p-eye;
 float z=dot(d,forwardV);
 const float n=2.,f=17000.;
 gl_Position=vec4(dot(d,rightV)/lens.x,dot(d,upV)/lens.y,((f+n)*z-2.*n*f)/(f-n),z);
}`,`#version 300 es
precision highp float;
uniform float day;
uniform bool summer;
in float needles;
in vec3 branch;
uniform bool shade;
flat in float dye;
out vec4 rgba;
void main(){
 if(shade){rgba=vec4(1.);return;}
 // Break up the edges of distant boughs without rotating cards to the viewer.
 float spiral=branch.z*15.43+dye*12.1;
 float bud=fract(spiral+.228*sin(dot(branch.xy,vec2(11.,6.3))+dye*154.));
 float mantle=length(branch.xy);
 if(mantle>.31+.52*(1.-clamp(branch.z,0.,1.))-.245*bud)discard;
 vec3 bark=mix(vec3(.012,.032,.029),vec3(.073,.117,.054),dye);
 if(!summer)bark+=vec3(.177,.209,.248)*smoothstep(.66,.99,needles);
 vec3 c=bark*needles*(.69+.573*bud)*mix(vec3(.183,.204,.285),vec3(1.31,1.18,1.01),day);
 float haze=1.-exp(-.000101/gl_FragCoord.w);
 rgba=vec4(mix(c,mix(vec3(.183,.14,.192),vec3(.491,.689,.916),day),haze),1.);
}`,'spruce');
// A parallel projection along the hotel sun vector gives thousands of trees
// a shared filtered shadow footprint. Rebuild it only on detail changes.
const shadowSpan=coarsePointer?1024:2048;
const treeShadows=texture(shadowSpan,shadowSpan,gl.R8,6);
const treeTarget=gl.createFramebuffer();
let treeLevel=null;
function bakeStand(){
  if(treeLevel===low)return;
  gl.bindFramebuffer(fb,treeTarget);
  gl.framebufferTexture2D(fb,gl.COLOR_ATTACHMENT0,tex2,treeShadows,0);
  checkFB();gl.viewport(0,0,shadowSpan,shadowSpan);
  gl.disable(gl.DEPTH_TEST);gl.clearBufferfv(gl.COLOR,0,new Float32Array(4));
  use(spruce);i('shade',1);
  gl.bindVertexArray(highCountryMesh.forest[+low]);
  gl.drawArraysInstanced(gl.TRIANGLES,0,low?12:24,highCountryMesh.firCount);
  gl.bindVertexArray(null);gl.bindFramebuffer(fb,null);
  gl.bindTexture(tex2,treeShadows);gl.generateMipmap(tex2);
  i('shade',0);treeLevel=low;
}
function drawRange(setCamera,simple,indirect=null,deferDepth=false){
  use(sky);setCamera();i('summer',summer);bind('grainMap',0,grain);bind('treeShadows',1,treeShadows);f('day',day);
  gl.enable(gl.DEPTH_TEST);gl.depthFunc(gl.LESS);
  i('relief',1);
  const {vao,ni,shortCount}=highCountryMesh;
  gl.bindVertexArray(vao);
  if(indirect)gpu.draw(gl.TRIANGLES,0,1,0,true,indirect);
  else gl.drawElements(gl.TRIANGLES,simple?shortCount:ni,gl.UNSIGNED_INT,simple?ni*4:0);
  use(spruce);setCamera();i('summer',summer);f('day',day);
  gl.bindVertexArray(highCountryMesh.forest[+simple]);
  gl.drawArraysInstanced(gl.TRIANGLES,0,simple?12:24,highCountryMesh.firCount);
  gl.bindVertexArray(null);use(sky);
  gl.depthFunc(gl.LEQUAL);i('relief',0);gl.drawArrays(gl.TRIANGLES,0,3);
  gl.depthFunc(gl.LESS);if(!deferDepth)gl.clear(gl.DEPTH_BUFFER_BIT);
}
// Glazing and glossy metals sample a reflection probe rendered directly from
// the elevation mesh. The primary view and planar reflections always use 3D.
const rangeSize=coarsePointer?128:256;
const probe=texture(rangeSize,rangeSize,hdr,1,cube);
const probeF=gl.createFramebuffer(),probeDepth=texture(rangeSize,rangeSize,gl.DEPTH_COMPONENT24);
let rangeLight='';
function updateRange(){
  bakeStand();
  const key=summer+'-'+day+'-'+low;
  if(key===rangeLight)return;
  const faces=[
   [[0,0,-1],[0,-1,0],[1,0,0]],[[0,0,1],[0,-1,0],[-1,0,0]],
   [[1,0,0],[0,0,1],[0,1,0]],[[1,0,0],[0,0,-1],[0,-1,0]],
   [[1,0,0],[0,-1,0],[0,0,1]],[[-1,0,0],[0,-1,0],[0,0,-1]]];
  gl.bindFramebuffer(fb,probeF);gl.viewport(0,0,rangeSize,rangeSize);
  gl.framebufferTexture2D(fb,gl.DEPTH_ATTACHMENT,tex2,probeDepth,0);
  faces.forEach(([r,u,d],k)=>{
    gl.framebufferTexture2D(fb,gl.COLOR_ATTACHMENT0,gl.TEXTURE_CUBE_MAP_POSITIVE_X+k,probe,0);
    checkFB();gl.clear(gl.DEPTH_BUFFER_BIT);
    drawRange(()=>camera([0,7,0],r,u,d,1,1),true);
  });
  gl.bindFramebuffer(fb,null);rangeLight=key;
}
