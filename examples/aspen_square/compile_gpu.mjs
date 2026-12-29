// Run with NODE_PATH pointing to the offline naga-wasm@31.1.0 installation.
import {readFileSync,writeFileSync} from 'node:fs';
import {compileMaterial,specializeFragment,liftFrameValue,liftFramePairs} from '../../tools/flint_material_wgsl.mjs';
import {compileInstanceIds} from '../../tools/flint_instance_ids.js';
import {gzipSync} from 'node:zlib';
import {createHash} from 'node:crypto';
const read=file=>readFileSync(new URL(file,import.meta.url),'utf8');
const cache={},host=read('host.js'),scene=read('scene.vert');
function add(name,vs,fs){
  console.log('WGSL',name);
  cache[name]=compileMaterial(name,vs,fs);
}
add('stage',scene,read('scene.frag'));
// Only verified opaque main-view streams use this program. Clip tests and
// both alpha thresholds remain in the general shader for mixed streams.
const opaque=read('scene.frag').replace(/^    if\(mirrorPass&&.*\)discard;$/m,'')
  .replace(/^        if\(sprig\.a<.*\)discard;$/m,'').replace(/^        if\(needles<.*\)discard;$/m,'');
if(/\bdiscard\b/.test(opaque))throw Error('New cutout needs an eligibility rule');
add('opaque',scene,opaque);
for(const name of ['mirrorDepth','shadeDepth']){
  const fragment=host.split('const '+name+'=makeProgram(')[1].split('`')[1];
  add(name,scene,fragment);
}
add('depth',scene,'void main(){}');
const postVs=host.split("const post=makeProgram('")[1].split("'")[0].replaceAll('\\n','\n');
const postSource=read('post.frag');
const meter=postSource.match(/float focus=pos\(vec2\(\.5\)\)\.z;[\s\S]*?focus=clamp\(.*?;/)?.[0];
if(!meter)throw Error('Missing depth meter');
const [meterVertex,meterFrag]=liftFrameValue(postVs,postSource,{
  name:'frameFocus',type:'float',expression:'meterFocus()',statement:meter,
  inputs:`uniform sampler2D depthMap;
float viewZ(vec2 uv){return .046*169./(169.-textureLod(depthMap,uv,0.).r*(169.-.046));}
float meterFocus(){`+meter.replace(/pos\((vec2\([^)]+\))\)\.z/g,'viewZ($1)')+'return focus;}'
});
// Keep the exact f32 angle recurrence. The 4/6/12 tap kernels depend only
// on this frame's phase and preset. Radius and depth rejection stay local.
const rings=meterFrag.match(/int ringSamples=[^;]+;/)?.[0];
const angle=meterFrag.match(/float a0=phase[^;]+;/)?.[0];
const loop=meterFrag.match(/for\(int j=0;j<(\d+);j\+\+\)\{\s*if\(j>=ringSamples\)break;\s*(a0\+=[^;]+;)\s*vec2 ringOffset=([^;]+;)([^{}]+)\}/);
if(!rings||!angle||!loop||!loop[4].includes('ringOffset'))throw Error('Missing lens kernel');
const [postVertex,postFrag]=liftFramePairs(meterVertex,meterFrag.replace(angle,''),{
  name:'lensPair',count:Number(loop[1]),inputs:'uniform bool moving,compact;\nuniform float phase;',
  setup:rings+'\n'+angle,statement:loop[0],
  step:(field,j)=>loop[2]+'\n'+field+'='+loop[3].replace(/\bj\b/g,String(j)),
  consume:(field,j)=>'if('+j+'<ringSamples){'+loop[4].replace(/\bringOffset\b/g,field)+'}'
});
add('post',postVertex,postFrag.replaceAll(/\bfocus\b/g,'frameFocus').replace('void main()', 'uniform bool present;\nvoid main()')
    .replaceAll('gl_FragCoord.xy','vec2(gl_FragCoord.x,present?screen.y-gl_FragCoord.y:gl_FragCoord.y)'));
for(const [file,names] of [['terrain.js',['sky','spruce']],['render.js',['weather']],['../../tools/gaussian_webgl.js',['gaussian']]]){
  const programs=read(file).matchAll(/makeProgram\(\x60([^\x60]+)\x60,\s*\x60([^\x60]+)\x60/g);
  for(let [,vs,fs] of programs){
    const name=names.shift();
    if(name==='weather'){
      vs=vs.replace('gl_VertexID','gl_InstanceID').replace('void main()', 'uniform vec2 viewportSize;\nout vec2 corner;\nvoid main()')
        .replace(/gl_PointSize=([^;]+);/,'corner=vec2(gl_VertexIndex&1,gl_VertexIndex>>1); gl_Position.xy+=(corner*2.-1.)*($1)*gl_Position.w/viewportSize;');
      fs=fs.replace('gl_PointCoord','corner').replace('void main()','in vec2 corner;\nvoid main()');
    }
    add(name,vs,fs);
  }
  if(names.length)throw Error('Missing '+names);
}
// R32 carries the winning draw, instance and material. Shading reuses the
// raster interpolants, including the derivatives of rotated texture charts.
const tagged=scene.replace('void main(){','flat out uint recordId;\nvoid main(){recordId=uint(gl_InstanceID);');
add('coverage',tagged,`flat in vec3 attrs;
flat in uint recordId;
uniform float batchId;
out uint key;
void main(){key=(uint(batchId)<<24)|(recordId<<6)|uint(attrs.x+.5);}`);
for(const [name,source] of [['visible',read('scene.frag')],['opaqueWinner',opaque]])
add(name,tagged,source.replace('void main(){',`
flat in uint recordId;
uniform float batchId;
uniform usampler2D winners;
void main(){
  uint hitKey=texelFetch(winners,ivec2(gl_FragCoord.xy),0).x;
  if((hitKey>>6)!=((uint(batchId)<<18)|recordId))discard;`)
  .replace('int m=int(attrs.x+.5);','int m=int(hitKey&63u);'));
for(const p of [cache.stage,cache.visible,cache.opaque,cache.opaqueWinner]){
  for(const t of p.textures)if(['windows','lights'].includes(t.name))t.sampleType='unfilterable-float';
}
// Keep the layout within WebGPU's core sixteen sampled textures by
// accessing the two-vec4 light table as read-only storage in the ID pass.
for(const vis of [cache.visible,cache.opaqueWinner]){
vis.fs=vis.fs.replace('var t_lights: texture_2d<f32>;','var<storage, read> t_lights: array<vec4f>;')
  .replace(/textureLoad\(t_lights, vec2<i32>\(([01])i, (\w+)\), 0i\)/g,'t_lights[2*$2+$1]');
if(vis.fs.includes('textureLoad(t_lights')||!vis.fs.includes('t_lights[2*'))throw Error('Light table translation failed');
vis.textures.find(t=>t.name==='lights').storage=true;
vis.textures.find(t=>t.name==='winners').loadOnly=true;
}
if(JSON.stringify(cache.visible.slots)!==JSON.stringify(cache.opaqueWinner.slots)||
   JSON.stringify(cache.stage.slots)!==JSON.stringify(cache.opaque.slots))throw Error('Opaque layout drift');

Object.assign(cache.post.textures.find(t=>t.name==='depthMap'),{sampleType:'depth',vertex:true});
// Both stages read the single-mip depth texture at an explicit level.
for(const key of ['vs','fs']){
  cache.post[key]=cache.post[key].replace('t_depthMap: texture_2d<f32>','t_depthMap: texture_depth_2d')
    .replace(/textureSampleLevel\(t_depthMap, s_depthMap, ([^,]+), 0f\)/g,'vec4f(textureSampleLevel(t_depthMap, s_depthMap, $1, 0))');
  if(!cache.post[key].includes('vec4f(textureSampleLevel(t_depthMap')||
     cache.post[key].includes('textureSample(t_depthMap'))throw Error('Depth read translation failed');
}
const flags=['mirrorPass','compact','clay','reuseFloor','summer'];
specializeFragment(cache.stage,flags,'m');
specializeFragment(cache.opaque,flags,'m');
specializeFragment(cache.opaqueWinner,flags,'m');
// Optional paths stay out of the startup shader compilation queue.
cache.opaque.when=['tile','single'];
cache.opaqueWinner.when=['tile','winners'];
specializeFragment(cache.visible,flags,'m');
specializeFragment(cache.post,['moving','compact','bloom','present']);
compileInstanceIds(cache);
writeFileSync(new URL('materials.wgsl.gz',import.meta.url),gzipSync(JSON.stringify(cache),{level:9}));
const inputs=['scene.vert','scene.frag','post.frag','host.js','render.js','terrain.js','../../tools/gaussian_webgl.js',
  'compile_gpu.mjs','../../tools/flint_instance_ids.js','../../tools/flint_material_wgsl.mjs','materials.wgsl.gz'];
const sums=Object.fromEntries(inputs.map(name=>[name,createHash('sha256').update(readFileSync(new URL(name,import.meta.url))).digest('hex')]));
writeFileSync(new URL('materials.sha256.json',import.meta.url),JSON.stringify(sums,null,2)+'\n');
