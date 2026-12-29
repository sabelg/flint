// Offline conversion of linked ES material pairs. No shader compiler ships to clients.
import {createRequire} from 'node:module';
import {pathToFileURL} from 'node:url';
import {execFileSync} from 'node:child_process';
import {readFileSync,writeFileSync,mkdtempSync,rmSync} from 'node:fs';
import {tmpdir} from 'node:os';
import {join} from 'node:path';
const {translate}=await import(pathToFileURL(createRequire(import.meta.url).resolve('naga-wasm')));

export function compileMaterial(label,vs,fs){
  const slots={},textures=[],uniforms=new Map(),varyings=new Map();
  const clean=shader=>shader.replace(/#version 300 es|precision \w+ \w+;|invariant gl_Position;|\/\/[^\n]*/g,'')
    .replace(/uniform\s+(?:highp\s+)?(\w+)\s+([\w ,]+);/g,(_,type,names)=>{
      for(const name of names.split(',').map(x=>x.trim())){
        if(uniforms.has(name)&&uniforms.get(name)!==type)throw Error('Mismatched '+name);
        uniforms.set(name,type);
      }
      return '';
    }).replaceAll('gl_VertexID','gl_VertexIndex').replaceAll('gl_InstanceID','gl_InstanceIndex');
  vs=clean(vs);fs=clean(fs);
  let pre='#version 450\nlayout(set=0,binding=0,std140) uniform Frame { vec4 flintValues[48]; };\n';
  let count=0;
  for(const [name,type] of uniforms){
    if(type.includes('sampler')){
      const b=textures.length*2,tex=type.replace('sampler','texture').replace('Shadow','');
      pre+='layout(set=1,binding='+b+') uniform '+tex+' t_'+name+';\n'
        +'layout(set=1,binding='+(b+1)+') uniform '+(type.endsWith('Shadow')?'samplerShadow':'sampler')+' s_'+name+';\n'
        +'#define '+name+' '+type+'(t_'+name+',s_'+name+')\n';
      textures.push({name,type});
    }else{
      const value='flintValues['+count+']';
      const expr={bool:value+'.x>0.5',float:value+'.x',vec2:value+'.xy',vec3:value+'.xyz',vec4:value,ivec4:'ivec4('+value+')'}[type];
      if(!expr||count>=48)throw Error('Unsupported uniform '+name);
      pre+='#define '+name+' ('+expr+')\n';
      slots[name]=count++;
    }
  }
  function link(src,vert){
    return src.replace(/(^|[;\n])([ \t]*)(flat\s+)?(in|out)\s+(\w+)\s+([\w ,]+)(?=;)/gm,
      (_,start,indent,flat,dir,type,names)=>start+indent+names.split(',').map(n=>{
        n=n.trim();
        if(vert&&!varyings.has(n))return type+' '+n;
        if(!vert&&dir==='in')varyings.set(n,varyings.size);
        return 'layout(location='+(varyings.get(n)??0)+') '+(flat||'')+dir+' '+type+' '+n;
      }).join(';\n'));
  }
  fs=link(fs,false);
  vs=link(vs,true).replace(/void main\s*\(\)/,'void flintVertex()')+
    '\nvoid main(){flintVertex();gl_Position.z=(gl_Position.z+gl_Position.w)*.5;}';
  const dir=mkdtempSync(join(tmpdir(),'flint-wgsl-'));
  function compile(stage,source){
    const file=join(dir,label+'.'+stage);
    writeFileSync(file,pre+source);
    execFileSync('glslc',[file,'-o',file+'.spv']);
    let code=translate({from:'spirv',to:'wgsl',source:readFileSync(file+'.spv')});
    if(stage==='frag')code='diagnostic(off, derivative_uniformity);\n'+code;
    return code;
  }
  try{return {slots,textures,vs:compile('vert',vs),fs:compile('frag',fs)}}
  finally{rmSync(dir,{recursive:true,force:true})}
}

// Convert declared boolean uniforms into overridable constants. A negative
// override retains the original load, so an asynchronous variant can always
// use the unspecialized pipeline while it is being prepared.
export function specializeFragment(program,flags,materialVariable=null){
  if(flags.length>16||new Set(flags).size!==flags.length)throw Error('Invalid specialization flags');
  let source=program.fs, declarations='';
  const slots=flags.map((flag,index)=>{
    const slot=program.slots[flag],load='unnamed.flintValues['+slot+'i][0u]';
    if(!Number.isInteger(slot)||!source.includes(load))throw Error('Missing fragment input '+flag);
    const key='flintFlag'+index;
    declarations+='override '+key+': f32 = -1.0f;\n';
    source=source.replaceAll(load,'select('+load+', '+key+', '+key+' >= 0.0f)');
    return slot;
  });
  if(materialVariable){
    if(!/^[A-Za-z_]\w*$/.test(materialVariable))throw Error('Invalid material variable');
    const assignment=new RegExp('^    '+materialVariable+' = ((?:i32|bitcast<i32>)\\([^;]+\\));$','gm');
    if([...source.matchAll(assignment)].length!==1)throw Error('Expected a single material assignment');
    declarations+='override flintMaterial: i32 = -1i;\n';
    source=source.replace(assignment,'    '+materialVariable+' = select($1, flintMaterial, flintMaterial >= 0i);');
  }
  program.fs=source.replace('struct Frame {',declarations+'struct Frame {');
  if(!program.fs.includes(declarations))throw Error('Missing WGSL frame definition');
  program.variants={slots,material:!!materialVariable};
}

// Lift a spatially constant fragment calculation to a flat vertex output.
// The caller supplies independent, explicit-LOD expressions and declares
// the sampled resources. Interpolation and per-fragment derivatives are unsafe.
export function liftFrameValue(vs,fs,{name,type,expression,statement,inputs}){
  if(!/^[A-Za-z_]\w*$/.test(name)||!['float','vec2','vec3','vec4'].includes(type)||
     vs.split('void main()').length!==2||fs.split(statement).length!==2)
    throw Error('Invalid frame value '+name);
  const at=vs.lastIndexOf('}');
  if(at<0)throw Error('Missing vertex entry');
  return [
    vs.slice(0,at).replace('void main()',inputs+'\nflat out '+type+' '+name+';\nvoid main()')+
      '\n'+name+'='+expression+';\n'+vs.slice(at),
    fs.replace('void main()','flat in '+type+' '+name+';\nvoid main()').replace(statement,'')
  ];
}

// Precompute a frame-invariant vec2 sequence on a fullscreen triangle.
// Pack two entries per flat varying, and expand their consumers in order.
// Each step writes one vec2 lvalue. The caller keeps spatially varying
// scale, explicit-LOD texture reads and filtering in the fragment shader.
export function liftFramePairs(vs,fs,{name,count,inputs,setup,statement,step,consume}){
  if(!/^[A-Za-z_]\w*$/.test(name)||!Number.isInteger(count)||count<2||count%2||
     vs.split('void main()').length!==2||fs.split('void main()').length!==2||
     fs.split(statement).length!==2)throw Error('Invalid frame sequence '+name);
  const at=vs.lastIndexOf('}');
  if(at<0)throw Error('Missing vertex entry');
  const fields=Array.from({length:count/2},(_,i)=>name+i);
  const outputs=fields.map(id=>'flat out vec4 '+id+';').join('\n');
  const taps=Array.from({length:count},(_,i)=>fields[i>>1]+(i%2?'.zw':'.xy'));
  return [
    vs.slice(0,at).replace('void main()',inputs+'\n'+outputs+'\nvoid main()')+
      '\n'+setup+'\n'+taps.map(step).join('\n')+'\n'+vs.slice(at),
    fs.replace('void main()',outputs.replaceAll('flat out','flat in')+'\nvoid main()')
      .replace(statement,taps.map(consume).join('\n'))
  ];
}
