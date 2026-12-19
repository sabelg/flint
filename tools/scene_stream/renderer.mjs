import {residency} from './residency.mjs';
import {createPlanner,drawTable,weldPage} from './scene.mjs';

// A small uniform array avoids an extra vertex texture fetch, integer
// division and texture uploads. Keep a fixed size to bound shader variants.
export const SMALL_DRAW_LIMIT=16;
export function drawMode(n,multi,compact=true){
  return n===1?'single':!multi?'fallback':compact&&n<=SMALL_DRAW_LIMIT?'compact':'multi';
}

// Reserve the projection, light and sampler uniforms. Power-of-two capacities
// limit shader variants. Keep the integer texture when the device is too small.
export function drawTableMode(gl,n,multi,compact=true,packed=true){
  const mode=drawMode(n,multi,compact);
  if(mode==='multi'&&compact&&packed&&n<=1024){
    const width=2**Math.ceil(Math.log2(n));
    if(width/4+8<=gl.getParameter(gl.MAX_VERTEX_UNIFORM_VECTORS))
      return {mode:'compact',width};
  }
  return {mode,width:0};
}

export function renderPlanner(gl,scene,options){
  return createPlanner(scene,{...options,depthBits:gl.getParameter(gl.DEPTH_BITS)});
}

// Camera motion can change the projection without changing the commands.
// Compare the ordered (draw, page) pairs after applying the residency budget.
export function selectionChanged(n,reuse=true){
  const ids=new Int32Array(n),pages=new Int32Array(n);
  let count=-1,revision,generation;
  return (frame,sceneRevision,layoutGeneration=0)=>{
    if(!reuse)return true;
    const {order,levels,visible}=frame;
    let i=0;
    if(count===visible&&revision===sceneRevision&&generation===layoutGeneration){
      while(i<count&&ids[i]===order[i]&&pages[i]===levels[order[i]])i++;
      if(i===count)return false;
    }
    for(;i<visible;i++){
      ids[i]=order[i];pages[i]=levels[order[i]];
    }
    count=visible;revision=sceneRevision;generation=layoutGeneration;
    return true;
  };
}

// Every surviving draw must address the same index range. A mesh with
// multiple LODs can select different pages for different instances.
export function gpuPolicy(scene,options={}){
  const draws=scene.draws,mesh=draws[0].mesh;
  const instanced=options.instanceRepeats!==false&&options.multiDraw!==false&&
    draws.length>=4&&!scene.meshes[mesh].fine&&draws.every(d=>d.mesh===mesh);
  const glow=options.specializeEmission===false||draws.some(d=>d.emission.some(x=>x!==0));
  return {instanced,glow};
}

export function shaders(textured,mode,width=0,{instanced=false,glow=true}={}){
  const compact=mode==='compact',multi=mode==='multi',single=mode==='single';
  const draw=instanced?'gl_InstanceID':'gl_DrawID';
  const vertex=(!instanced&&(multi||compact)?'#extension GL_ANGLE_multi_draw : require\n':'')+`
precision highp float;
precision highp int;
layout(location=0) in vec3 position;
layout(location=1) in vec3 normal;
layout(location=2) in vec4 tint;
${textured?'layout(location=3) in vec2 uv;out vec3 tex;':''}
uniform highp sampler2D transforms;
uniform mat4 vp;
uniform vec3 sun;
${width?`uniform ivec4 drawIds[${width/4}];`:compact?`uniform int drawIds[${SMALL_DRAW_LIMIT}];`:multi?'uniform highp usampler2D drawIdTexture;':single?'':'uniform int drawIndex;'}
out vec3 lit;
${glow?'out vec3 glow;':''}
vec4 rec(int id,int slot){return texelFetch(transforms,ivec2(slot,id),0);}
void main(){
  ${width?`int id=drawIds[${draw}>>2][${draw}&3];`:compact?`int id=drawIds[${draw}];`:multi?`int width=textureSize(drawIdTexture,0).x;
  int id=int(texelFetch(drawIdTexture,ivec2(${draw}%width,${draw}/width),0).r);`:single?'int id=0;':'int id=drawIndex;'}
  vec4 p=vec4(position,1.);
  vec3 world=vec3(dot(rec(id,0),p),dot(rec(id,1),p),dot(rec(id,2),p));
  vec3 n=vec3(dot(rec(id,3).xyz,normal),dot(rec(id,4).xyz,normal),dot(rec(id,5).xyz,normal));
  n*=inversesqrt(max(dot(n,n),1.e-24));
  vec4 base=rec(id,6);
  lit=tint.rgb*base.rgb*(.35+.65*max(dot(n,sun),0.));
  ${glow?'glow=rec(id,7).rgb;':''}
  ${textured?'tex=vec3(uv*rec(id,8).xy,base.w);':''}
  gl_Position=vp*vec4(world,1.);
}`;
  const fragment=`precision highp float;
in vec3 lit; ${glow?'in vec3 glow;':''}
${textured?'uniform highp sampler2DArray atlas;in vec3 tex;':''}
out vec4 frag;
void main(){
  vec3 light=lit${textured?'*texture(atlas,tex).rgb':''}${glow?'+glow':''};
  frag=vec4(sqrt(max(light,vec3(0.))),1.);
}`;
  return {vertex,fragment};
}

export function layout(scene){
  const attrs=[['pos',3],['normal',3],['color',4]];
  if(scene.atlas)attrs.push(['uvs',2]);
  const pages=[];
  let vertices=0,indices=0;
  scene.meshes.forEach((mesh,i)=>{
    for(const [j,desc] of [mesh.base,mesh.fine].entries()){
      if(!desc)continue;
      pages[2*i+j]={first:indices,vertex:vertices,vertices:desc.layout.pos[1]/3,count:desc.layout.index[1]};
      vertices+=desc.layout.pos[1]/3;indices+=desc.layout.index[1];
    }
  });
  const Index=vertices<=65535?Uint16Array:Uint32Array;
  return {attrs,pages,vertices,indices,Index};
}

export function createRenderer(gl,scene,options={}){
  const n=scene.draws.length;
  let plan=renderPlanner(gl,scene,options);
  const changed=selectionChanged(n,options.reuseCommands);
  const ext=options.multiDraw===false?null:gl.getExtension('WEBGL_multi_draw');
  const policy=gpuPolicy(scene,options);
  const {mode,width}=drawTableMode(gl,n,ext||policy.instanced,options.compactIds,options.packedIds);
  if(n>gl.getParameter(gl.MAX_TEXTURE_SIZE)||scene.layers.length+1>gl.getParameter(gl.MAX_ARRAY_TEXTURE_LAYERS))
    throw Error('Scene exceeds device table limits');
  const side=Math.ceil(Math.sqrt(n)),geometry=layout(scene);
  const memory=residency(scene,geometry,n*144+(mode==='multi'?4*side*side:0),options);
  const {vertex,fragment}=shaders(!!scene.atlas,mode,width,policy);
  const prog=gl.createProgram(),buffers=[],textures=[];
  const vao=gl.createVertexArray();
  function dispose(){
    for(const b of buffers)gl.deleteBuffer(b);
    for(const t of textures)gl.deleteTexture(t);
    gl.deleteVertexArray(vao);gl.deleteProgram(prog);
  }
  for(const [type,body] of [[gl.VERTEX_SHADER,vertex],[gl.FRAGMENT_SHADER,fragment]]){
    const s=gl.createShader(type);
    gl.shaderSource(s,'#version 300 es\n'+body);gl.compileShader(s);
    gl.attachShader(prog,s);gl.deleteShader(s);
    if(!gl.getShaderParameter(s,gl.COMPILE_STATUS)){
      const err=gl.getShaderInfoLog(s);dispose();throw Error(err);
    }
  }
  gl.linkProgram(prog);
  if(!gl.getProgramParameter(prog,gl.LINK_STATUS)){
    const err=gl.getProgramInfoLog(prog);dispose();throw Error(err);
  }
  gl.useProgram(prog);gl.bindVertexArray(vao);
  const {attrs,pages,Index}=geometry,{vertices,indices}=memory;
  const indexType=Index===Uint16Array?gl.UNSIGNED_SHORT:gl.UNSIGNED_INT;
  let gpuBytes=0;
  function buffer(target,size){
    const b=gl.createBuffer();buffers.push(b);gl.bindBuffer(target,b);
    gl.bufferData(target,size,gl.STATIC_DRAW);gpuBytes+=size;
    return b;
  }
  const attributes=attrs.map(([key,k],loc)=>{
    const data={pos:Uint16Array,normal:Int8Array,color:Uint8Array,uvs:Int16Array}[key];
    const type={Int8Array:gl.BYTE,Uint8Array:gl.UNSIGNED_BYTE,Uint16Array:gl.UNSIGNED_SHORT,Int16Array:gl.SHORT}[data.name];
    const buf=buffer(gl.ARRAY_BUFFER,vertices*k*data.BYTES_PER_ELEMENT);
    gl.enableVertexAttribArray(loc);gl.vertexAttribPointer(loc,k,type,true,0,0);return buf;
  });
  buffer(gl.ELEMENT_ARRAY_BUFFER,indices*Index.BYTES_PER_ELEMENT);
  let uploaded=0,weldedPages=0;
  function upload(id){
    const mesh=scene.pages[id],slot=pages[id];
    if(slot.uploaded||!mesh)return;
    attrs.forEach(([field,k],i)=>{
      const data=mesh[field];gl.bindBuffer(gl.ARRAY_BUFFER,attributes[i]);
      gl.bufferSubData(gl.ARRAY_BUFFER,slot.vertex*k*data.BYTES_PER_ELEMENT,data);
      uploaded+=data.byteLength;
    });
    const {index}=options.weldVertices===false?mesh:weldPage(mesh);
    if(index!==mesh.index)weldedPages++;
    const idx=new Index(index.length);
    for(let i=0;i<idx.length;i++)idx[i]=index[i]+slot.vertex;
    gl.bufferSubData(gl.ELEMENT_ARRAY_BUFFER,slot.first*Index.BYTES_PER_ELEMENT,idx);
    uploaded+=idx.byteLength;slot.uploaded=true;
  }
  scene.pages.forEach((_,id)=>{if(!memory.select||!(id&1))upload(id);});
  const uniform=name=>gl.getUniformLocation(prog,name);
  const vp=uniform('vp'),drawId=uniform('drawIndex');
  gl.uniform3fv(uniform('sun'),scene.view.sun);
  function texture(name,target=gl.TEXTURE_2D,filter=gl.NEAREST){
    const unit=textures.length;
    gl.activeTexture(gl.TEXTURE0+unit);gl.uniform1i(uniform(name),unit);
    const tex=gl.createTexture();textures.push(tex);gl.bindTexture(target,tex);
    gl.texParameteri(target,gl.TEXTURE_MAG_FILTER,filter);
    gl.texParameteri(target,gl.TEXTURE_MIN_FILTER,filter);
  }
  texture('transforms');
  gl.texImage2D(gl.TEXTURE_2D,0,gl.RGBA32F,9,n,0,gl.RGBA,gl.FLOAT,drawTable(scene));
  const ids=mode==='compact'?new Int32Array(width||SMALL_DRAW_LIMIT):new Uint32Array(side*side);
  const drawIds=mode==='compact'?uniform('drawIds[0]'):null;
  const offsets=new Int32Array(n),counts=new Int32Array(n);
  if(mode==='multi'){
    texture('drawIdTexture');
    gl.texStorage2D(gl.TEXTURE_2D,1,gl.R32UI,side,side);
  }
  if(scene.atlas){
    texture('atlas',gl.TEXTURE_2D_ARRAY,gl.LINEAR);
    gl.texImage3D(gl.TEXTURE_2D_ARRAY,0,gl.RGBA8,scene.textureSize,scene.textureSize,scene.layers.length+1,0,gl.RGBA,gl.UNSIGNED_BYTE,scene.atlas);
  }
  const pending=new Set();
  const failed=new Set();
  const layers=scene.loadedLayers.slice();
  let lastCount=-1,lastVersion=-1,closed=false,oldW=-1,oldH=-1;
  let commandBuilds=0,commandReuses=0,stateBinds=0;
  function invalidateState(){
    oldW=oldH=-1;
  }
  function bind(w,h){
    oldW=w;oldH=h;stateBinds++;
    gl.viewport(0,0,w,h);gl.enable(gl.DEPTH_TEST);gl.depthFunc(gl.LEQUAL);
    gl.disable(gl.CULL_FACE);gl.disable(gl.BLEND);gl.depthMask(true);
    gl.disable(gl.SCISSOR_TEST);gl.disable(gl.STENCIL_TEST);gl.disable(gl.POLYGON_OFFSET_FILL);
    gl.disable(gl.RASTERIZER_DISCARD);gl.depthRange(0,1);gl.clearDepth(1);
    gl.colorMask(true,true,true,true);
    gl.useProgram(prog);gl.bindVertexArray(vao);
    for(let i=textures.length-1;i>=0;--i){
      gl.activeTexture(gl.TEXTURE0+i);gl.bindSampler(i,null);
      gl.bindTexture(i===textures.length-1&&scene.atlas?gl.TEXTURE_2D_ARRAY:gl.TEXTURE_2D,textures[i]);
    }
    gl.clearColor(.0627451,.09411765,.1254902,1);
  }
  function render(eye,view=scene.view){
    if(closed)throw Error('Renderer disposed');
    const w=gl.drawingBufferWidth,h=gl.drawingBufferHeight;
    const frame=plan(eye,h,view);
    const reset=!options.owned||oldW!==w||oldH!==h;
    if(reset)bind(w,h);
    const rebuild=lastVersion!==frame.version;
    if(reset||rebuild)gl.uniformMatrix4fv(vp,false,frame.vp);
    gl.clear(gl.COLOR_BUFFER_BIT|gl.DEPTH_BUFFER_BIT);
    let count=lastCount,dirty=false;
    if(rebuild){
      memory.select?.(frame);
      lastVersion=frame.version;
      if(changed(frame,scene.revision,memory.stats.generation)){
        commandBuilds++;
        count=0;
        for(let j=0;j<frame.visible;j++){
          const i=frame.order[j],id=frame.levels[i];
          if(!scene.pages[id])continue;
          const slot=pages[id],layer=scene.draws[i].layer;
          if(!slot.uploaded)upload(id);
          if(layer&&!layers[layer]&&scene.loadedLayers[layer]){
            const size=scene.textureSize;
            gl.activeTexture(gl.TEXTURE0+textures.length-1);
            gl.texSubImage3D(gl.TEXTURE_2D_ARRAY,0,0,0,layer,size,size,1,gl.RGBA,gl.UNSIGNED_BYTE,
              scene.atlas,layer*size*size*4);
            layers[layer]=1;
          }
          if(ids[count]!==i){ids[count]=i;dirty=true;}
          offsets[count]=slot.first*Index.BYTES_PER_ELEMENT;counts[count++]=slot.count;
        }
        dirty=dirty||lastCount!==count;
        lastCount=count;
      }else commandReuses++;
    }
    if(count&&(mode==='multi'||mode==='compact')){
      if(dirty&&width)gl.uniform4iv(drawIds,ids);
      else if(dirty&&mode==='compact')gl.uniform1iv(drawIds,ids);
      else if(dirty){
        gl.activeTexture(gl.TEXTURE1);
        gl.texSubImage2D(gl.TEXTURE_2D,0,0,0,side,side,gl.RED_INTEGER,gl.UNSIGNED_INT,ids);
      }
      if(policy.instanced)gl.drawElementsInstanced(gl.TRIANGLES,counts[0],indexType,offsets[0],count);
      else ext.multiDrawElementsWEBGL(gl.TRIANGLES,counts,0,indexType,offsets,0,count);
    }else for(let i=0;i<count;i++){
      if(drawId)gl.uniform1i(drawId,ids[i]);
      gl.drawElements(gl.TRIANGLES,counts[i],indexType,offsets[i]);
    }
    // Do not block drawing on network requests. Keep coarse geometry in place
    // on failure. Only upload a completed page when it is actually selected.
    if(options.stream!==false&&pending.size<2){
      function request(id){
        if(pending.size>=2||pending.has(id)||failed.has(id))return;
        pending.add(id);
        const task=id<0?scene.layer(-id):scene.ensure(id);
        task.catch(e=>{failed.add(id);if(!closed)options.onError?.(e);})
          .finally(()=>{pending.delete(id);if(!closed)options.invalidate?.();});
      }
      // Newly visible base geometry and albedos preempt optional detail.
      for(let i=0;i<n&&pending.size<2;i++){
        const id=frame.levels[i],layer=scene.draws[i].layer;
        if(id<0)continue;
        if(!scene.pages[id&~1])request(id&~1);
        if(layer&&!scene.loadedLayers[layer])request(-layer);
      }
      while(pending.size<2){
        let best=-1;
        for(let j=0;j<frame.wanted.length;j++){
          const id=2*j+1;
          if(frame.wanted[j]>0&&!scene.pages[id]&&pages[id].enabled!==false&&
            !pending.has(id)&&!failed.has(id)&&(best<0||frame.wanted[j]>frame.wanted[best]))best=j;
        }
        if(best<0)break;
        request(2*best+1);
      }
    }
    return frame;
  }
  function setTransforms(matrices){
    if(closed)throw Error('Renderer disposed');
    if(matrices.length!==n||matrices.some(m=>m.length!==16||!m.every(Number.isFinite)))throw Error('Invalid animation frame');
    for(let i=0;i<n;i++)scene.draws[i].matrix=matrices[i];
    plan=renderPlanner(gl,scene,options);lastVersion=-1;
    gl.activeTexture(gl.TEXTURE0);gl.bindTexture(gl.TEXTURE_2D,textures[0]);
    gl.texSubImage2D(gl.TEXTURE_2D,0,0,0,9,n,gl.RGBA,gl.FLOAT,drawTable(scene));
  }
  return {render,setTransforms,invalidateState,retry(){failed.clear();},dispose(){if(!closed)dispose();closed=true;},get stats(){return {...memory.stats,...policy,weldedPages,gpuBytes,totalGpuBytes:gpuBytes+memory.stats.tableBytes+memory.stats.atlasBytes,uploaded,mode,packedIds:width,commandBuilds,commandReuses,stateBinds,pending:pending.size,failed:failed.size};}};
}
