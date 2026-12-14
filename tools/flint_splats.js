// Browser extension for a degree-zero 3DGS layer synchronized to Flint's
// public orbit/look camera. Compact little-endian .splat records use WXYZ quaternions.
(() => {
  const vertex = `#version 300 es
    precision highp float;
    precision highp int;
    layout(location=0) in vec2 corner;
    layout(location=1) in uint id;
    uniform highp sampler2D properties;
    uniform highp sampler2D harmonics;
    uniform bool directional;
    uniform int width;
    uniform vec2 clipping;
    vec3 harmonic(int coefficient) {
      int t=int(id)*4+coefficient;
      return texelFetch(harmonics,ivec2(t%width,t/width),0).rgb;
    }
    uniform vec3 eye, right, up, forward;
    uniform vec2 viewport;
    uniform vec2 focal, principalOffset;
    out vec2 offset;
    out vec4 color;
    vec4 readProperty(int n) {
      int t = int(id)*4+n;
      return texelFetch(properties, ivec2(t%width,t/width),0);
    }
    void main() {
      vec3 delta = readProperty(0).xyz - eye;
      vec3 p = vec3(dot(delta,right),dot(delta,up),dot(delta,forward));
      if (p.z < (clipping.x>0.?clipping.x:.03)) {
        gl_Position=vec4(2.,2.,0.,1.);
        color=vec4(0.); offset=vec2(0.); return;
      }
      vec4 a=readProperty(1), b=readProperty(2);
      mat3 cov = mat3(a.x,a.y,a.z, a.y,a.w,b.x, a.z,b.x,b.y);
      // Limit the perspective derivative outside the padded frustum. Otherwise
      // a near-plane splat far off screen can cover the entire image.
      vec2 slope=clamp(p.xy/p.z,(-0.65*viewport-principalOffset)/focal,
                                (0.65*viewport-principalOffset)/focal);
      vec3 jx=focal.x/p.z*(right-slope.x*forward);
      vec3 jy=focal.y/p.z*(up-slope.y*forward);
      float xx=dot(jx,cov*jx)+.3, yy=dot(jy,cov*jy)+.3, xy=dot(jx,cov*jy);
      float mid=(xx+yy)*.5;
      float d=length(vec2((xx-yy)*.5,xy));
      vec2 principal=abs(xy)>1e-7 ? normalize(vec2(xy,mid+d-xx)) :
        (xx>=yy ? vec2(1.,0.) : vec2(0.,1.));
      vec2 major=principal*sqrt(max(.01,mid+d));
      vec2 minor=vec2(-principal.y,principal.x)*sqrt(max(.01,mid-d));
      color=readProperty(3);
      if (directional) {
        vec3 dir=normalize(delta);
        color.rgb=clamp(harmonic(0)+0.488602512*(-dir.y*harmonic(1)+dir.z*harmonic(2)-dir.x*harmonic(3)),0.,1.);
      }
      float radius=sqrt(max(0.,2.*log(max(1.,255.*color.a))));
      offset=corner*min(3.33,radius);
      vec2 pixel=principalOffset+focal*p.xy/p.z+major*offset.x+minor*offset.y;
      float z=clipping.y>clipping.x?(clipping.y+clipping.x-2.*clipping.y*clipping.x/p.z)/(clipping.y-clipping.x):0.;
      gl_Position=vec4(2.*pixel/viewport,z,1.);
    }`;
  const fragment = `#version 300 es
    precision highp float;
    in vec2 offset;
    in vec4 color;
    out vec4 outColor;
    void main() {
      float a=min(.99,color.a*exp(-.5*dot(offset,offset)));
      if (a<1./255.) discard;
      outColor=vec4(color.rgb,a);
    }`;

  function compile(gl, type, source) {
    const shader=gl.createShader(type);
    gl.shaderSource(shader,source);
    gl.compileShader(shader);
    if (!gl.getShaderParameter(shader,gl.COMPILE_STATUS)) {
      const error=gl.getShaderInfoLog(shader);
      gl.deleteShader(shader);
      throw Error('Shader de gaussianas: '+error);
    }
    return shader;
  }

  function unpack(buffer, center, scale, maxWidth) {
    if (!buffer.byteLength || buffer.byteLength%32) throw Error('Archivo .splat incompleto');
    const count=buffer.byteLength/32, width=Math.min(maxWidth,count*4);
    const height=Math.ceil(count*4/width);
    if (height>maxWidth) throw Error('El recurso supera la capacidad de textura');
    const properties=new Float32Array(width*height*4), positions=new Float32Array(count*3);
    const floats=new Float32Array(buffer), bytes=new Uint8Array(buffer);
    for (let i=0; i<count; i++) {
      const p=i*8, v=i*16, b=i*32;
      for (let k=0;k<3;k++) {
        const x=(floats[p+k]-center[k])*scale;
        if (!Number.isFinite(x)) throw Error('Posición de gaussiana inválida');
        properties[v+k]=positions[3*i+k]=x;
      }
      let w=bytes[b+28]-128,x=bytes[b+29]-128,y=bytes[b+30]-128,z=bytes[b+31]-128;
      const q=Math.hypot(w,x,y,z);
      if (!q) throw Error('Orientación de gaussiana inválida');
      w/=q;x/=q;y/=q;z/=q;
      // Columns of the local-to-world rotation, scaled by each principal radius.
      const ax=floats[p+3]*scale,ay=floats[p+4]*scale,az=floats[p+5]*scale;
      const ux=(1-2*(y*y+z*z))*ax,uy=2*(x*y+w*z)*ax,uz=2*(x*z-w*y)*ax;
      const vx=2*(x*y-w*z)*ay,vy=(1-2*(x*x+z*z))*ay,vz=2*(y*z+w*x)*ay;
      const wx=2*(x*z+w*y)*az,wy=2*(y*z-w*x)*az,wz=(1-2*(x*x+y*y))*az;
      properties[v+4]=ux*ux+vx*vx+wx*wx;
      properties[v+5]=ux*uy+vx*vy+wx*wy;
      properties[v+6]=ux*uz+vx*vz+wx*wz;
      properties[v+7]=uy*uy+vy*vy+wy*wy;
      properties[v+8]=uy*uz+vy*vz+wy*wz;
      properties[v+9]=uz*uz+vz*vz+wz*wz;
      for(let k=0;k<4;k++) properties[v+12+k]=bytes[b+24+k]/255;
    }
    return {properties,positions,width,height,count};
  }

  // Apply an absolute bind-to-world affine transform (column-major, in display units).
  // Packing the full symmetric covariance also preserves shear and nonuniform scale.
  function poseRange(bind, properties, positions, first, count, matrix) {
    if (!Number.isInteger(first) || !Number.isInteger(count) || first<0 || count<1 ||
        first+count>positions.length/3 || matrix?.length!==16 || !Array.from(matrix).every(Number.isFinite) ||
        matrix[3]!==0 || matrix[7]!==0 || matrix[11]!==0 || matrix[15]!==1)
      throw new RangeError("Invalid Gaussian component or affine matrix");
    const pairs=[[0,0],[0,1],[0,2],[1,1],[1,2],[2,2]];
    const index=[[4,5,6],[5,7,8],[6,8,9]];
    for(let i=first;i<first+count;i++) {
      const v=i*16;
      for(let k=0;k<3;k++)
        positions[3*i+k]=properties[v+k]=matrix[12+k]+matrix[k]*bind[v]+matrix[4+k]*bind[v+1]+matrix[8+k]*bind[v+2];
      for(let k=0;k<6;k++) {
        const [r,c]=pairs[k];
        let value=0;
        for(let a=0;a<3;a++) for(let b=0;b<3;b++)
          value+=matrix[a*4+r]*bind[v+index[a][b]]*matrix[b*4+c];
        properties[v+4+k]=value;
      }
    }
  }

  function depthSorter(positions) {
    const count=positions.length/3, order=new Uint32Array(count), depths=new Float32Array(count);
    const bins = new Uint16Array(count), offsets = new Uint32Array(65536);
    return forward => {
      let min=Infinity,max=-Infinity;
      for(let i=0;i<count;i++) {
        const p=i*3,d=positions[p]*forward[0]+positions[p+1]*forward[1]+positions[p+2]*forward[2];
        depths[i]=d;
        min=Math.min(d,min);max=Math.max(d,max);
      }
      const factor=65535/Math.max(1e-6,max-min);
      offsets.fill(0);
      for(let i=0;i<count;i++) {
        const bin=Math.min(65535,Math.max(0,Math.floor((max-depths[i])*factor)));
        bins[i]=bin;offsets[bin]++;
      }
      let start=0;
      for(let i=0;i<offsets.length;i++) {
        const n=offsets[i]; offsets[i]=start; start+=n;
      }
      for(let i=0;i<count;i++) order[offsets[bins[i]]++]=i;
      return order;
    };
  }

  async function attach({canvas,viewer,url,shData,center=[0,0,0],scale=1,fovDegrees=45,handedness=1,signal,onError}) {
    if (!canvas?.parentElement || typeof viewer?.getCameraState!=='function') throw Error('Cámara de Flint no disponible');
    const res=await fetch(url,{signal});
    if (!res.ok) throw Error('Gaussianas HTTP '+res.status);
    const buffer=await res.arrayBuffer();
    if (signal?.aborted) throw new DOMException('Carga cancelada','AbortError');
    const overlay=canvas.ownerDocument.createElement('canvas');
    overlay.setAttribute('aria-hidden','true');
    overlay.className='flint-splat-layer';
    overlay.style.cssText='position:absolute;pointer-events:none;display:block;margin:0;z-index:1;';
    const gl=overlay.getContext('webgl2',{alpha:true,antialias:false,depth:false,powerPreference:'high-performance',premultipliedAlpha:true});
    if (!gl) throw Error('La capa de gaussianas requiere WebGL 2');
    let frame=0,stopped=false;
    const viewWindow=canvas.ownerDocument.defaultView;
    function dispose() {
      if (stopped) return;
      stopped=true;viewWindow.cancelAnimationFrame(frame);
      signal?.removeEventListener('abort',dispose);
      overlay.remove();
      gl.getExtension('WEBGL_lose_context')?.loseContext();
    }
    try {
      const {width,height,count,properties,positions}=unpack(buffer,center,scale,gl.getParameter(gl.MAX_TEXTURE_SIZE));
      let bindProperties;
      const program=gl.createProgram();
      const vs=compile(gl,gl.VERTEX_SHADER,vertex),fs=compile(gl,gl.FRAGMENT_SHADER,fragment);
      gl.attachShader(program,vs);gl.attachShader(program,fs);gl.linkProgram(program);
      gl.deleteShader(vs);gl.deleteShader(fs);
      if (!gl.getProgramParameter(program,gl.LINK_STATUS)) throw Error(gl.getProgramInfoLog(program));
      gl.useProgram(program);
      const tex=gl.createTexture();gl.bindTexture(gl.TEXTURE_2D,tex);
      gl.texParameteri(gl.TEXTURE_2D,gl.TEXTURE_MIN_FILTER,gl.NEAREST);
      gl.texParameteri(gl.TEXTURE_2D,gl.TEXTURE_MAG_FILTER,gl.NEAREST);
      gl.texImage2D(gl.TEXTURE_2D,0,gl.RGBA32F,width,height,0,gl.RGBA,gl.FLOAT,properties);
      if (shData) {
        if (shData.byteLength !== count*32) throw Error('Invalid SH1 sidecar length');
        const padded=new Uint16Array(width*height*4);
        padded.set(new Uint16Array(shData));
        gl.activeTexture(gl.TEXTURE1);
        gl.bindTexture(gl.TEXTURE_2D,gl.createTexture());
        gl.texParameteri(gl.TEXTURE_2D,gl.TEXTURE_MIN_FILTER,gl.NEAREST);
        gl.texParameteri(gl.TEXTURE_2D,gl.TEXTURE_MAG_FILTER,gl.NEAREST);
        gl.texImage2D(gl.TEXTURE_2D,0,gl.RGBA16F,width,height,0,gl.RGBA,gl.HALF_FLOAT,padded);
        gl.uniform1i(gl.getUniformLocation(program,'harmonics'),1);
        gl.uniform1i(gl.getUniformLocation(program,'directional'),1);
        gl.activeTexture(gl.TEXTURE0);
      }
      const corners=gl.createBuffer();gl.bindBuffer(gl.ARRAY_BUFFER,corners);
      gl.bufferData(gl.ARRAY_BUFFER,new Float32Array([-1,-1,1,-1,-1,1,1,1]),gl.STATIC_DRAW);
      gl.enableVertexAttribArray(0);gl.vertexAttribPointer(0,2,gl.FLOAT,false,0,0);
      const indices=gl.createBuffer();gl.bindBuffer(gl.ARRAY_BUFFER,indices);
      gl.bufferData(gl.ARRAY_BUFFER,count*4,gl.DYNAMIC_DRAW);gl.enableVertexAttribArray(1);
      gl.vertexAttribIPointer(1,1,gl.UNSIGNED_INT,0,0);gl.vertexAttribDivisor(1,1);
      gl.enable(gl.BLEND);gl.blendFuncSeparate(gl.SRC_ALPHA,gl.ONE_MINUS_SRC_ALPHA,gl.ONE,gl.ONE_MINUS_SRC_ALPHA);
      const loc={};
      for (const key of ['width','eye','forward','right','up','focal','viewport','principalOffset']) loc[key]=gl.getUniformLocation(program,key);
      gl.uniform1i(loc.width,width);
      canvas.insertAdjacentElement('afterend',overlay);
      const sort=depthSorter(positions);
      let last='',lastRot='',draws=0;
      // Calibrated replay also supports real camera roll and off-center principal points.
      function drawCalibrated({eye,right,up,forward,fx,fy,cx,cy,width,height}) {
        if (stopped) return;
        if(overlay.width!==width) overlay.width=width;
        if(overlay.height!==height) overlay.height=height;
        gl.viewport(0,0,width,height);
        const rot=forward.join(',');
        if (rot!==lastRot) {gl.bufferSubData(gl.ARRAY_BUFFER,0,sort(forward));lastRot=rot;}
        gl.uniform3fv(loc.eye,eye);gl.uniform3fv(loc.forward,forward);
        gl.uniform3fv(loc.right,right);gl.uniform3fv(loc.up,up);
        gl.uniform2f(loc.focal,fx,fy);
        gl.uniform2f(loc.principalOffset,cx-width*.5,height*.5-cy);
        gl.uniform2f(loc.viewport,width,height);
        gl.clear(gl.COLOR_BUFFER_BIT);gl.drawArraysInstanced(gl.TRIANGLE_STRIP,0,4,count);
        draws++;
      }
      function draw() {
        if (stopped) return;
        const state=viewer.getCameraState();
        if (!state) return;
        const rect=canvas.getBoundingClientRect();
        if (!rect.width || !rect.height) return;
        const width=canvas.width,height=canvas.height;
        const key=[width,height,rect.width,rect.height,canvas.offsetLeft,canvas.offsetTop,state.yaw,state.pitch,state.distance,state.zoom,...state.target,...(state.eye || []),...(state.up || []),...(state.right || []),...(state.forward || [])].join(',');
        if (last===key) return;
        last=key;
        overlay.style.left=canvas.offsetLeft+'px';overlay.style.top=canvas.offsetTop+'px';
        overlay.style.width=rect.width+'px';overlay.style.height=rect.height+'px';
        const sy=Math.sin(state.yaw),cy=Math.cos(state.yaw),sp=Math.sin(state.pitch),cp=Math.cos(state.pitch);
        const forward=state.forward || [-sy*cp,-sp,-cy*cp];
        const eye=state.eye || state.target.map((x,k)=>x-state.distance*forward[k]);
        const f=height/(2*Math.tan(fovDegrees*Math.PI/360)*(state.zoom||1));
        drawCalibrated({eye,forward,right:state.right || [handedness*cy,0,-handedness*sy],up:state.up || [-sy*sp,cp,-cy*sp],
                        fx:f,fy:f,cx:width*.5,cy:height*.5,width,height});
      }
      function loop() {
        if (stopped) return;
        try {draw();frame=viewWindow.requestAnimationFrame(loop);}
        catch(e) {dispose();if(onError) onError(e);else console.error(e);}
      }
      overlay.addEventListener('webglcontextlost',e=>{
        e.preventDefault();
        if(!stopped) {dispose();onError?.(Error('Se perdió el contexto de gaussianas'));}
      });
      signal?.addEventListener('abort',dispose,{once:true});
      draw();
      const error=gl.getError();
      if (error!==gl.NO_ERROR) throw Error('WebGL 2 al cargar gaussianas: '+error);
      frame=viewWindow.requestAnimationFrame(loop);
      return {count,bytes:buffer.byteLength,canvas:overlay,draw,drawCalibrated,dispose,
              setComponentTransform(first, length, matrix) {
                if (stopped) throw Error("Disposed Gaussian layer");
                bindProperties ||= properties.slice();
                poseRange(bindProperties,properties,positions,first,length,matrix);
                gl.bindTexture(gl.TEXTURE_2D,tex);
                gl.texSubImage2D(gl.TEXTURE_2D,0,0,0,width,height,gl.RGBA,gl.FLOAT,properties);
                last=lastRot='';
                draw();
              },
              get draws(){return draws;},
              backend:'WebGL 2 / Flint camera'};
    } catch(error) {dispose();throw error;}
  }
  // Render after opaque meshes in the same depth buffer. Three owns the GL state.
  function shared(T,buffer,maxTextureSize) {
    const {properties,positions,width,height,count}=unpack(buffer,[0,0,0],1,maxTextureSize);
    const tex=new T.DataTexture(properties,width,height,T.RGBAFormat,T.FloatType);
    tex.needsUpdate=true;
    const geometry=new T.InstancedBufferGeometry();
    geometry.setAttribute('corner',new T.Float32BufferAttribute([-1,-1,1,-1,-1,1,1,1],2));
    geometry.setIndex([0,1,2,2,1,3]);
    const ids=new T.InstancedBufferAttribute(new Uint32Array(count),1);
    ids.gpuType=T.IntType;
    geometry.setAttribute('id',ids);geometry.instanceCount=count;
    const uniforms={properties:{value:tex},harmonics:{value:tex},directional:{value:false},width:{value:width}};
    for(const n of ['clipping','focal','principalOffset','viewport'])uniforms[n]={value:new T.Vector2()};
    for(const n of ['eye','forward','right','up'])uniforms[n]={value:new T.Vector3()};
    const material=new T.RawShaderMaterial({glslVersion:T.GLSL3,
      vertexShader:vertex.replace('#version 300 es',''),fragmentShader:fragment.replace('#version 300 es',''),
      uniforms,transparent:true,depthTest:true,depthWrite:false,side:T.DoubleSide});
    material.forceSinglePass=true;
    const mesh=new T.Mesh(geometry,material);mesh.frustumCulled=false;mesh.renderOrder=10;
    const sort=depthSorter(positions);let last='',bind;
    function update(camera,canvas) {
      camera.updateMatrixWorld();
      camera.getWorldDirection(uniforms.forward.value);
      uniforms.eye.value.copy(camera.position);
      uniforms.right.value.setFromMatrixColumn(camera.matrixWorld,0);
      uniforms.up.value.setFromMatrixColumn(camera.matrixWorld,1);
      uniforms.viewport.value.set(canvas.width,canvas.height);
      const focal=canvas.height/(2*Math.tan(camera.fov*Math.PI/360))*camera.zoom;
      uniforms.focal.value.set(focal,focal);uniforms.clipping.value.set(camera.near,camera.far);
      const direction=uniforms.forward.value.toArray(),key=direction.join(',');
      if(key!==last){ids.array.set(sort(direction));ids.needsUpdate=true;last=key;}
    }
    return {mesh,update,setComponentTransform(first,length,matrix){
      bind ||= properties.slice();
      poseRange(bind,properties,positions,first,length,matrix);tex.needsUpdate=true;last='';
    },dispose(){geometry.dispose();material.dispose();tex.dispose();}};
  }
  if (typeof module !== "undefined" && module.exports) module.exports = {poseRange};
  else window.FlintSplats=Object.freeze({attach,shared});
})();
