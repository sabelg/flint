// Depth-tested anisotropic surface Gaussians. One VAO and one draw per visible layer.
// The caller provides a framebuffer with mesh depth and source-over blending enabled.
class FlintGaussianPass{
  constructor(gl,bytes,makeProgram){
    const data=new DataView(bytes.buffer,bytes.byteOffset,bytes.byteLength);
    if(bytes.byteLength<12||data.getUint32(0,true)!==0x32534746||data.getUint32(4,true)!==1||
       data.getUint32(8,true)!==bytes.byteLength-12||(bytes.byteLength-12)%72)throw Error('Gaussian layer format');
    const n=(bytes.byteLength-12)/72;
    this.gl=gl;this.n=n;
    this.src=new Float32Array(bytes.buffer,bytes.byteOffset+12,n*18);
    this.depth=new Float32Array(n);this.order=new Uint32Array(n);this.output=new Float32Array(n*13);
    this.min=[Infinity,Infinity,Infinity];this.max=[-Infinity,-Infinity,-Infinity];
    for(let k=0;k<this.src.length;k+=18)for(let j=0;j<3;j++){
      const a=this.src[k+j],b=a+this.src[k+j+13],pad=3*(Math.abs(this.src[k+3+j])+Math.abs(this.src[k+6+j]));
      this.min[j]=Math.min(this.min[j],a-pad,b-pad);this.max[j]=Math.max(this.max[j],a+pad,b+pad);
    }
    this.center=this.min.map((x,i)=>(x+this.max[i])*.5);
    this.r=Math.hypot(...this.center.map((v,i)=>this.max[i]-v));
    this.program=makeProgram(`#version 300 es
precision highp float;
layout(location=0) in vec3 center;
layout(location=1) in vec3 a;
layout(location=2) in vec3 b;
layout(location=3) in vec4 color;
uniform vec3 eye,rightV,upV,forwardV;
uniform vec2 lens,pixelOffset;
uniform float nearZ,farZ;
out vec4 pigment;
out vec2 uv;
void main(){
  uv=vec2((gl_VertexID&1)==0?-3.:3.,(gl_VertexID&2)==0?-3.:3.);
  vec3 d=center+a*uv.x+b*uv.y-eye;
  float z=dot(d,forwardV);
  gl_Position=vec4(dot(d,rightV)/lens.x,dot(d,upV)/lens.y,
    ((farZ+nearZ)*z-2.*farZ*nearZ)/(farZ-nearZ),z);
  gl_Position.xy+=pixelOffset*z;
  pigment=color;
}`,`#version 300 es
precision highp float;
in vec4 pigment;
in vec2 uv;
out vec4 rgba;
void main(){
 float r=dot(uv,uv);
 if(r>9.)discard;
 rgba=vec4(pigment.rgb,pigment.a*exp(-.5*r));
}`,'gaussian');
    this.vao=gl.createVertexArray();gl.bindVertexArray(this.vao);
    this.buffer=gl.createBuffer();gl.bindBuffer(gl.ARRAY_BUFFER,this.buffer);
    gl.bufferData(gl.ARRAY_BUFFER,this.output.byteLength,gl.STREAM_DRAW);
    for(let i=0;i<4;i++){
      gl.vertexAttribPointer(i,i===3?4:3,gl.FLOAT,false,52,i*12);
      gl.enableVertexAttribArray(i);gl.vertexAttribDivisor(i,1);
    }
    gl.bindVertexArray(null);
    this.lastCount=0;
  }
  draw(eye,dir,hw,hh,time,light,setup){
    this.lastCount=0;
    const x=this.center[0]-eye[0],y=this.center[1]-eye[1],z=this.center[2]-eye[2];
    const d=Math.hypot(x,y,z),ax=x*dir[0]+y*dir[1]+z*dir[2];
    if(!this.n||ax+this.r*2<d/Math.sqrt(1+hw*hw+hh*hh))return;
    const data=this.src,gl=this.gl,out=this.output,order=this.order,depth=this.depth;
    let count=0;
    for(let i=0,k=0;i<this.n;i++,k+=18){
      const t=data[k+17]+time*data[k+16],f=t-Math.floor(t);
      const u=data[k]+f*data[k+13],v=data[k+1]+f*f*data[k+14],w=data[k+2]+f*data[k+15];
      const distance=(u-eye[0])*dir[0]+(v-eye[1])*dir[1]+(w-eye[2])*dir[2];
      if(distance<=0)continue;
      depth[i]=distance;order[count++]=i;
    }
    if(!count)return;
    order.subarray(0,count).sort((a,b)=>depth[b]-depth[a]);
    for(let j=0;j<count;j++){
      const k=order[j]*18,o=j*13;
      const t=data[k+17]+time*data[k+16],f=t-Math.floor(t);
      out[o]=data[k]+f*data[k+13];out[o+1]=data[k+1]+f*f*data[k+14];out[o+2]=data[k+2]+f*data[k+15];
      for(let r=3;r<9;r++)out[o+r]=data[k+r];
      for(let r=9;r<12;r++)out[o+r]=data[k+r]*light;
      out[o+12]=data[k+12];
    }
    setup(this.program);
    gl.bindVertexArray(this.vao);gl.bindBuffer(gl.ARRAY_BUFFER,this.buffer);
    gl.bufferSubData(gl.ARRAY_BUFFER,0,out,0,count*13);
    gl.drawArraysInstanced(gl.TRIANGLE_STRIP,0,4,count);
    gl.bindVertexArray(null);this.lastCount=count;
  }
}
