// Uses Flint's GLB parser and joint evaluator. Shared primitives are drawn in instances.
(async()=>{
  const canvas=document.querySelector("canvas"),get=id=>document.getElementById(id);
  const gl=canvas.getContext("webgl2",{antialias:true});
  if(!gl)throw Error("WebGL 2 is required to inspect the district.");
  const embedded=JSON.parse(get("embedded")?.textContent||"null");
  const bytes=url=>Uint8Array.from(atob(embedded[url]),c=>c.charCodeAt(0));
  async function fetchOK(url){if(embedded)return new Response(bytes(url));const r=await fetch(url);if(!r.ok)throw Error("Could not open "+url);return r;}
  const city=await (await fetchOK("district.json")).json(), sites=city.buildings;
  for(let i=0;i<sites.length;i++)get("site").add(new Option(sites[i].name,String(i)));
  get("credit").textContent=city.attribution;
  const vertex=`#version 300 es
  layout(location=0) in vec3 p; layout(location=1) in vec3 n; layout(location=2) in mat4 model;
  layout(location=6) in vec3 tint;uniform vec3 eye,right,up,forward;uniform vec2 lens;uniform vec2 depth;
  out vec3 color;void main(){vec3 v=(model*vec4(p,1.)).xyz-eye;float d=dot(v,forward);
  gl_Position=vec4(dot(v,right)*lens.x,dot(v,up)*lens.y,d*depth.x+depth.y,d);
  vec3 normal=normalize(transpose(inverse(mat3(model)))*n);color=tint*(.65+.35*max(0.,dot(normal,vec3(.4,.85,.33))));}`;
  const frag=`#version 300 es
  precision mediump float;in vec3 color;out vec4 o;void main(){o=vec4(color,1.);}`;
  const program=gl.createProgram();
  for(const [type,src] of [[gl.VERTEX_SHADER,vertex],[gl.FRAGMENT_SHADER,frag]]){
    const shader=gl.createShader(type);gl.shaderSource(shader,src);gl.compileShader(shader);
    if(!gl.getShaderParameter(shader,gl.COMPILE_STATUS))throw Error(gl.getShaderInfoLog(shader));
    gl.attachShader(program,shader);gl.deleteShader(shader);
  }
  gl.linkProgram(program);if(!gl.getProgramParameter(program,gl.LINK_STATUS))throw Error(gl.getProgramInfoLog(program));
  gl.useProgram(program);gl.enable(gl.DEPTH_TEST);
  const uniforms=Object.fromEntries(["eye","right","up","forward","lens","depth"].map(n=>[n,gl.getUniformLocation(program,n)]));
  let yaw=.72,pitch=.42,radius=30,target=[0,0,0],models=[],revision=0,scheduled=false;
  function frame(){
    scheduled=false;const w=Math.max(1,canvas.clientWidth),h=Math.max(1,canvas.clientHeight),dpr=Math.min(2,devicePixelRatio);
    if(canvas.width!==Math.round(w*dpr)||canvas.height!==Math.round(h*dpr)){canvas.width=Math.round(w*dpr);canvas.height=Math.round(h*dpr);}gl.viewport(0,0,canvas.width,canvas.height);
    gl.clearColor(.75,.80,.80,1);gl.clear(gl.COLOR_BUFFER_BIT|gl.DEPTH_BUFFER_BIT);
    const sy=Math.sin(yaw),cy=Math.cos(yaw),sp=Math.sin(pitch),cp=Math.cos(pitch);
    gl.uniform3f(uniforms.eye,target[0]+radius*sy*cp,target[1]+radius*sp,target[2]+radius*cy*cp);
    gl.uniform3f(uniforms.right,cy,0,-sy);gl.uniform3f(uniforms.up,-sy*sp,cp,-cy*sp);
    gl.uniform3f(uniforms.forward,-sy*cp,-sp,-cy*cp);gl.uniform2f(uniforms.lens,2*h/w,2);
    const near=Math.max(.03,radius/1000),far=radius*5+1000;
    gl.uniform2f(uniforms.depth,(far+near)/(far-near),-2*far*near/(far-near));
    for(const m of models)for(const g of m.groups){
      gl.bindVertexArray(g.vao);gl.drawElementsInstanced(gl.TRIANGLES,g.count,gl.UNSIGNED_INT,0,g.nodes.length);
    }
  }
  function redraw(){if(!scheduled){scheduled=true;requestAnimationFrame(frame);}}
  function hash(name){let h=2166136261;for(const c of name)h=Math.imul(h^c.charCodeAt(0),16777619);
    return [0,8,16].map(s=>.26+.62*((h>>>s)&255)/255);}
  function update(m){
    const {graph,asset}=m,pose=graph.pose(graph.clips[0],Number(get("pose").value)/100);
    for(const g of m.groups){
      const rows=new Float32Array(g.nodes.length*19);
      g.nodes.forEach((i,k)=>{
        const name=asset.doc.nodes[i].name.replace(/\/shape$/,""),kind=m.kinds[name]||name.split("_")[0];
        const colors=[g.tint,[.82,.81,.77],hash(kind),hash(m.label+"/"+name)];
        rows.set(pose.world[i],19*k);rows.set(colors[get("mode").selectedIndex],19*k+16);
      });
      gl.bindBuffer(gl.ARRAY_BUFFER,g.instances);gl.bufferData(gl.ARRAY_BUFFER,rows,gl.DYNAMIC_DRAW);
    }
  }
  function upload(asset,label,kinds){
    const graph=flintModelGraph(asset),groups=[],buffers=[];
    function buffer(target,data){
      const b=gl.createBuffer();buffers.push(b);gl.bindBuffer(target,b);
      if(data)gl.bufferData(target,data,gl.STATIC_DRAW);return b;
    }
    const byMesh=new Map();
    for(const i of graph.order){const idx=asset.doc.nodes[i].mesh;if(idx===undefined)continue;
      if(!byMesh.has(idx))byMesh.set(idx,[]);byMesh.get(idx).push(i);}
    for(const [index,nodes] of byMesh)for(const primitive of asset.doc.meshes[index].primitives){
      const vao=gl.createVertexArray();gl.bindVertexArray(vao);
      for(const [k,key] of ["POSITION","NORMAL"].entries()){
        buffer(gl.ARRAY_BUFFER,new Float32Array(asset.data(primitive.attributes[key],"VEC3")));
        gl.enableVertexAttribArray(k);gl.vertexAttribPointer(k,3,gl.FLOAT,false,0,0);
      }
      const indices=new Uint32Array(asset.data(primitive.indices,"SCALAR"));buffer(gl.ELEMENT_ARRAY_BUFFER,indices);
      const instances=buffer(gl.ARRAY_BUFFER,null);
      for(let j=0;j<5;j++){gl.enableVertexAttribArray(2+j);gl.vertexAttribPointer(2+j,j===4?3:4,gl.FLOAT,false,76,j*16);gl.vertexAttribDivisor(2+j,1);}
      const tint=asset.doc.materials[primitive.material].pbrMetallicRoughness.baseColorFactor.slice(0,3);
      groups.push({vao,instances,count:indices.length,nodes,tint});
    }
    return {asset,graph,groups,kinds,label,release(){for(const g of groups)gl.deleteVertexArray(g.vao);for(const b of buffers)gl.deleteBuffer(b);}};
  }
  let objects=[];
  function link(text,url){const a=document.createElement("a");if(embedded){const obj=URL.createObjectURL(new Blob([bytes(url)]));objects.push(obj);a.href=obj;a.download=url.split("/").pop();}
    else a.href=url;a.textContent=text;get("links").append(a);}
  async function open(){
    const id=++revision,selected=get("site").value,entries=selected===""?sites:[sites[Number(selected)]];
    for(const m of models)m.release();models=[];get("links").replaceChildren();objects.forEach(URL.revokeObjectURL);objects=[];get("status").textContent="Loading geometry…";
    const b=entries.reduce((a,{bounds:v})=>[Math.min(a[0],v[0]),Math.min(a[1],v[1]),Math.max(a[2],v[2]),Math.max(a[3],v[3]),Math.max(a[4],v[4])],[Infinity,Infinity,-Infinity,-Infinity,0]);
    target=[(b[0]+b[2])/2,b[4]/2,(b[1]+b[3])/2];radius=Math.max(2,b[2]-b[0],b[3]-b[1],b[4])*1.85*Math.max(1,canvas.clientHeight/canvas.clientWidth);
    const urls=city.overview&&selected===""?[[city.overview,null]]:entries.map(e=>[e.folder+"/building.glb",e]);
    if(city.context&&selected==="")urls.unshift([city.context,null]);
    for(const [url,e] of urls){
      const asset=parseFlintGLB(await (await fetchOK(url)).arrayBuffer());
      const kinds=e?await (await fetchOK(e.folder+"/classes.json")).json():{};
      if(id!==revision)return;const m=upload(asset,e?.id||"streets",kinds);models.push(m);update(m);redraw();
    }
    get("status").textContent=entries.length+" building"+(entries.length===1?"":"s")+" · "+entries.reduce((n,e)=>n+e.checks.moving_parts,0)+" moving parts";
    if(selected!==""){const f=entries[0].folder;
      for(const [t,path] of [["Building program","recipe.json"],["Reference review","review-0.png"],["Verification","review.json"],["Editable GLB","building.glb"],["Robot package with collision meshes","building.urdf.zip"]])link(t,f+"/"+path);
      const report=await (await fetchOK(f+"/review.json")).json();
      if(id!==revision)return;
      for(const v of report.views.slice(1))link("Matched reference view",f+"/"+v.image);
    }
    canvas.dataset.ready="yes";
  }
  const fail=e=>{get("status").textContent=e.message;canvas.dataset.ready="error";};
  get("site").onchange=()=>{canvas.dataset.ready="loading";open().catch(fail);};
  get("pose").oninput=get("mode").onchange=()=>{models.forEach(update);redraw();};
  let drag=null;
  canvas.onpointerdown=e=>{canvas.setPointerCapture(e.pointerId);drag=[e.clientX,e.clientY];};
  canvas.onpointermove=e=>{if(!drag)return;yaw-=(e.clientX-drag[0])*.008;pitch=Math.max(-.2,Math.min(1.52,pitch+(e.clientY-drag[1])*.008));drag=[e.clientX,e.clientY];redraw();};
  canvas.onpointerup=canvas.onpointercancel=()=>{drag=null;};
  canvas.onwheel=e=>{e.preventDefault();radius=Math.max(.4,Math.min(50000,radius*Math.exp(Math.sign(e.deltaY)*.12)));redraw();};
  new ResizeObserver(redraw).observe(canvas);await open();
})().catch(e=>{document.getElementById("status").textContent=e.message;document.querySelector("canvas").dataset.ready="error";});
