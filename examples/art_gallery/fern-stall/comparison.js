// Reference images are captured at 1024 × 720 with the saved perspective camera.
export function setupComparison(project,viewer,frame){
  const get=id=>document.getElementById(id), wrap=get("viewport"),scene=wrap.parentElement;
  const overlay=get("overlay"),marks=get("coverageMap"),photos=new Map();
  const refs={source:project.reference,aisle:project.reference.aisle};
  let enabled=false,unseen=null,tick=0,lastView="";
  const current=()=>refs[get("camera").value];
  function fit(){
    if(!enabled)return;
    const w=Math.min(scene.clientWidth,scene.clientHeight*1024/720),h=w*720/1024;
    Object.assign(wrap.style,{width:w+"px",height:h+"px",left:(scene.clientWidth-w)/2+"px",top:(scene.clientHeight-h)/2+"px"});
  }
  new ResizeObserver(fit).observe(scene);
  function enter(){
    enabled=true;scene.classList.add("reviewing");fit();const ref=current(),url=photos.get(get("camera").value);
    viewer.setView(ref.camera.eye,ref.camera.target);
    overlay.src=url||ref.image;overlay.hidden=false;overlay.style.opacity=get("mix").value/100;
    get("exitCompare").hidden=false;get("steps").hidden=true;
    get("referenceNote").textContent=url?"Overlaying your local image. Camera alignment is manual.":
      "Overlaying the authored "+(get("camera").value==="aisle"?"aisle":"front")+" render. Upload an aligned photo for an independent comparison.";
  }
  function exit(){
    enabled=false;overlay.hidden=true;get("exitCompare").hidden=true;scene.classList.remove("reviewing");
    wrap.removeAttribute("style");lastView="";
  }
  get("compare").onclick=enter;get("exitCompare").onclick=exit;
  get("camera").onchange=enter;get("mix").oninput=()=>{if(!enabled)enter();overlay.style.opacity=get("mix").value/100;};
  get("photo").onchange=async()=>{
    const file=get("photo").files[0];if(!file)return;
    const key=get("camera").value,url=URL.createObjectURL(file),im=new Image();im.src=url;
    try{await im.decode();if(photos.has(key))URL.revokeObjectURL(photos.get(key));photos.set(key,url);enter();}
    catch{URL.revokeObjectURL(url);get("referenceNote").textContent="The browser could not read that image.";}
  };
  function visible(eye,p){
    const d=p.map((v,i)=>v-eye[i]),distance=Math.hypot(...d);
    return distance-viewer.architectureRay(eye,d)<.055;
  }
  function inFrame(camera,p){
    const dir=camera.target.map((v,i)=>v-camera.eye[i]),len=Math.hypot(...dir),f=dir.map(v=>v/len);
    const horizontal=Math.hypot(f[0],f[2]),right=[-f[2]/horizontal,0,f[0]/horizontal];
    const up=[-right[2]*f[1],horizontal,right[0]*f[1]];
    const d=p.map((v,i)=>v-camera.eye[i]),dot=v=>v.reduce((n,k,i)=>n+k*d[i],0);
    const h=dot(f)*Math.tan(camera.verticalFov*Math.PI/360);
    return h>0&&Math.abs(dot(up))<=h&&Math.abs(dot(right))<=h*1024/720;
  }
  function samples(){
    const pts=[];
    function face(base,u,v,cols,rows){
      for(let i=0;i<cols;i++)for(let j=0;j<rows;j++)
        pts.push(base.map((n,k)=>n+u[k]*(i+.5)/cols+v[k]*(j+.5)/rows));
    }
    const cols=project.stalls?6:16, rows=project.stalls?3:6;
    // Sample actual architectural faces, including reverses and undersides.
    for(const s of project.surfaces){
      const [x0,x1]=s.x,[z0,z1]=s.z,dx=x1-x0,dz=z1-z0;
      face([x0,s.y+.005,z0],[dx,0,0],[0,0,dz],cols,rows);
      if((s.kind??s.id)==="floor")continue;
      const low=(s.kind??s.id)==="shelf"?1.87:.91;
      face([x0,low-.005,z0],[dx,0,0],[0,0,dz],cols,Math.min(rows,4));
      for(const z of [z0-.003,z1+.003])face([x0,low,z],[dx,0,0],[0,s.y-low,0],cols,1);
    }
    for(const stall of project.stalls??[{x:0,z:0}])
      for(const z of [-.586,.586])face([stall.x-1.78,.09,stall.z+z],[3.56,0,0],[0,.78,0],cols,Math.min(rows,4));
    return pts.filter(p=>!Object.values(refs).some(ref=>inFrame(ref.camera,p)&&visible(ref.camera.eye,p)));
  }
  function paint(){
    if(!get("coverage").checked){marks.hidden=true;return;}
    const ray=viewer.rayAt(.5,.5);
    // Projection and picking update together on the embedded renderer’s next frame.
    const key=ray && [wrap.clientWidth,wrap.clientHeight,...ray].join(",");
    if(ray&&key!==lastView){
      unseen??=samples();lastView=key;
      marks.hidden=false;marks.width=wrap.clientWidth;marks.height=wrap.clientHeight;
      const ctx=marks.getContext("2d");ctx.fillStyle="#fbc66a";ctx.strokeStyle="#50290c";
      for(const p of unseen){
        const uv=viewer.projectPoint(...p);
        if(!uv||uv.some(v=>v<0||v>1)||!visible(Array.from(ray.slice(0,3)),p))continue;
        const x=uv[0]*marks.width,y=uv[1]*marks.height;
        ctx.fillRect(x-2,y-2,4,4);ctx.strokeRect(x-2,y-2,4,4);
      }
    }
    tick=requestAnimationFrame(paint);
  }
  get("coverage").onchange=()=>{
    cancelAnimationFrame(tick);lastView="";paint();
    get("referenceNote").textContent=get("coverage").checked?
      "Amber dots mark static surface samples hidden or outside both authored camera views. Orbit to inspect the back and undersides.":
      "Both default references are authored renders.";
    if(get("coverage").checked&&enabled)exit();
  };
  return {exit,get active(){return enabled;}};
}
