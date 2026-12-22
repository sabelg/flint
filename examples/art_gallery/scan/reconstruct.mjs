// Orthographic visual hull. Coordinates are normalized to subject height here;
// the exporter receives metres. Each camera faces the subject at mid-height.
export function bounds(mask, w, h) {
  let left=w, right=-1, top=h, bottom=-1, count=0;
  for(let i=0;i<mask.length;i++) if(mask[i]){
    const x=i%w, y=Math.floor(i/w);
    left=Math.min(left,x); right=Math.max(right,x); top=Math.min(top,y); bottom=Math.max(bottom,y); count++;
  }
  return {left,right,top,bottom,count};
}

export function foreground(rgba,w,h,tolerance=null) {
  const n=w*h, mask=new Uint8Array(n);
  if([0,w-1,n-w,n-1].filter(i=>rgba[4*i+3]<40).length>=3){
    for(let i=0;i<n;i++) mask[i]=Number(rgba[4*i+3]>100);
    return mask;
  }
  // Flood only background connected to an edge. Border medians resist shadows
  // and JPEG noise; local palettes accommodate a tabletop and wall.
  const samples=[];
  for(let edge=0;edge<4;edge++) for(let section=0;section<3;section++){
    const channels=[[],[],[]];
    for(let k=0;k<21;k++){
      const t=(section+(k+.5)/21)/3;
      const x=edge<2?Math.floor(t*(w-1)):edge===2?0:w-1;
      const y=edge>=2?Math.floor(t*(h-1)):edge===0?0:h-1;
      for(let c=0;c<3;c++) channels[c].push(rgba[(y*w+x)*4+c]);
    }
    const median=channels.map(seq=>seq.sort((a,b)=>a-b)[10]);
    const spread=Math.max(...channels.map((seq,i)=>seq.map(v=>Math.abs(v-median[i])).sort((a,b)=>a-b)[16]));
    const limit=tolerance??Math.max(8,Math.min(38,5+2.6*spread));
    samples.push([...median,3*limit*limit]);
  }
  const seen=new Uint8Array(n), queue=new Int32Array(n);let take=0,put=0;
  function visit(i){
    if(seen[i])return;seen[i]=1;
    const j=i*4;
    if(samples.some(p=>(rgba[j]-p[0])**2+(rgba[j+1]-p[1])**2+(rgba[j+2]-p[2])**2<p[3]))queue[put++]=i;
    else mask[i]=1;
  }
  for(let x=0;x<w;x++){visit(x);visit(n-w+x)}
  for(let y=0;y<h;y++){visit(y*w);visit(y*w+w-1)}
  while(take<put){
    const i=queue[take++];
    if(i%w)visit(i-1);if(i%w<w-1)visit(i+1);
    if(i>=w)visit(i-w);if(i<n-w)visit(i+w);
  }
  for(let i=0;i<n;i++) if(!seen[i])mask[i]=1;
  return mask;
}

// A chamfer distance field interpolates the silhouette between sample planes.
function distance(mask,w,h){
  const d=new Float32Array(w*h);
  for(let y=0;y<h;y++)for(let x=0;x<w;x++){
    const i=y*w+x,m=mask[i];
    d[i]=(x===0||y===0||x===w-1||y===h-1||m!==mask[i-1]||m!==mask[i+1]||m!==mask[i-w]||m!==mask[i+w])?.5:1e4;
  }
  for(let y=1;y<h;y++)for(let x=1;x<w-1;x++){
    const i=y*w+x;d[i]=Math.min(d[i],d[i-1]+1,d[i-w]+1,d[i-w-1]+1.414,d[i-w+1]+1.414);
  }
  for(let y=h-2;y>=0;y--)for(let x=w-2;x>0;x--){
    const i=y*w+x;d[i]=Math.min(d[i],d[i+1]+1,d[i+w]+1,d[i+w+1]+1.414,d[i+w-1]+1.414);
  }
  for(let i=0;i<d.length;i++)if(!mask[i])d[i]=-d[i];
  return d;
}

function registerViews(shots){
  const count=shots.length;
  const level=shots.filter(s=>!s.pitch).length;
  if(![8,16].includes(level)||count>level+8)throw Error('Eight or sixteen level views are required.');
  const cams=shots.map(({mask,w,h,yaw,pitch=0},i)=>{
    if(!Number.isInteger(w)||!Number.isInteger(h)||w<2||h<2||mask.length!==w*h)throw Error('Invalid capture dimensions.');
    const b=bounds(mask,w,h);
    if(b.bottom-b.top<8||b.right-b.left<5||b.count<48)throw Error('An outline is too small. Review view '+(i+1)+'.');
    const a=(yaw??i*360/level)*Math.PI/180,el=pitch*Math.PI/180;
    if(!Number.isFinite(a)||!Number.isFinite(el)||Math.abs(pitch)>75)throw Error('Invalid capture angle.');
    return {b,w,h,d:distance(mask,w,h),s:b.bottom-b.top+1,cx:(b.left+b.right)/2,
      cy:(b.top+b.bottom)/2,cs:Math.cos(a),sn:Math.sin(a),ce:Math.cos(el),se:Math.sin(el)};

  });
  const width=(i)=> (cams[i].b.right-cams[i].b.left+1)/cams[i].s;
  const sx=Math.max(width(0),width(level/2)),sz=Math.max(width(level/4),width(3*level/4));
  // Pitch leaves horizontal magnification unchanged. Match each tilted silhouette
  // to the horizontal span of its level view, allowing different photo framing.
  for(let i=level;i<count;i++){
    const az=shots[i].yaw;
    const reference=Math.round(((az%360+360)%360)/360*level)%level;
    cams[i].s=(cams[i].b.right-cams[i].b.left+1)/width(reference);
  }
  function imageY(c,y,radial){return c.cy-((y-.5)*c.ce-radial*c.se)*c.s}
  return {cams,sx,sz,imageY};
}

function sample(c,u,v){
  if(u<0||u>=c.w-1||v<0||v>=c.h-1)return -2;
  const ix=Math.floor(u),iy=Math.floor(v),at=iy*c.w+ix,fu=u-ix,fv=v-iy;
  return ((1-fv)*((1-fu)*c.d[at]+fu*c.d[at+1])+fv*((1-fu)*c.d[at+c.w]+fu*c.d[at+c.w+1]))/c.s;
}

// A voxel excluded by exactly one silhouette is inside the hull of the other views.
// Project it back into that camera. Only contiguous disagreement well inside the
// missing area is actionable; a real concavity can still require human judgment.
export function inspectOutlines(shots,registration=registerViews(shots)){
  const {cams,sx,sz,imageY}=registration;
  const step=Math.max(1,sx,sz)/64;
  const grids=cams.map(c=>{
    const cell=Math.max(1,c.s*step);
    const width=Math.ceil(c.w/cell),height=Math.ceil(c.h/cell);
    return {cell,width,height,marked:new Uint8Array(width*height)};
  });
  for(let z=-sz/2;z<=sz/2;z+=step)for(let x=-sx/2;x<=sx/2;x+=step){
    const us=cams.map(c=>c.cx+(x*c.cs-z*c.sn)*c.s);
    const radials=cams.map(c=>x*c.sn+z*c.cs);
    for(let y=0;y<=1;y+=step){
      let missed=-1,depth=0,py=0;
      for(let k=0;k<cams.length;k++){
        const v=imageY(cams[k],y,radials[k]),d=sample(cams[k],us[k],v);
        if(d>=0)continue;
        if(missed!==-1){missed=-2;break}
        missed=k;depth=-d;py=v;
      }
      if(missed<0 || depth<Math.max(.02,1.5*step))continue;
      const g=grids[missed],u=us[missed];
      if(u>=0&&u<cams[missed].w&&py>=0&&py<cams[missed].h)
        g.marked[Math.floor(py/g.cell)*g.width+Math.floor(u/g.cell)]=1;
    }
  }
  const issues=[];
  for(const [view,{cell,width,height,marked}] of grids.entries()){
    const patches=[];
    for(let i=0;i<marked.length;i++){
      if(!marked[i])continue;
      const region=[i];marked[i]=0;
      for(let j=0;j<region.length;j++){
        const at=region[j],x=at%width,y=Math.floor(at/width);
        for(let row=Math.max(0,y-1);row<=Math.min(height-1,y+1);row++)
          for(let col=Math.max(0,x-1);col<=Math.min(width-1,x+1);col++){
            const n=row*width+col;if(marked[n]){region.push(n);marked[n]=0}
          }
      }
      if(region.length>=7 && region.length*cell*cell>=.008*cams[view].b.count)patches.push(...region);
    }
    if(patches.length)issues.push({view,width,cell,patches});
  }
  return issues.sort((a,b)=>b.patches.length-a.patches.length);
}

export function reconstructReviewed(shots,metres,reviewed=[]){
  const registration=registerViews(shots);
  const issue=inspectOutlines(shots,registration).find(i=>!reviewed.includes(i.view));
  return issue?{issue}:{mesh:reconstruct(shots,metres,84,registration)};
}

export function reconstruct(shots,metres,resolution=84,registration=registerViews(shots)){
  if(!Number.isFinite(metres)||metres<=0)throw Error('A positive height is required.');
  const count=shots.length,{cams,sx,sz,imageY}=registration;
  const step=Math.max(1,sx,sz)/resolution;
  const nx=Math.ceil(sx/step)+5,ny=Math.ceil(1/step)+5,nz=Math.ceil(sz/step)+5;
  const start=[-(nx-1)*step/2,-2*step,-(nz-1)*step/2];
  const stride=[1,nx,nx*ny],N=nx*ny*nz,field=new Float32Array(N);
  for(let z=0;z<nz;z++)for(let x=0;x<nx;x++){
    const wx=start[0]+x*step,wz=start[2]+z*step;
    const us=cams.map(c=>c.cx+(wx*c.cs-wz*c.sn)*c.s),radials=cams.map(c=>wx*c.sn+wz*c.cs);
    for(let y=0;y<ny;y++){
      let value=1;const wy=start[1]+y*step;
      for(let k=0;k<count;k++){const c=cams[k];value=Math.min(value,sample(c,us[k],imageY(c,wy,radials[k])))}
      field[x+nx*(y+ny*z)]=value;
    }
  }
  // A surface-net cell has one dual vertex. Two diagonal foreground samples
  // on a grid face would weld two separate sheets to the same mesh edge.
  // Erode the less certain sample, rechecking neighbouring faces until stable.
  let resolved;
  do{
    resolved=0;
    for(let z=0;z<nz-1;z++)for(let y=0;y<ny-1;y++)for(let x=0;x<nx-1;x++){
      const at=x+nx*(y+ny*z);
      for(let axis=0;axis<3;axis++){
        const a=at+stride[axis],b=at+stride[(axis+1)%3],d=a+b-at;
        const positive=field[at]>0;
        if((field[d]>0)!==positive||(field[a]>0)===positive||(field[b]>0)===positive)continue;
        const first=positive?at:a,second=positive?d:b;
        const weak=field[first]<field[second]?first:second;
        field[weak]=-Math.max(step*.04,field[weak]);resolved++;
      }
    }
  }while(resolved);
  const cell=new Int32Array(N).fill(-1),points=[],tris=[];
  const offsets=[0,1,nx,1+nx,nx*ny,1+nx*ny,nx+nx*ny,1+nx+nx*ny];
  for(let z=0;z<nz-1;z++)for(let y=0;y<ny-1;y++)for(let x=0;x<nx-1;x++){
    const at=x+nx*(y+ny*z),positive=field[at]>0;
    if(offsets.every(o=>(field[at+o]>0)===positive))continue;
    const v=[0,0,0];let n=0;
    for(let a=0;a<8;a++)for(let k=0;k<3;k++){
      const bit=1<<k;if(a&bit)continue;
      const f=field[at+offsets[a]],g=field[at+offsets[a|bit]];
      if((f>0)===(g>0))continue;
      const t=f/(f-g);
      for(let j=0;j<3;j++)v[j]+=((a>>j)&1)+(j===k?t:0);
      n++;
    }
    cell[at]=points.length;points.push(v.map((p,j)=>start[j]+([x,y,z][j]+p/n)*step));
  }
  for(let z=1;z<nz-1;z++)for(let y=1;y<ny-1;y++)for(let x=1;x<nx-1;x++){
    const at=x+nx*(y+ny*z);
    for(let k=0;k<3;k++){
      if((field[at]>0)===(field[at+stride[k]]>0))continue;
      const a=stride[(k+1)%3],b=stride[(k+2)%3];
      const q=[cell[at],cell[at-a],cell[at-a-b],cell[at-b]];
      if(q.includes(-1))continue;
      if(field[at]<=0)q.reverse();
      tris.push([q[0],q[1],q[2]],[q[0],q[2],q[3]]);
    }
  }
  if(tris.length<20)throw Error('These outlines do not overlap. Retake level views and include the whole subject.');
  let low=Infinity,high=-Infinity;
  for(const p of points){low=Math.min(low,p[1]);high=Math.max(high,p[1])}
  if(high-low<.82)throw Error('The views disagree on the top or bottom of the subject. Check the outlines, especially areas close to the background color.');
  const scale=metres/(high-low);
  const normals=points.map(()=>[0,0,0]);
  function unit(v){const s=Math.hypot(...v)||1;return v.map(x=>x/s)}
  const faces=tris.map(([a,b,c])=>{
    const p=points[a],q=points[b],r=points[c];
    const ux=q[0]-p[0],uy=q[1]-p[1],uz=q[2]-p[2],vx=r[0]-p[0],vy=r[1]-p[1],vz=r[2]-p[2];
    const normal=[uy*vz-uz*vy,uz*vx-ux*vz,ux*vy-uy*vx];
    for(const i of [a,b,c])for(let k=0;k<3;k++)normals[i][k]+=normal[k];
    return unit(normal);
  });
  const smooth=normals.map(unit),position=[],normal=[],uv=[],indices=[],coverage=[],used=new Map();
  // A depth map for each source view prevents painting hidden surface patches
  // from a nearer arm or the opposite side of a handle.
  const D=128, depths=cams.map(()=>new Float32Array(D*D).fill(-Infinity));
  function project(p,c){return [(c.cx+(p[0]*c.cs-p[2]*c.sn)*c.s+.5)/c.w,(imageY(c,p[1],p[0]*c.sn+p[2]*c.cs)+.5)/c.h]}
  for(let k=0;k<count;k++){
    const c=cams[k],map=depths[k];
    for(const p of points){
      const [u,v]=project(p,c),x=Math.floor(u*D),y=Math.floor(v*D),depth=(p[0]*c.sn+p[2]*c.cs)*c.ce+(p[1]-.5)*c.se;
      for(let j=Math.max(0,y-1);j<=Math.min(D-1,y+1);j++)for(let i=Math.max(0,x-1);i<=Math.min(D-1,x+1);i++)map[j*D+i]=Math.max(map[j*D+i],depth);
    }
  }
  // The atlas uses four columns. Each photo occupies one square
  // cell with two pixels of gutter on a 512 px tile.
  for(let j=0;j<tris.length;j++){
    const tri=tris[j],f=faces[j],p=[0,1,2].map(k=>(points[tri[0]][k]+points[tri[1]][k]+points[tri[2]][k])/3);
    let view=0,best=-Infinity;
    for(let k=0;k<count;k++){
      const c=cams[k],[u,v]=project(p,c),depth=(p[0]*c.sn+p[2]*c.cs)*c.ce+(p[1]-.5)*c.se;
      const front=depths[k][Math.min(D-1,Math.max(0,Math.floor(v*D)))*D+Math.min(D-1,Math.max(0,Math.floor(u*D)))];
      const score=(f[0]*c.sn+f[2]*c.cs)*c.ce+f[1]*c.se-6*Math.max(0,front-depth-3*step);
      if(score>best){best=score;view=k}
    }
    for(const i of tri){
      const key=i*count+view;
      if(!used.has(key)){
        used.set(key,position.length/3);position.push(points[i][0]*scale,(points[i][1]-low)*scale,points[i][2]*scale);normal.push(...smooth[i]);coverage.push(Math.max(0,Math.min(1,best)));
        const [u,v]=project(points[i],cams[view]);uv.push((view%4+(2+508*u)/512)/4,(Math.floor(view/4)+(2+508*v)/512)/Math.ceil(count/4));
      }
      indices.push(used.get(key));
    }
  }
  return {position:new Float32Array(position),normal:new Float32Array(normal),uv:new Float32Array(uv),indices:new Uint32Array(indices),coverage:new Float32Array(coverage)};
}
