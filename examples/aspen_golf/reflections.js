'use strict';
// No GPU readback, temporal guesses or destination IDs. Cull only if every
// sampled water patch is outside the camera or hidden behind opaque geometry.
function waterVisibility(red,width,metres,x0,z0,ground,boxes,ids,water){
 const step=metres/width, side=16, parents=new Map(), cell=16, nearby=new Map();
 const key=(i,j)=>i+65536*j;
 // Build bounds from the actual class mask, including the creek, disjoint
 // basins and the shader's sub-texel edge jitter. Cover all height vertices
 // that may participate in interpolation, including on steep banks.
 for(let j=0;j<width;j+=side)for(let i=0;i<width;i+=side){
   let bounds;
   for(let v=j;v<Math.min(width,j+side);v++)for(let u=i;u<Math.min(width,i+side);u++){
     const pixel=v*width+u;
     if(red[pixel]!==180)continue;
     // Running streams have no single planar reflection.
     const id=ids[pixel];if(!id)continue;
     bounds??=new Map();
     let box=bounds.get(id);
     if(!box){box=[u,u,v,v,0];bounds.set(id,box)}
     box[0]=Math.min(box[0],u);box[1]=Math.max(box[1],u);
     box[2]=Math.min(box[2],v);box[3]=Math.max(box[3],v);box[4]++;
   }
   if(!bounds)continue;
   for(const [id,[l,r,t,b,count]] of bounds){
     const left=x0+(l-1)*step,right=x0+(r+2)*step,top=z0+(t-1)*step,bottom=z0+(b+2)*step;
     let lo=Infinity,hi=-Infinity;
     for(let x=2*Math.floor(left/2);x<=2*Math.ceil(right/2);x+=2)
       for(let z=2*Math.floor(top/2);z<=2*Math.ceil(bottom/2);z+=2){
         const y=ground(x,z);lo=Math.min(lo,y);hi=Math.max(hi,y);
       }
     const k=key(i>>7,j>>7);
     if(!parents.has(k))parents.set(k,[]);
     parents.get(k).push([left,lo-.12,top,right,hi+.12,bottom,id,count*step*step]);
   }
 }
 const groups=[];
 for(const cells of parents.values()){
   const hull=Array.from({length:6},(_,n)=>(n<3?Math.min:Math.max)(...cells.map(c=>c[n])));
   groups.push({hull,cells});
 }
 // Actual axis-aligned or yawed cuboids only, never mesh bounds, doors,
 // fences, tree cards, transparent materials or invisible collision walls.
 for(let i=0;i<boxes.length;i+=12){
   const [x,y,z,m,w,h,d,,a,tilt,roll]=boxes.subarray(i,i+12);
   if(tilt||roll||![0,1,2,3,5,6,17,22,25,27,30].includes(m))continue;
   const c=Math.cos(a),s=Math.sin(a);
   const axes=[[c,0,s,w/2],[0,1,0,h/2],[-s,0,c,d/2]].sort((a,b)=>a[3]-b[3]);
   if(axes[1][3]<.48||axes[0][3]<.028)continue;
   const radius=Math.hypot(w,d)*.5+10;
   for(let iz=Math.floor((z-radius)/cell);iz<=Math.floor((z+radius)/cell);iz++)
    for(let ix=Math.floor((x-radius)/cell);ix<=Math.floor((x+radius)/cell);ix++){
     const k=key(ix,iz);if(!nearby.has(k))nearby.set(k,[]);
     nearby.get(k).push({x,y,z,axes});
    }
 }
 const plane=(a,b,c,d=0)=>[a,b,c,d,a>0?3:0,b>0?4:1,c>0?5:2];
 function cuts(p,q,x,y,z){
   return (q[p[4]]-x)*p[0]+(q[p[5]]-y)*p[1]+(q[p[6]]-z)*p[2] < p[3]-.001;
 }
 let oldX,oldY,oldZ,cones=[];
 function visible(x,y,z,fx,fz,sp,cp,sx,sy,planes){
   if(x!==oldX||y!==oldY||z!==oldZ){
     oldX=x;oldY=y;oldZ=z;cones=[];
     for(const w of nearby.get(key(Math.floor(x/cell),Math.floor(z/cell)))||[]){
       const [normal,u,v]=w.axes,dx=w.x-x,dy=w.y-y,dz=w.z-z;
       const dot=a=>a[0]*dx+a[1]*dy+a[2]*dz;
       const nd=dot(normal),dist=Math.abs(nd);
       // A near-plane intersection cannot prove full coverage.
       if(dist<.13||dist>10||Math.abs(dot(u))>u[3]+10||Math.abs(dot(v))>v[3]+10)continue;
       const nx=normal[0]*Math.sign(nd),ny=normal[1]*Math.sign(nd),nz=normal[2]*Math.sign(nd);
       const cone=[plane(-nx,-ny,-nz,-dist)];
       for(const axis of [u,v])for(const sign of [-1,1]){
         const q=axis[3]-.025+sign*dot(axis);
         cone.push(plane(dist*sign*axis[0]-nx*q,dist*sign*axis[1]-ny*q,dist*sign*axis[2]-nz*q));
       }
       cones.push(cone);
     }
   }
   const frustum=[];
   for(const k of [-1,1]){
     frustum.push(plane(fx*cp-k*fz*sx,sp,fz*cp+k*fx*sx));
     frustum.push(plane(fx*(cp-k*sp*sy),sp+k*cp*sy,fz*(cp-k*sp*sy)));
   }
   function possible(q){
     for(const p of frustum)if(cuts(p,q,x,y,z))return false;
     outer:for(const cone of cones){
       for(const p of cone)if(!cuts(p,q,x,y,z))continue outer;
       return false;
     }
     return true;
   }
   if(planes)planes.length=0;
   for(const group of groups)if(possible(group.hull)){
     for(const q of group.cells){
       if(!possible(q))continue;
       if(!planes)return true;
       const id=q[6],level=water[4*id-2];
       let slot=planes.find(p=>p.id===id);
       if(!slot){
         slot={id,level,area:0,rect:[1,1,0,0]};
         planes.push(slot);
       }
       let l=1,t=1,r=0,b=0;
       for(let mask=0;mask<8;mask++){
         const dx=q[mask&1?3:0]-x,dy=q[mask&2?4:1]-y,dz=q[mask&4?5:2]-z;
         const along=fx*dx+fz*dz,w=along*cp+dy*sp;
         if(w<.07){l=t=0;r=b=1;break}
         const u=.5+.5*sx*(fx*dz-fz*dx)/w,v=.5-.5*sy*(dy*cp-along*sp)/w;
         l=Math.min(l,u);r=Math.max(r,u);t=Math.min(t,v);b=Math.max(b,v);
       }
       // Bound the projected horizontal area by the clipped cell rectangle.
       const dx=(q[0]+q[3])*.5-x,dz=(q[2]+q[5])*.5-z;
       const d=Math.max(.1,(dx*fx+dz*fz)*cp+(level-y)*sp);
       slot.area+=Math.min(Math.max(0,Math.min(1,r)-Math.max(0,l))*Math.max(0,Math.min(1,b)-Math.max(0,t)),
           q[7]*sx*sy*Math.max(.04,Math.abs(level-y))/(4*d*d*d));
       const rect=slot.rect;
       rect[0]=Math.min(rect[0],Math.max(0,l-.012));rect[1]=Math.min(rect[1],Math.max(0,t-.018));
       rect[2]=Math.max(rect[2],Math.min(1,r+.012));rect[3]=Math.max(rect[3],Math.min(1,b+.018));
     }
   }
   return !!planes?.length;
 }
 visible.pack=runtime=>runtime.water(groups,nearby,water);
 return visible;
}

// The survey packs a nested shoreline mask into a small set of gravel and
// water cells. Keep a pristine patch so transitions never accumulate drift.
function pondStages(ctx,red,ids,scene){
 const S=3072,step=1336/S;
 let x0=S,z0=S,x1=0,z1=0;
 for(let row=0;row<S;row+=128){
   const data=ctx.getImageData(0,row,S,128).data;
   for(let p=0,i=row*S;p<data.length;p+=4,i++){
     red[i]=data[p];
     const code=data[p+1];
     if(code>=224){
       const x=i%S,z=Math.floor(i/S);
       x0=Math.min(x0,x);x1=Math.max(x1,x);z0=Math.min(z0,z);z1=Math.max(z1,z);
     }else if(red[i]===180)ids[i]=code-96;
   }
 }
 if(x0>x1)throw Error('Survey has no adjustable shoreline');
 x0-=12;z0-=12;x1+=12;z1+=12;
 const w=x1-x0+1,h=z1-z0+1,raw=ctx.getImageData(x0,z0,w,h),src=raw.data.slice();
 const overlay=document.createElement('canvas');overlay.width=w;overlay.height=h;
 const k=scene.water.length-4,level=scene.water[k+2],id=k/4+1;
 const grid=[];
 for(let j=0;j<scene.N;j++){
   const v=Math.floor((2*j-756+556)/step)-z0;
   if(v<0||v>=h)continue;
   for(let i=0;i<scene.N;i++){
     const u=Math.floor((2*i-500+300)/step)-x0;
     if(u<0||u>=w)continue;
     const p=v*w+u,idx=j*scene.N+i;
     if(src[p*4+1]>=224)grid.push([idx,p,scene.h[idx]]);
   }
 }
 const weights=Array.from({length:19},(_,i)=>Math.exp(-((i-9)**2)/18));
 const norm=weights.reduce((a,b)=>a+b,0),blur=new Float32Array(w*h);
 function apply(stage){
   const bit={dry:0,low:1,normal:2,high:4}[stage];
   if(bit===undefined)throw Error('Unknown pond stage');
   const data=raw.data;data.set(src);
   let count=0;
   for(let p=0;p<w*h;p++){
     const flags=src[p*4+1];
     if(flags<224)continue;
     const i=(z0+Math.floor(p/w))*S+x0+p%w,wet=(flags&bit)!==0;
     data[p*4]=red[i]=wet?180:200;
     ids[i]=wet?id:0;
     data[p*4+1]=wet?96+id:138;
     count+=Number(wet);
   }
   // Rebuild the soft shoreline only for the mutable part of the map.
   for(let z=0;z<h;z++)for(let x=9;x<w-9;x++){
     const p=z*w+x;let sum=0;
     for(let t=-9;t<=9;t++)if(data[4*(p+t)]===180)sum+=weights[t+9];
     blur[p]=sum/norm;
   }
   for(let z=9;z<h-9;z++)for(let x=9;x<w-9;x++){
     const p=z*w+x;let sum=0;
     for(let t=-9;t<=9;t++)sum+=weights[t+9]*blur[p+t*w];
     data[4*p+2]=Math.round(255*sum/norm);
   }
   // The horizontal traces are measured. The vertical offsets are illustrative.
   const y=level+({high:.125,normal:0,low:-.125,dry:-.25})[stage];
   scene.water[k+2]=y;scene.water[k+3]=Math.sqrt(count)*step;
   for(const [idx,p,base] of grid){
     const flags=src[4*p+1];
     scene.h[idx]=(flags&bit)?Math.round((y+450-.03)*24):
       (flags&2)?Math.round((level+450-(flags&1?.29:.095))*24):base;
   }
   overlay.getContext('2d').putImageData(raw,0,0);
   return count*step*step;
 }
 return {apply,x0,z0,w,h,raw,overlay,id};
}
