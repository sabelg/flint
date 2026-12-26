// One bake per scene revision. Retain live per-pixel shadowing, time and BRDF.
const fs=require('node:fs'),zlib=require('node:zlib');
const data=fs.readFileSync(process.argv[2]);
if(data.readUInt32LE(0)!==0x4153504e||data.readUInt32LE(4)!==6||data.readUInt32LE(8)!==data.length-12)throw Error('Unknown scene revision');
let cursor=24;
function pairs(){
  const count=data.readUInt32LE(cursor);cursor+=4;
  return Array.from({length:count},()=>{
    const v=Array.from({length:6},()=>{const f=data.readFloatLE(cursor);cursor+=4;return f});
    return [v.slice(0,3),v.slice(3)];
  });
}
pairs();
const rooms=pairs(),lights=pairs();
function makeWindows(){
  const cells=new Float32Array(104*96*5*4);
  function indexBay(cx,y,start,end,width,span,panes){
    const f=Math.round(y/3.2)+1;
    for(let iz=0;iz<96;iz++){
      const z=iz-47.5;
      if(z<Math.min(start,end)-.3||z>Math.max(start,end)+.3)continue;
      for(let ix=0;ix<104;ix++){
        const x=ix-51.5;
        if(Math.abs(x-cx)>width*.5)continue;
        const center=cx+(panes===2?Math.sign(x-cx)*width*.25:0);
        cells.set([center,end,span,Math.sign(end-start)],4*((f*96+iz)*104+ix));
      }
    }
  }
  for(const [[x,y,z],[,d,w]] of rooms){
    const panes=w>9?2:1;
    indexBay(x,y,z,z+d,w,.3385*w/panes,panes);
  }
  indexBay(0,0,20,29.2,12,2.81,2);
  indexBay(0,0,20,10.8,12,2.81,2);
  return cells;
}
function makeGrid(){
  const nodes=new Float32Array(8*(lights.length+1)),weights=new Float32Array(104*20*96*8),ids=new Uint16Array(weights.length);
  lights.forEach(([p,rgb],j)=>{
    const id=j+1;
    nodes.set(p,8*id);nodes.set(rgb,8*id+4);
    const c=[p[0]+52,p[1]+4,p[2]+48];
    for(let z=Math.max(0,Math.floor(c[2]-4));z<Math.min(96,c[2]+4.5);z++)
    for(let y=Math.max(0,Math.floor(c[1]-3.1));y<Math.min(20,c[1]+3.3);y++)
    for(let x=Math.max(0,Math.floor(c[0]-4));x<Math.min(104,c[0]+4.5);x++){
      let d2=(x+.5-c[0])**2+(y+.5-c[1])**2+(z+.5-c[2])**2;
      if(d2>18)continue;
      let power=(rgb[0]+rgb[1]+rgb[2])/(.4+d2);
      if(Math.floor((p[1]+.026)/3.2)!==Math.floor((y-3.5)/3.2))power*=.12;
      let ix=id;
      for(let t=8*(x+104*(y+20*z)),k=t;k<t+8;k++)if(power>weights[k]){
        let v=weights[k],i=ids[k];weights[k]=power;ids[k]=ix;power=v;ix=i;
      }
    }
  });
  return [nodes,ids];
}
const [nodes,ids]=makeGrid(),windows=makeWindows();
const raw=Buffer.concat([windows,nodes,ids].map(a=>Buffer.from(a.buffer)));
fs.writeFileSync(process.argv[3],zlib.gzipSync(raw,{level:9}));
