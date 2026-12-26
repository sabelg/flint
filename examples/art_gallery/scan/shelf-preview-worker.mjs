import {parseFlintGLB,flintModelGraph} from './glb-reader.mjs';

async function measure(bytes){
  const asset=parseFlintGLB(bytes),graph=flintModelGraph(asset),pose=graph.pose(null,0);
  const low=[Infinity,Infinity,Infinity],high=[-Infinity,-Infinity,-Infinity],faces=[];
  let grip=null;
  for(const i of graph.order){
    const node=asset.doc.nodes[i],m=pose.world[i];
    const world=(x,y,z)=>[0,1,2].map(k=>m[k]*x+m[4+k]*y+m[8+k]*z+m[12+k]);
    if(!grip && node.extras?.flintGrip?.length===3)grip=world(...node.extras.flintGrip);
    for(const p of asset.doc.meshes?.[node.mesh]?.primitives||[]){
      if((p.mode??4)!==4)throw Error('Choose a triangle mesh.');
      const pos=asset.data(p.attributes.POSITION,'VEC3');
      const at=n=>world(pos[n*3],pos[n*3+1],pos[n*3+2]);
      for(let n=0;n<pos.length/3;n++){
        const v=at(n);for(let k=0;k<3;k++){low[k]=Math.min(low[k],v[k]);high[k]=Math.max(high[k],v[k])}
      }
      const indices=p.indices===undefined?null:asset.data(p.indices,'SCALAR');
      const count=indices?.length??pos.length/3,step=3*Math.max(1,Math.ceil(count/9000));
      const color=asset.doc.materials?.[p.material]?.pbrMetallicRoughness?.baseColorFactor||[.55,.69,.66];
      for(let j=0;j+2<count && faces.length<24000;j+=step){
        const points=[0,1,2].map(k=>at(indices?indices[j+k]:j+k));
        faces.push({points,color});
      }
    }
  }
  const dims=high.map((v,k)=>v-low[k]),span=Math.max(...dims);
  if(!Number.isFinite(span)||span<=0)throw Error('The file needs visible geometry.');
  const center=high.map((v,k)=>(v+low[k])/2);
  const canvas=new OffscreenCanvas(128,112);
  const ctx=canvas.getContext('2d');ctx.fillStyle='#203635';ctx.fillRect(0,0,128,112);
  for(const face of faces){
    face.points=face.points.map(v=>{
      const [x,y,z]=v.map((n,k)=>(n-center[k])/span);
      return [64+70*(.82*x-.57*z),56-70*(.90*y-.25*x-.36*z),.52*x+.44*y+.74*z];
    });
    face.depth=face.points.reduce((a,p)=>a+p[2],0);
  }
  for(const {points,color} of faces.sort((a,b)=>a.depth-b.depth)){
    const [a,b,c]=points;
    const shade=.58+.42*Math.abs(Math.sin(Math.atan2(b[1]-a[1],b[0]-a[0])));
    ctx.fillStyle='rgb('+color.slice(0,3).map(v=>Math.round(255*Math.sqrt(Math.max(.04,v))*shade)).join(',')+')';
    ctx.beginPath();ctx.moveTo(...a.slice(0,2));ctx.lineTo(...b.slice(0,2));ctx.lineTo(...c.slice(0,2));ctx.closePath();ctx.fill();
  }
  return {dims,grip:grip?.map((v,k)=>v-center[k])??null,clips:graph.clips.map(c=>c.name),thumb:await canvas.convertToBlob({type:'image/png'})};
}
self.onmessage=async({data})=>{
  try{self.postMessage({info:await measure(data)})}catch(err){self.postMessage({error:err.message})}
};
