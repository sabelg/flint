// Measure static vendor props in the same scene coordinate system as the editor.
import {readFileSync} from "node:fs";
const source=readFileSync(new URL("../sketch_glb.js",import.meta.url),"utf8");
const {parse,graphOf}=new Function(source+";return {parse:parseFlintGLB,graphOf:flintModelGraph}")();
const file=readFileSync(process.argv[2]);
const asset=parse(file.buffer.slice(file.byteOffset,file.byteOffset+file.byteLength));
const graph=graphOf(asset), matrices=graph.pose(null,0).world;
const low=[Infinity,Infinity,Infinity],high=[-Infinity,-Infinity,-Infinity];
if(asset.doc.animations?.length || asset.doc.skins?.length)throw Error("Furnishing expects a static prop");
for(const node of graph.order){
  const mesh=asset.doc.nodes[node].mesh;
  if(mesh===undefined)continue;
  const m=matrices[node];
  for(const primitive of asset.doc.meshes[mesh].primitives){
    if((primitive.mode??4)!==4 || primitive.targets?.length)throw Error("Static triangles required");
    const p=asset.data(primitive.attributes.POSITION,"VEC3");
    const indices=primitive.indices===undefined?null:asset.data(primitive.indices,"SCALAR");
    if((indices?.length??p.length/3)%3 || indices?.some(i=>!Number.isInteger(i)||i<0||i>=p.length/3))
      throw Error("Invalid prop triangles");
    for(let i=0;i<p.length;i+=3)for(let k=0;k<3;k++){
      const v=m[k]*p[i]+m[4+k]*p[i+1]+m[8+k]*p[i+2]+m[12+k];
      low[k]=Math.min(low[k],v);high[k]=Math.max(high[k],v);
    }
  }
}
if(!low.every(Number.isFinite)||!high.every(Number.isFinite))throw Error("Missing or invalid prop geometry");
console.log(JSON.stringify({low,high}));
