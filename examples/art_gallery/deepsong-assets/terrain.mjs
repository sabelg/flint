import * as T from './render.mjs';

// The authored material volumes were baked with DeepSong's Mojo build_layer_terrain.
const palette=[0,0x79533a,0xb57851,0x829c50,0x71858a,0x5cd8d5,0xa7b2b8,0xdabc79,0xed8842,0x38444b,0x978783,0x6e4d36,0xa9e4ec,0x9d8b76,0xe6e8d9,0x695943,0x996847,0x555b65,0x93734c,0x786e6c,0xe76c30,0x658951,0xfbba55,0x997578,0x445868].map(c=>new T.Color(c));
const faces=[
 [[1,0,0],[[1,0,0],[1,1,0],[1,1,1],[1,0,1]]],
 [[-1,0,0],[[0,0,1],[0,1,1],[0,1,0],[0,0,0]]],
 [[0,1,0],[[0,1,1],[1,1,1],[1,1,0],[0,1,0]]],
 [[0,-1,0],[[0,0,0],[1,0,0],[1,0,1],[0,0,1]]],
 [[0,0,1],[[1,0,1],[1,1,1],[0,1,1],[0,0,1]]],
 [[0,0,-1],[[0,0,0],[0,1,0],[1,1,0],[1,0,0]]]
];
export class Terrain{
 constructor(scene,info,packed){
  this.scene=scene;this.w=info.w;this.d=info.d;this.cells=new Uint8Array(this.w*this.d*64);
  const data=new DataView(packed);let end=0;
  for(let p=0;p<data.byteLength;p+=3){const n=data.getUint16(p,true);this.cells.fill(data.getUint8(p+2),end,end+n);end+=n}
  if(end!==this.cells.length)throw Error('Incomplete cavern data.');
  this.meshes=new Map();this.material=new T.MeshLambertMaterial({vertexColors:true});
  this.changes=new Map();
 }
 index(x,y,z){return (y*this.d+z)*this.w+x}
 at(x,y,z){
  x=Math.floor(x);y=Math.floor(y);z=Math.floor(z);
  if(x<0||z<0||x>=this.w||z>=this.d||y<0||y>=64)return 0;
  return this.cells[this.index(x,y,z)];
 }
 floor(x,z,near){
  for(let delta=0;delta<64;delta++){
   for(const y of [Math.floor(near)-delta,Math.floor(near)+delta]){
    if(y>0&&y<63&&this.at(x,y-1,z)&&!this.at(x,y,z)&&!this.at(x,y+1,z))return y;
   }
  }
  return Math.max(1,near);
 }
 canStand(x,y,z){
  if(x<1||z<1||x>this.w-2||z>this.d-2||y<.1)return false;
  for(const dx of [-.38,.38])for(const dz of [-.38,.38]){
   if(this.at(x+dx,y+.06,z+dz)||this.at(x+dx,y+.94,z+dz)||this.at(x+dx,y+1.71,z+dz))return false;
  }
  return true;
 }
 rebuild(cx,cz){
  if(cx<0||cz<0||cx*16>=this.w||cz*16>=this.d)return;
  const key=cx+','+cz,old=this.meshes.get(key);
  if(old){this.scene.remove(old);old.geometry.dispose();this.meshes.delete(key)}
  const positions=[],normals=[],colors=[],indices=[];
  for(let y=0;y<64;y++)for(let z=cz*16;z<Math.min(this.d,cz*16+16);z++)for(let x=cx*16;x<Math.min(this.w,cx*16+16);x++){
   const id=this.at(x,y,z);if(!id)continue;
   for(const [n,quad] of faces){
    if((y===0&&n[1]<0)||this.at(x+n[0],y+n[1],z+n[2]))continue;
    const start=positions.length/3,c=palette[id]??palette[4];
    const seed=((Math.imul(x,73856093)^Math.imul(y,19349663)^Math.imul(z,83492791))>>>0)%91/90;
    const k=.86+seed*.20;
    for(const [a,b,d] of quad){
     positions.push(x+a,y+b,z+d);normals.push(...n);
     const shade=k*(n[1]===0&&!b?.84:1);
     colors.push(c.r*shade,c.g*shade,c.b*shade);
    }
    indices.push(start,start+1,start+2,start,start+2,start+3);
   }
  }
  if(!indices.length)return;
  const g=new T.BufferGeometry();
  g.setAttribute('position',new T.Float32BufferAttribute(positions,3));g.setAttribute('normal',new T.Float32BufferAttribute(normals,3));
  g.setAttribute('color',new T.Float32BufferAttribute(colors,3));g.setIndex(indices);g.computeBoundingSphere();
  const mesh=new T.Mesh(g,this.material);this.scene.add(mesh);this.meshes.set(key,mesh);
 }
 build(){for(let x=0;x<this.w/16;x++)for(let z=0;z<this.d/16;z++)this.rebuild(x,z)}
 edit(x,y,z,radius,tier,place=false){
  const chunks=new Set();let broken=0,dust=0;
  for(let j=Math.max(1,Math.floor(y-radius));j<=Math.min(62,y+radius);j++)
   for(let k=Math.max(1,Math.floor(z-radius));k<=Math.min(this.d-2,z+radius);k++)
    for(let i=Math.max(1,Math.floor(x-radius));i<=Math.min(this.w-2,x+radius);i++){
     if(Math.hypot(i+.5-x,j+.5-y,k+.5-z)>radius)continue;
     const at=this.index(i,j,k),id=this.cells[at];
     if(place?id!==0:!id||id===9||((id===5||id===6)&&tier<2))continue;
     this.cells[at]=place?2:0;this.changes.set(at,this.cells[at]);broken++;
     if(!place)dust+=id===5||id===6?4:id===4?2:1;
     for(const [dx,dz] of [[0,0],[-1,0],[1,0],[0,1],[0,-1]])chunks.add(((i+dx)>>4)+','+((k+dz)>>4));
    }
  for(const key of chunks)this.rebuild(...key.split(',').map(Number));
  return {broken,dust};
 }
 dispose(){for(const m of this.meshes.values()){this.scene.remove(m);m.geometry.dispose()}this.material.dispose()}
}
