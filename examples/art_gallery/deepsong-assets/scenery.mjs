import * as T from './render.mjs';

const loader = new T.GLTFLoader();
const files = new Map();
export function model(name) {
  if (!files.has(name)) files.set(name, loader.loadAsync(new URL(name + '.glb', import.meta.url).href));
  return files.get(name);
}

const box = new T.BoxGeometry(1,1,1);
const gem = new T.OctahedronGeometry(1);
const rock = new T.SphereGeometry(1,7,5);
const ring = new T.TorusGeometry(1,.12,8,32);
const trunk = new T.CylinderGeometry(.7,1,1,7);
const materials = new Map();
function piece(group, geo, color, x,y,z, sx,sy,sz, glow=false) {
  const key = color + '/' + glow;
  if (!materials.has(key)) materials.set(key, new T.MeshLambertMaterial({color,flatShading:true,emissive:glow?color:0,emissiveIntensity:.48}));
  const mesh=new T.Mesh(geo,materials.get(key));
  mesh.scale.set(sx,sy,sz); mesh.position.set(x,y,z); group.add(mesh);
  return mesh;
}

export function setPiece(kind, layer) {
  const g = new T.Group();
  if (kind==='portal') {
    const hoop=piece(g,ring,0x9ef5df,0,2.2,0,2,2,2,true);
    hoop.rotation.y=.2;
    for (const x of [-2,2]) piece(g,trunk,0x685648,x,1,0,.55,2,.55);
    piece(g,box,0x4c6574,0,.16,0,5,.32,2.4);
  } else if (kind==='goal') {
    piece(g,trunk,0x65534c,0,.25,0,1.55,.5,1.55);
    piece(g,trunk,0x918773,0,1,0,.75,1.6,.75);
    piece(g,layer===7?box:gem,layer<2?0xffc061:0x6de0e5,0,2.6,0,.85,1.3,.85,true);
    piece(g,ring,0xe3b06b,0,1.94,0,1.1,1.1,1.1).rotation.x=Math.PI/2;
  } else if (kind.startsWith('enemy.')) {
    const flying=kind.endsWith('flyer'), brute=kind.endsWith('brute');
    piece(g,rock,brute?0x735664:0x77494a,0,.8,0,1.05,.82,1.18);
    piece(g,rock,0xaa6c4d,0,1, .75,.64,.57,.57);
    for(const x of [-1,1]) {
      piece(g,gem,0xffbb52,x*.32,1.13,1.19,.12,.10,.1,true);
      piece(g,gem,flying?0xa47374:0x56484a,x*.84,flying?1.1:.38,0,flying?.87:.3,flying?.17:.38,.55);
    }
    if(brute)g.scale.setScalar(1.4);
  } else {
    const color=kind.endsWith('sunshard')?0xffd56d:kind.endsWith('ore')?0xc99264:0x86e9d5;
    piece(g,gem,color,0,1.1,0,.48,.94,.48,true);
  }
  return g;
}

export async function landscape(group, ground, layer) {
  const sets=await Promise.all(['Aspen_Gold','Fir_Subalpine','Boulder_Granite','Grass_Tuft'].map(model));
  if (!group.parent) return;
  let seed=1143+layer;
  function random(){seed=(Math.imul(seed,1664525)+1013904223)>>>0;return seed/4294967296}
  const placements=[[],[],[],[]];
  const outdoor=layer===0||layer===5;
  for(let i=0;i<165;i++){
    const x=2+random()*(ground.w-4),z=2+random()*(ground.d-4);
    const type=outdoor?(i%9===0?0:i%8===0?1:i%5===0?2:3):2;
    if(!outdoor&&i>45)break;
    placements[type].push([x,z,ground.floor(x,z,8),[6,7,1.55,.65][type]*(.6+random()*.8),random()*6.28]);
  }
  if(layer===0)for(const [x,z,type,h] of [[5,17,0,7],[24,22,0,8],[23,8,1,7],[7,30,1,9],[18,27,2,2],[16,20,3,.9],[6,10,2,1.6]])placements[type].push([x,z,ground.floor(x,z,8),h,x]);
  sets.forEach(({scene},type)=>{
    const spots=placements[type]; if(!spots.length)return;
    scene.updateMatrixWorld(true);
    const bounds=new T.Box3().setFromObject(scene);
    scene.traverse(part=>{
      if(!part.isMesh)return;
      const batch=new T.InstancedMesh(part.geometry,part.material,spots.length);
      const pose=new T.Object3D();
      spots.forEach(([x,z,y,height,angle],i)=>{
        const scale=height/(bounds.max.y-bounds.min.y);
        pose.position.set(x,y-bounds.min.y*scale,z);pose.rotation.y=angle;pose.scale.setScalar(scale);
        pose.updateMatrix();batch.setMatrixAt(i,pose.matrix.clone().multiply(part.matrixWorld));
      });
      batch.computeBoundingSphere();group.add(batch);
    });
  });
}
