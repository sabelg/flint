// Export a real glTF with a skinned face, unskinned shape keys and a rigid prop
// parented to the moving hand. Exercise the exported player for two instances.
import assert from 'node:assert/strict';
import {execFileSync} from 'node:child_process';
import {mkdtemp,readFile,rm,writeFile} from 'node:fs/promises';
import {tmpdir} from 'node:os';
import {join} from 'node:path';
import {fileURLToPath} from 'node:url';
import vm from 'node:vm';
const root=fileURLToPath(new URL('../../../',import.meta.url));
const dir=await mkdtemp(join(tmpdir(),'flint-mixed-clips-'));
try {
  const data=[],bufferViews=[],accessors=[];
  let offset=0;
  function accessor(values,type,components,Type=Float32Array){
    const bytes=Buffer.from(new Type(values).buffer);
    bufferViews.push({buffer:0,byteOffset:offset,byteLength:bytes.length});
    accessors.push({bufferView:bufferViews.length-1,componentType:Type===Uint8Array?5121:5126,
                    type,count:values.length/components});
    data.push(bytes);offset+=bytes.length;
    return accessors.length-1;
  }
  const pos=accessor([0,0,0, .25,0,0, 0,.25,0],'VEC3',3);
  accessors[pos].min=[0,0,0];accessors[pos].max=[.25,.25,0];
  const normal=accessor([0,0,1,0,0,1,0,0,1],'VEC3',3);
  const j=accessor(Array(12).fill(0),'VEC4',4,Uint8Array);
  const w=accessor([1,0,0,0,1,0,0,0,1,0,0,0],'VEC4',4);
  const delta=accessor([0,2,0,0,2,0,0,2,0],'VEC3',3);
  accessors[delta].min=[0,2,0];accessors[delta].max=[0,2,0];
  const dn=accessor([0,1,0,0,1,0,0,1,0],'VEC3',3);
  const time=accessor([0,1],'SCALAR',1);
  accessors[time].min=[0];accessors[time].max=[1];
  const translation=accessor([0,0,0,2,0,0],'VEC3',3);
  const weights=accessor([0,1],'SCALAR',1);
  const attrs={POSITION:pos,NORMAL:normal};
  const targets=[{POSITION:delta,NORMAL:dn}];
  const gltf={asset:{version:'2.0'},scene:0,scenes:[{nodes:[0,1,3]}],
    nodes:[{name:'Face',mesh:0,skin:0},{name:'Hand',children:[2]},
           {name:'Lantern',mesh:2,translation:[0,3,0]},{name:'Smile',mesh:1}],
    skins:[{joints:[1]}],
    meshes:[{weights:[0],primitives:[{attributes:{...attrs,JOINTS_0:j,WEIGHTS_0:w},targets}]},
            {weights:[0],primitives:[{attributes:attrs,targets}]},{primitives:[{attributes:attrs}]}],
    animations:[{name:'Wave',samplers:[{input:time,output:translation},{input:time,output:weights}],
                channels:[{sampler:0,target:{node:1,path:'translation'}},
                          ...[0,3].map(node=>({sampler:1,target:{node,path:'weights'}}))]}],
    buffers:[{uri:'face.bin',byteLength:offset}],bufferViews,accessors};
  await writeFile(join(dir,'face.bin'),Buffer.concat(data));
  await writeFile(join(dir,'face.gltf'),JSON.stringify(gltf));
  await writeFile(join(dir,'main.mojo'),`from flint.sketch import Stage3D, mat_pbr
from flint.procedural.shapes import box
from flint.core.math import Vec3

def main():
    var scene = Stage3D("Mixed clip fixture")
    for i in range(2):
        var root = scene.load_model("face.gltf")
        scene.set_pos(root, Vec3(Float32(i)*5,0,0))
        var accessory = scene.add(box(.2,.2,.2),mat_pbr(),parent=scene.model_node(root,"Hand"))
        print("clip-parts", accessory, scene.model_node(root,"Face"), scene.model_node(root,"Smile"), scene.model_node(root,"Lantern"))
    scene.set_camera(Vec3(2,1,9),Vec3(2,1,0),60)
    scene.run()
`);
  await writeFile(join(dir,'behavior.mojo'),`from flint.sketch.browser import crossfade_clip, find_draw, state_get, state_set

@export("flint_frame")
def frame(dt: Float32, t: Float32) abi("C"):
    if state_get(0)==0:
        state_set(0,Float32(Int(crossfade_clip(find_draw("Face"),"Wave",0,False))))
`);
  const log=execFileSync('bash',[join(root,'tools/flint.sh'),'sketch','main.mojo','--web','--release','--out','scene.html'],
                         {cwd:dir,encoding:'utf8',maxBuffer:8<<20});
  const html=await readFile(join(dir,'scene.html'),'utf8');
  const owners=[...log.matchAll(/clip-parts\s+(\d+)\s+(\d+)\s+(\d+)\s+(\d+)/g)].map(m=>m.slice(1).map(Number));
  assert.equal(owners.length,2,log);
  const draws=owners.flat().map(owner=>({owner,handle:owner}));
  const meshes=new Map();
  const geometry={skinTarget(handle,vertices){
    const t={positions:new Float32Array(3*vertices),normals:new Float32Array(3*vertices),commit(){}};
    meshes.set(handle,t);return t;
  }};
  const src=await readFile(join(root,'tools/sketch_clips.js'),'utf8');
  const create=vm.runInThisContext(src+'\ncreateFlintClips');
  const player=await create({textContent:html.match(/id="flint-clips"[^>]*>([^<]+)/)[1]},draws,geometry);
  const [[accessory,face,smile,lantern],[,face2,,lantern2]]=owners;
  assert(player.play(lantern,'Wave',0,true));player.advance(.5);
  assert.deepEqual([...meshes.get(face).positions.slice(0,3)],[1,1,0]);
  assert.deepEqual([...meshes.get(smile).positions.slice(0,3)],[0,1,0]);
  assert.deepEqual([...meshes.get(face).normals.slice(0,3)],[0,.5,1]);
  const rigid=(handle,x)=>player.resolve({handle,matrix:[1,0,0,0,0,1,0,0,0,0,1,0,x,3,0,1]}).matrix.slice(12,15);
  assert.deepEqual([...rigid(lantern,0)],[1,3,0]);
  assert.deepEqual([...rigid(accessory,0)],[1,3,0]);
  assert.deepEqual([...rigid(lantern2,5)],[5,3,0]);
  assert(player.play(face2,'Wave',0,false));player.advance(.25);
  assert.deepEqual([...meshes.get(face2).positions.slice(0,3)],[.5,.5,0]);
  assert.deepEqual([...rigid(lantern2,5)],[5.5,3,0]);
  assert.deepEqual([...rigid(lantern,0)],[1.5,3,0]);
  assert(player.setRate(face2,.5));
  assert(!player.setRate(face2,NaN));
  player.advance(.5);
  assert.deepEqual([...rigid(lantern2,5)],[6,3,0]);
  assert(player.setRate(face2,-1));
  player.advance(.25);
  assert.deepEqual([...rigid(lantern2,5)],[5.5,3,0]);
  if(process.env.FLINT_BROWSER){
    execFileSync('python3',[join(root,'tests/e2e_creative_3d/common/web_mixed_clips_check.py'),process.env.FLINT_BROWSER],
                 {cwd:dir,stdio:'inherit'});
  }
  console.log('PASS exported skeletal+shape animation, morph-only mesh, hand prop, independent clocks');
} finally {
  await rm(dir,{recursive:true,force:true});
}
