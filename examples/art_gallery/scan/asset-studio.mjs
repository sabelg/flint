import {chooseAsset,getEntry,getFile,dimensions} from './asset-shelf.mjs';
const ui=document.querySelector('#asset-studio'),el=s=>ui.querySelector(s),out=el('output');
const objects=[],fields=['x','z','scale','yaw'],key='flint-asset-studio-v1';
let storageReadable=true;
function save(){
  if(!storageReadable){out.textContent='The saved layout could not be read. Edits last for this visit.';return}
  try{localStorage.setItem(key,JSON.stringify(objects.map(o=>o.pose)))}
  catch{out.textContent='Device storage is full. This layout lasts for this visit.'}
}
function place(o){
  const p=o.pose,meters=Math.max(...o.mesh.sourceSize)*p.scale;
  o.mesh.setScale(meters);o.mesh.setPosition(p.x,o.mesh.sourceSize[1]*p.scale*.5,p.z);
  o.mesh.setOrientation(0,Math.sin(p.yaw*Math.PI/360),0,Math.cos(p.yaw*Math.PI/360));
  if(p.clip)o.mesh.play(p.clip);
}
function sync(){
  const o=objects[el('.objects').selectedIndex];el('.tools').hidden=!o;
  if(!o){out.textContent='Add a model to your scene.';return}
  for(const field of fields){
    const input=el('.'+field);input.disabled=!o.mesh;input.value=o.pose?.[field]??'';
  }
  const clips=el('.clips select');
  clips.replaceChildren(...(o.mesh?.clips??[]).map(c=>new Option(c,c)));
  el('.clips').hidden=!clips.length;clips.value=o.pose?.clip??'';
  out.textContent=o.mesh?dimensions(o.mesh.sourceSize.map(x=>x*o.pose.scale)):
    'This model could not be loaded. Its saved placement will be retried when you reopen the studio.';
}
function register(instance,label){
  objects.push(instance);
  const select=el('.objects');select.add(new Option(label));select.selectedIndex=objects.length-1;
}
async function add(entry,file,pose){
  if(objects.length>=24)throw Error('This studio holds 24 objects.');
  const mesh=await flintViewer.loadModel(file,{fitSize:1});
  pose??={id:entry.id,x:objects.length*.35,z:0,scale:1,yaw:0,clip:mesh.clips[0]||''};
  const instance={mesh,pose};
  try{place(instance)}catch(err){mesh.remove();throw err}
  register(instance,entry.name);sync();
}
el('.add').onclick=async()=>{
  const button=el('.add');button.disabled=true;
  try{const asset=await chooseAsset();if(asset){await add(asset.entry,asset.file);save()}}catch(err){out.textContent=err.message}finally{button.disabled=false}
};
el('.objects').onchange=sync;
for(const field of fields)el('.'+field).onchange=e=>{
  if(!e.target.checkValidity()||!Number.isFinite(e.target.valueAsNumber)){sync();return}
  const o=objects[el('.objects').selectedIndex];o.pose[field]=e.target.valueAsNumber;place(o);sync();save();
};
el('.clips select').onchange=e=>{const o=objects[el('.objects').selectedIndex];o.pose.clip=e.target.value;place(o);save()};
el('.remove').onclick=()=>{const select=el('.objects'),i=select.selectedIndex;objects.splice(i,1)[0].mesh?.remove();select.remove(i);sync();save()};
async function start(){
  try{
    const saved=JSON.parse(localStorage.getItem(key)||'[]');
    if(!Array.isArray(saved)||saved.length>24)throw Error('Invalid studio layout.');
    let unavailable=0;
    for(const pose of saved){
      let entry;
      try{
        entry=await getEntry(pose.id);const file=await getFile(pose.id);
        if(!entry||!file)throw Error('Missing asset');
        await add(entry,file,pose);
      }catch{
        register({mesh:null,pose},(entry?.name||'Object '+(objects.length+1))+' (unavailable)');
        unavailable++;
      }
    }
    sync();
    if(unavailable)out.textContent=unavailable+' unavailable. Their placements are saved. Reopen the studio to retry.';
  }catch(err){storageReadable=false;out.textContent='Could not restore this layout. '+err.message}
  el('.add').disabled=false;
}
if(window.flintViewer)start();else window.addEventListener('flint-ready',start,{once:true});
