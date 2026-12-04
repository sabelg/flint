// Files and catalog entries share one transaction. Selecting an entry always creates a scene instance.

async function transact(mode, operation){
  const db=await new Promise((resolve,reject)=>{
    const open=indexedDB.open('flint-asset-shelf',1);
    open.onupgradeneeded=()=>{open.result.createObjectStore('catalog',{keyPath:'id'});open.result.createObjectStore('files')};
    open.onsuccess=()=>resolve(open.result);open.onerror=()=>reject(open.error);
  });
  try{return await new Promise((resolve,reject)=>{
    const tx=db.transaction(['catalog','files'],mode);
    const result=operation(tx.objectStore('catalog'),tx.objectStore('files'));
    tx.oncomplete=()=>resolve(result?.result);tx.onabort=()=>reject(tx.error);
  })}finally{db.close()}
}
export const listAssets=()=>transact('readonly',catalog=>catalog.getAll());
export const getFile=id=>transact('readonly',(_,files)=>files.get(id));
export const getEntry=id=>transact('readonly',catalog=>catalog.get(id));

function measure(bytes){
  return new Promise((resolve,reject)=>{
    const worker=new Worker(new URL('./shelf-preview-worker.mjs',import.meta.url),{type:'module'});
    worker.onmessage=({data})=>{worker.terminate();if(data.error)reject(Error(data.error));else resolve(data.info)};
    worker.onerror=e=>{worker.terminate();reject(Error(e.message||'Could not measure this model.'))};
    worker.postMessage(bytes,[bytes]);
  });
}
export async function saveAsset(file,kind=0){
  if(!file || file.size>128*1024*1024)throw Error('Choose a GLB smaller than 128 MiB.');
  const bytes=await file.arrayBuffer(),digest=await crypto.subtle.digest('SHA-256',bytes);
  const id=Array.from(new Uint8Array(digest),b=>b.toString(16).padStart(2,'0')).join('');
  const found=await getEntry(id);if(found)return found;
  const entry={id,name:file.name,kind:[0,1,2].includes(kind)?kind:0,...await measure(bytes)};
  await transact('readwrite',(catalog,files)=>{files.put(file,id);return catalog.put(entry)});
  return entry;
}
export const shelfKinds=['Box','Rolling ball','Breakable rock'];
export const dimensions=d=>d.map(v=>Number((v*100).toFixed(1))).join(' × ')+' cm';

export async function chooseAsset(){
  const dialog=document.createElement('dialog');dialog.className='flint-library';
  dialog.innerHTML='<style>.flint-library{box-sizing:border-box;width:min(480px,94vw);max-height:82dvh;overflow:auto;background:#142725;color:#f7edd3;border:1px solid #9aab8f;border-radius:14px;padding:20px;font:16px/1.45 system-ui;z-index:1000}.flint-library::backdrop{background:#081512aa}.flint-library h2{font:28px Georgia;margin:0}.flint-library button{font:inherit;padding:8px;color:#172a25;background:#f4e5bc;border:0;border-radius:7px;cursor:pointer}.flint-library img{width:74px;height:66px;border-radius:6px}.flint-library .asset{margin:7px 0;width:100%;display:flex;align-items:center;gap:12px;text-align:left}.flint-library .asset span{overflow-wrap:anywhere;min-width:0}.flint-library small{display:block}.flint-library output{display:block;margin:8px 0}</style><h2>Asset shelf</h2><p>Keep a GLB on this device and use a copy in any scene.</p><button class="upload">Add GLB to shelf</button> <button class="close">Close</button><input type="file" accept=".glb,model/gltf-binary" hidden><output role="status"></output><div class="assets"></div>';
  document.body.append(dialog);dialog.showModal();
  let result=null;const thumbnails=[];
  const done=new Promise(resolve=>dialog.onclose=()=>{thumbnails.forEach(url=>URL.revokeObjectURL(url));dialog.remove();resolve(result)});
  const output=dialog.querySelector('output'),file=dialog.querySelector('input'),upload=dialog.querySelector('.upload');
  async function render(){
    const entries=await listAssets();const list=dialog.querySelector('.assets');list.replaceChildren();
    output.textContent=entries.length?'Choose an asset to place.':'Your shelf is empty. Add a GLB to begin.';
    for(const e of entries.sort((a,b)=>a.name.localeCompare(b.name))){
      const button=document.createElement('button');button.className='asset';
      const img=new Image();img.src=typeof e.thumb==='string'?e.thumb:URL.createObjectURL(e.thumb);if(e.thumb instanceof Blob)thumbnails.push(img.src);img.alt='';
      const info=document.createElement('span'),meta=document.createElement('small');
      meta.textContent=[dimensions(e.dims),shelfKinds[e.kind],e.grip?'Grip '+dimensions(e.grip):'Center grip',e.clips.length?e.clips.join(', '):'Static'].join(' · ');
      info.append(e.name,meta);button.append(img,info);list.append(button);
      button.onclick=async()=>{try{const file=await getFile(e.id);if(!file)throw Error('Missing local model. Add it again.');result={entry:e,file};dialog.close()}catch(err){output.textContent=err.message}};
    }
  }
  upload.onclick=()=>file.click();dialog.querySelector('.close').onclick=()=>dialog.close();
  file.onchange=async()=>{if(!file.files.length)return;upload.disabled=true;output.textContent='Reading model…';try{await saveAsset(file.files[0]);await render()}catch(err){output.textContent=err.message}finally{upload.disabled=false;file.value=''}};
  try{await render()}catch{output.textContent='Device storage is unavailable in this browser.'}
  return done;
}
