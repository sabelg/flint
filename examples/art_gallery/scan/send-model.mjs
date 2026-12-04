// A private invitation only grants permission to submit a model.
const token=new URLSearchParams(location.hash.slice(1)).get('invite');
let invitation=null;
try{invitation=sessionStorage.getItem('flint-inbox-invitation')}catch{}
if(token&&/^[A-Za-z0-9_-]{24,80}$/.test(token)){
  invitation=token;
  try{sessionStorage.setItem('flint-inbox-invitation',token)}catch{}
  history.replaceState(history.state,'',location.pathname+location.search);
}
export function setupModelTransfer(getResult){
  if(!invitation)return;
  const $=id=>document.getElementById(id);
  const panel=$('inboxPanel'),button=$('inboxSend'),dialog=$('inboxDialog'),submit=$('inboxSubmit'),status=$('inboxStatus');
  panel.hidden=false;
  let source=null,pending=false;
  function select(getBlob,name){
    if(pending)return;
    source=getBlob;$('inboxName').value=name.replace(/\.glb$/i,'');
    status.textContent='Only this model will be sent.';submit.disabled=false;
    dialog.showModal();
  }
  button.onclick=()=>select(getResult,'Flint model');
  $('inboxFile').onchange=e=>{
    const file=e.target.files[0];e.target.value='';
    if(file)select(()=>file,file.name);
  };
  $('inboxClose').onclick=()=>{if(!pending)dialog.close()};
  dialog.oncancel=e=>{if(pending)e.preventDefault()};
  submit.onclick=async()=>{
    if(pending||!source)return;
    pending=true;submit.disabled=$('inboxClose').disabled=true;status.textContent='Sending model…';
    try{
      const blob=await source();
      if(!blob||blob.size>16*1024*1024)throw Error('Choose a model up to 16 MB.');
      const name=$('inboxName').value.replace(/[^a-zA-Z0-9 _-]/g,'').trim().slice(0,60)||'model';
      const res=await fetch('/api/inbox',{method:'POST',headers:{'Content-Type':'model/gltf-binary','X-Flint-Key':invitation,'X-Flint-Name':name},body:blob});
      if(res.status!==202)throw Error(({403:'This invitation is no longer valid.',413:'Choose a GLB up to 16 MB.',422:'Choose a valid GLB model.',429:'The inbox is full. Please retry later.'})[res.status]||'The transfer service is unavailable. Keep your file and try again.');
      status.textContent='Queued for the ThinkStation. You can close this page.';
    }catch(e){status.textContent=e.message;submit.disabled=false}
    finally{pending=false;$('inboxClose').disabled=false}
  };
  return available=>{button.hidden=!available};
}
