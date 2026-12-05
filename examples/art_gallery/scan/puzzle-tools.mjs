import {creatorTimer} from './puzzle-session.mjs';
export function setupPuzzleTools(editor,selectWeight,isCreator){
  const timer=isCreator?creatorTimer(editor):null;
  const scanner=document.querySelector('#quest-scanner'),frame=scanner.querySelector('iframe'),status=editor.querySelector('.quest-message');
  editor.querySelector('.choose-shelf').onclick=async()=>{
    try{const {chooseAsset}=await import('./asset-shelf.mjs');const asset=await chooseAsset();if(asset){selectWeight(asset.file,{kind:asset.entry.kind,metres:Math.max(...asset.entry.dims),kg:2});timer?.mode('shelf')}}catch(err){status.textContent=err.message}
  };
  editor.querySelector('.scan-rock').onclick=()=>{timer?.scan(true);frame.src='./scanner.html?puzzle=1';scanner.showModal()};
  scanner.querySelector('button').onclick=()=>scanner.close();
  scanner.onclose=()=>{timer?.scan(false);frame.removeAttribute('src')};
  window.addEventListener('message',e=>{
    if(e.origin!==location.origin || e.source!==frame.contentWindow || !scanner.open || e.data?.type!=='flint-puzzle-scan' || !(e.data.file instanceof File))return;
    selectWeight(e.data.file,null);timer?.mode('scan');scanner.close();
  });
  return timer;
}
