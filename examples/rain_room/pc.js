
// PC-only inputs. Drag-to-look remains available if the browser refuses pointer lock.
{
  $('views').before($('pcTools'));
  const panel=$('pcOptions'), lockable=typeof canvas.requestPointerLock==='function';
  const guide=document.querySelector('.guide');
  guide.insertAdjacentHTML('beforeend','<span id="lockHint"><span class="divider"></span><kbd>P</kbd> Mouse look</span>');
  const hint=$('lockHint');
  $('freeLook').hidden=hint.hidden=!lockable;
  $('pcFull').hidden=$('expand').hidden=!document.fullscreenEnabled;
  const notes=['Lower resolution and lighter reflections.','Sharper detail with moderate GPU use.','Up to 4K with finer shadows and reflections.'];
  function syncQuality(){
    Array.from($('presets').children).forEach((b,k)=>b.setAttribute('aria-pressed',String(k===quality)));
    $('qualityNote').textContent=notes[quality];
  }
  graphics.forEach((profile,k)=>{
    const b=document.createElement('button');b.textContent=profile.name;
    b.onclick=()=>{
      if(k===quality)return;
      quality=k;resize();bake();syncQuality();
      try{localStorage.setItem('rain-room.pc.quality',String(k))}catch{}
    };
    $('presets').append(b);
  });
  syncQuality();
  const speed=$('sensitivity');
  function speedChanged(){
    mouseSpeed=Number(speed.value)/100;$('speedLabel').textContent=speed.value+'%';
  }
  try{speed.value=localStorage.getItem('rain-room.pc.speed')||'100'}catch{}
  speedChanged();speed.oninput=speedChanged;
  speed.onchange=()=>{try{localStorage.setItem('rain-room.pc.speed',speed.value)}catch{}};
  $('display').onclick=()=>{
    const open=panel.hidden;
    menu(false);
    if(!open)return;
    if(document.pointerLockElement===canvas)document.exitPointerLock();
    document.body.classList.remove('quiet');
    controls.reset();panel.hidden=false;$('display').setAttribute('aria-expanded','true');
  };
  document.addEventListener('pointerdown',e=>{
    if(!panel.hidden&&!panel.contains(e.target)&&!$('display').contains(e.target))menu(false);
  },true);
  $('pcHide').onclick=()=>$('hide').click();
  $('pcFull').onclick=$('expand').onclick=()=>$('full').click();
  document.addEventListener('fullscreenchange',()=>{
    const active=Boolean(document.fullscreenElement),label=active?'Exit full screen':'Full screen';
    $('expand').setAttribute('aria-pressed',String(active));
    $('expand').setAttribute('aria-label',label);$('expand').title=label+' · F';
    $('pcFull').firstElementChild.textContent=label;
  });
  let timer;
  function notify(msg){
    $('pcStatus').textContent=msg;clearTimeout(timer);
    timer=setTimeout(()=>{$('pcStatus').textContent=''},2800);
  }
  const noLock=()=>notify('Mouse look unavailable. Drag to look around.');
  $('freeLook').onclick=async()=>{
    if(document.pointerLockElement===canvas){document.exitPointerLock();return}
    menu(false);controls.reset();canvas.focus({preventScroll:true});
    try{await canvas.requestPointerLock()}catch{noLock()}
  };
  document.addEventListener('pointerlockerror',noLock);
  document.addEventListener('pointerlockchange',()=>{
    const locked=document.pointerLockElement===canvas;
    controls.reset();
    hint.innerHTML=locked?'<span class="divider"></span><kbd>Esc</kbd> Release mouse':'<span class="divider"></span><kbd>P</kbd> Mouse look';
    if(locked)notify('Press Esc to release the mouse');
    else $('pcStatus').textContent='';
  });
  document.addEventListener('mousemove',e=>{
    if(document.pointerLockElement!==canvas)return;
    turn+=e.movementX*.0024*zoom*mouseSpeed;
    tilt-=e.movementY*.0024*zoom*mouseSpeed;
  });
  window.addEventListener('keydown',e=>{
    if(e.repeat||e.metaKey||e.altKey||e.ctrlKey)return;
    const k=e.key.toLowerCase();
    if(k==='f'&&document.fullscreenEnabled)$('expand').click();
    if(k==='p'&&lockable)$('freeLook').click();
    if(k==='g')$('display').click();
    if(k==='escape'&&document.pointerLockElement===canvas)document.exitPointerLock();
  });
}
