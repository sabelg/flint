// Observation stays on the participant's device until they copy the result.
export function startPlaytest(ui,read){
  const milestones=[],start=performance.now(),seen=new Set();
  const panel=document.createElement('details');
  panel.className='quest-study';panel.style.pointerEvents='auto';
  const summary=document.createElement('summary');summary.textContent='Playtest notes';panel.append(summary);
  const note=document.createElement('textarea');note.placeholder='Where did you hesitate?';note.setAttribute('aria-label',note.placeholder);
  const button=document.createElement('button');button.textContent='Copy playtest report';
  const result=document.createElement('output');panel.append(note,button,result);ui.querySelector('header').append(panel);
  const mark=name=>{if(!seen.has(name)){seen.add(name);milestones.push({event:name,seconds:Math.round((performance.now()-start)/100)/10})}};
  mark('Started');
  function sample(){
    if(document.hidden)return;
    if(Math.hypot(read(0),read(2))>.5)mark('Moved');
    if(read(25)>=0||read(311))mark('Lifted a weight');
    if(Math.hypot(read(0)+2,read(2)-7)<2)mark('Found plate');
    if(read(252)>0)mark('Lowered bridge');
    if(read(2)>12.1)mark('Reached far bank');
    if(read(252)===2){mark('Rang bell');clearInterval(timer)}
  }
  const timer=setInterval(sample,250);
  button.onclick=async()=>{const text=JSON.stringify({scene:'Bell Crossing',milestones,observation:note.value},null,2);try{await navigator.clipboard.writeText(text);result.textContent='Report copied.'}catch{note.value=text;note.select();result.textContent='Copy the selected report.'}};
  addEventListener('pagehide',()=>clearInterval(timer),{once:true});
}
