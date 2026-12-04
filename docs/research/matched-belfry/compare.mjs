const get=id=>document.getElementById(id);
const frames=90,order=['flint','three','three','flint','flint','three'];
let report;
async function trial(engine){
  const iframe=document.createElement('iframe');iframe.title=engine+' belfry scene';
  const ready=new Promise((resolve,reject)=>{
    const timeout=setTimeout(()=>reject(Error('The scene failed to load in 30 seconds.')),30000);
    iframe.onload=()=>{clearTimeout(timeout);resolve()};iframe.onerror=()=>{clearTimeout(timeout);reject(Error('Scene failed to load'))};
  });
  iframe.src='./'+engine+'.html?flintProbe&flintQuality=fixed';get('screen').replaceChildren(iframe);
  let canvas,onFrame;
  try{
    await ready;
    const child=iframe.contentWindow,end=performance.now()+30000;
    while(!child.benchReady){
      if(performance.now()>end)throw Error('The '+engine+' scene did not start.');
      await new Promise(r=>setTimeout(r,20));
    }
    canvas=child.document.querySelector('canvas');
    const gaps=[],initial=[canvas.width,canvas.height];let step=0,start=0;
    await new Promise((resolve,reject)=>{
      const timer=setTimeout(()=>{canvas.removeEventListener('flint-rendered',onFrame);reject(Error('No completed draw. Keep the page visible and try again.'))},40000);
      onFrame=()=>{
        const now=performance.now();
        if(document.hidden || canvas.width!==initial[0] || canvas.height!==initial[1]){
          clearTimeout(timer);canvas.removeEventListener('flint-rendered',onFrame);reject(Error('The viewport or visibility changed. Repeat with the phone in one orientation.'));return;
        }
        if(start)gaps.push(now-start);
        start=now;
        if(step===frames){clearTimeout(timer);canvas.removeEventListener('flint-rendered',onFrame);resolve();return}
        const angle=2*Math.PI*step++/(frames-1);
        child.benchView([6*Math.sin(angle),2.8,6*Math.cos(angle)],[0,1.3,0]);
      };
      canvas.addEventListener('flint-rendered',onFrame);
    });
    // Sample inside the drawing event before the non-preserved framebuffer is discarded.
    const image=await new Promise((resolve,reject)=>{
      const timer=setTimeout(()=>reject(Error('The last image was interrupted. Keep the page visible and retry.')),5000);
      canvas.addEventListener('flint-rendered',()=>{
      clearTimeout(timer);
      const copy=document.createElement('canvas');copy.width=canvas.width;copy.height=canvas.height;
      const ctx=copy.getContext('2d');
      if(engine==='three'){ctx.translate(copy.width,0);ctx.scale(-1,1)}
      ctx.drawImage(canvas,0,0);resolve(copy.toDataURL('image/png'));
    },{once:true});});
    const figure=document.createElement('figure'),img=new Image(),caption=document.createElement('figcaption');
    img.alt=engine+' final camera pose';img.src=image;caption.textContent=engine==='three'?'Three.js':'Flint';figure.append(img,caption);
    document.querySelector('.captures figure[data-engine="'+engine+'"]')?.remove();figure.dataset.engine=engine;document.querySelector('.captures').append(figure);
    const entries=[...child.performance.getEntriesByType('navigation'),...child.performance.getEntriesByType('resource')];
    gaps.sort((a,b)=>a-b);
    return {engine,readyMs:Math.round(child.benchReady),p95Ms:+gaps[Math.ceil(gaps.length*.95)-1].toFixed(2),
      buffer:initial,triangles:canvas.flintStats?.triangles??Number(canvas.dataset.triangles),
      encodedBodyBytes:entries.reduce((sum,item)=>sum+item.encodedBodySize,0),cachedResponses:entries.filter(e=>e.transferSize===0).length};
  }finally{if(canvas&&onFrame)canvas.removeEventListener('flint-rendered',onFrame);iframe.remove()}
}
get('run').onclick=async()=>{
  get('run').disabled=true;get('save').hidden=true;get('results').replaceChildren();document.querySelector('.captures').replaceChildren();
  report={browser:navigator.userAgent,devicePixelRatio,started:new Date().toISOString(),frames,trials:[]};
  try{
    for(const [i,engine] of order.entries()){get('status').textContent='Run '+(i+1)+' of '+order.length+' · '+engine;report.trials.push(await trial(engine))}
    const table=document.createElement('table');table.innerHTML='<tr><th>Renderer</th><th>First draw</th><th>95% frame interval</th></tr>';
    for(const result of report.trials){const row=table.insertRow();for(const v of [result.engine,result.readyMs+' ms',result.p95Ms+' ms'])row.insertCell().textContent=v}
    get('results').append(table);get('status').textContent='Complete. The report includes cache status, buffer dimensions and triangle counts.';
  }catch(e){report.error=e.message;get('status').textContent=e.message}
  finally{get('run').disabled=false;get('save').hidden=false}
};
get('save').onclick=()=>{const href=URL.createObjectURL(new Blob([JSON.stringify(report,null,2)],{type:'application/json'}));const a=document.createElement('a');a.href=href;a.download='flint-belfry-comparison.json';a.click();setTimeout(()=>URL.revokeObjectURL(href),3000)};
