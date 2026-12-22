// Diagnostic only. Timestamp boundaries force store/load on a split render
// pass, so these samples are not comparable to the unsplit frame budget.
module.exports=html=>{
  const replace=(a,b)=>{
    if(html.split(a).length!==2)throw Error('Missing color probe hook '+a);
    html=html.replace(a,()=>b);
  };
  replace('    if(visible){\n      const shader=',`    if(visible){
      if(window.rec){
        const next=b.k===14||b.k===16?'cutouts':'winners';
        if(window.section!==next){gpu.endPass();window.phase(next)}
      }
      const shader=`);
  for(const [hook,section] of [['      // Keep translucent glass','residuals'],['      draw(true);','glass'],['      use(weather);','weather']]){
    replace(hook,"      if(window.rec){gpu.endPass();window.phase('"+section+"')}\n"+hook);
  }
  return html;
};
