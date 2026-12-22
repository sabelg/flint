// In-memory timing hooks for profile_gpu_stages.cjs. Restrict marks to the
// full camera, since lamps reuse prepare() under a different projection.
module.exports=html=>{
  const hook=(from,to)=>{
    if(html.split(from).length!==2)throw Error('Unexpected preparation hook '+from);
    html=html.replace(from,()=>to);
  };
  hook('  const c=lastCull;',`  if(window.rec&&!lamp)window.phase('prepare');
  const c=lastCull;`);
  hook('  if(!lamp)packed.begin(eye,plane??0,.235);',`  if(!lamp&&window.rec)window.rec.rebuild=true;
  if(!lamp)packed.begin(eye,plane??0,.235);`);
  hook('    const {src,indices,far}=b;let count=0,coarse=0;',`    if(!lamp&&window.rec)window.phase('candidate');
    const {src,indices,far}=b;let count=0,coarse=0;`);
  hook('    if(!retainBuffers)packed.invalidate(b);',`    if(window.rec)window.phase('pack');
    if(!retainBuffers)packed.invalidate(b);`);
  hook('  if(lamp)return;\n  for(const b of draws)if(b.count){',`  if(lamp)return;
  if(window.rec)window.phase('upload');
  for(const b of draws)if(b.count){`);
  hook('    triangles+=b.ni*b.count/3;\n  }\n}',`    triangles+=b.ni*b.count/3;
  }
  if(window.rec)window.phase('prepare');
}`);
  if(html.includes('    if(secondary){\n      const clip=')){
    hook('    if(secondary){\n      const clip=',`    if(secondary){
      if(window.rec)window.phase('reflectFilter');
      const clip=`);
    hook('        reflectionStats.rejected+=(b.count-n)*b.ni/3;\n      }',`        reflectionStats.rejected+=(b.count-n)*b.ni/3;
      }
      if(window.rec)window.phase('reflectionRange');`);
  }
  return html;
};
