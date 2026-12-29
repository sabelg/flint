// Diagnostic variants only. Substitute only values provably constant for a draw.
module.exports=html=>{
 const sub=(before,after)=>{if(html.split(before).length!==2)throw Error(before);html=html.replace(before,()=>after)};
 sub('    gl.bindVertexArray(b.vao);','    if(gpu)gpu.batchKind=b.k;\n    gl.bindVertexArray(b.vao);');
 sub('    const d=this.device;\n    for(const key of [\'vs\',\'fs\']){',`    const d=this.device;
    if(name==='stage'||name==='visible')p.wgsl=p.fs;
    for(const key of ['vs','fs']){`);
 sub("    const key=[p.name,format,depth,test,this.depthWrite,this.compare,this.writes,blend,bias,mode].join('/');",`    const spec=window.testShader && p.wgsl;
    const material=spec&&p.name==='stage'?(blend?27:this.batchKind===16?30:this.batchKind===14?17:0):0;
    const constants=spec?['mirrorPass','compact','clay','reuseFloor','summer'].map(n=>p.values[4*p.slots[n]]):[];
    const key=[p.name,format,depth,test,this.depthWrite,this.compare,this.writes,blend,bias,mode,material,...constants].join('/');`);
 sub('      pipe=this.device.createRenderPipeline(desc);this.pipelines.set(key,pipe);',`      if(spec){
        let code=p.wgsl;
        for(const [i,u] of ['mirrorPass','compact','clay','reuseFloor','summer'].entries()){
          code=code.replaceAll('unnamed.flintValues['+p.slots[u]+'i][0u]',constants[i]?'1.0f':'0.0f');
        }
        if(material)code=code.replace(/m = i32\\(\\(_e\\d+ \\+ 0\\.5f\\)\\);/,'m = '+material+'i;');
        desc.fragment.module=this.device.createShaderModule({label:'test '+key,code});
      }
      pipe=this.device.createRenderPipeline(desc);this.pipelines.set(key,pipe);`.replaceAll('\\\\','\\'));
 return html.replace("const gpu=await FlintMaterialGPU.open","window.testShader=true;const gpu=await FlintMaterialGPU.open");
};
