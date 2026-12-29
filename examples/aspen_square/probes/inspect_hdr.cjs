// Test-only hooks. No MAP_READ resource or copy flags in the shipped renderer.
module.exports=html=>{
  function inject(a,b){
    if(html.split(a).length!==2)throw Error('Unexpected HDR hook '+a);
    html=html.replace(a,()=>b);
  }
  inject('const usage=GPUTextureUsage.TEXTURE_BINDING|GPUTextureUsage.COPY_DST|',
    'const usage=GPUTextureUsage.COPY_SRC|GPUTextureUsage.TEXTURE_BINDING|GPUTextureUsage.COPY_DST|');
  inject('window.hotel={',`window.inspectMirror=i=>{
    if(!vanity.length)throw Error('No mirror locations');
    const [x,y,z]=vanity[(37*i)%vanity.length];
    look([x+(i%2?1.52:-1.52),y+.13,z-.32],[x,y,z+.04]);
  };
  window.inspectHDR=async()=>{
    const d=gpu.device,t=main.color;
    if(t.format!=='rgba16float')throw Error('Expected HDR');
    const row=8*main.w,pitch=Math.ceil(row/256)*256;
    const encoder=d.createCommandEncoder();
    const buf=d.createBuffer({size:pitch*main.h,usage:GPUBufferUsage.MAP_READ|GPUBufferUsage.COPY_DST});
    encoder.copyTextureToBuffer({texture:t.handle},{buffer:buf,bytesPerRow:pitch},[main.w,main.h]);
    d.queue.submit([encoder.finish()]);
    try{
      await buf.mapAsync(GPUMapMode.READ);
      const bytes=new Uint16Array(buf.getMappedRange()),copy=new Uint16Array(row/2*main.h);
      for(let i=0;i<main.h;i++)copy.set(bytes.subarray(i*pitch/2,(i*pitch+row)/2),i*row/2);
      return copy;
    }finally{buf.unmap();buf.destroy()}
  };
  window.inspectCulling=async()=>{
    const filtered=draws.filter(b=>b.filteredVAO);
    if(!filtered.length)return null;
    const d=gpu.device,encoder=d.createCommandEncoder();
    const args=d.createBuffer({size:20*filtered.length,usage:GPUBufferUsage.MAP_READ|GPUBufferUsage.COPY_DST});
    for(const [i,b] of filtered.entries())encoder.copyBufferToBuffer(b.visibilityArgs,0,args,20*i,20);
    d.queue.submit([encoder.finish()]);
    try{
      await args.mapAsync(GPUMapMode.READ);
      const words=new Uint32Array(args.getMappedRange());
      let tested=0,kept=0;
      for(const [i,b] of filtered.entries()){
        const [n,count,start,base,offset]=words.subarray(i*5,i*5+5);
        if(n!==b.ni||count>b.count||start!==(b.offset||0)/4||base||offset)throw Error('Bad indirect arguments');
        tested+=b.count;kept+=count;
      }
      return {tested,kept};
    }finally{args.unmap();args.destroy()}
  };
  window.hotel={`);
  return html;
};
