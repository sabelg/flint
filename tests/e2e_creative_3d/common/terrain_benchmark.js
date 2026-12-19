async function benchmarkTerrain() {
  const report={};
  for (const variant of ["scalar","simd"]) {
    const mod=await WebAssembly.compileStreaming(fetch(variant+"/pcg_runtime.wasm"));
    const memory=new WebAssembly.Memory({initial:64,maximum:128});
    const env={memory,...flintWasmMathImports()};
    const ex=(await WebAssembly.instantiate(mod,{env})).exports;
    const ptr=Math.ceil(Number(ex.__heap_base.value)/64)*64;
    const times=[];
    for(let i=0;i<35;i++) {
      ex.flint_pcg_init(ptr,100+i);ex.flint_pcg_set_param(ptr,1,64);
      const t=performance.now();
      for(let k=0;k<4;k++)ex.flint_pcg_rows(ptr,0,64);
      if(i>=5)times.push((performance.now()-t)/4);
    }
    times.sort((a,b)=>a-b);report[variant]={median:times[15],p95:times[28]};
  }
  return report;
}
