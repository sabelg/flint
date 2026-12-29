// Compare actual, presented color images. Use separate processes for driver flags.
const {chromium}=require('playwright'),fs=require('node:fs'),path=require('node:path'),assert=require('node:assert/strict'),sharp=require('sharp');
const [out,base,reference=base]=process.argv.slice(2);
const {pathToFileURL}=require('node:url');
async function collect(backend){
  const gpu=backend==='webgpu',exe=(gpu&&process.env.GPU_CHROME)||process.env.CHROME||'/usr/bin/google-chrome';
  const b=await chromium.launch({headless:false,executablePath:exe,args:['--window-position=-2600,-1800','--disable-backgrounding-occluded-windows','--disable-renderer-backgrounding']});
  const images=new Map(),errors=[];
  try{
    for(const mobile of [false,true]){
      const p=await b.newPage({viewport:mobile?{width:390,height:844}:{width:960,height:540},isMobile:mobile,hasTouch:mobile});
      p.on('pageerror',e=>errors.push(e.message));
      p.on('console',m=>{if(m.type()==='error')errors.push(m.text().slice(0,200))});
      const origin=gpu?base:reference;
      const url=new URL(origin.includes('://')?origin:pathToFileURL(path.resolve(origin)).href);
      url.search='?day&capture&fixed';
      if(!gpu)url.searchParams.set('flintBackend','webgl2');
      await p.goto(url.href);
      await p.waitForFunction(()=>!!window.hotel,null,{timeout:60000});
      assert.equal(await p.evaluate(()=>hotel.backend||(hotel.gl instanceof WebGL2RenderingContext?'webgl2':'unknown')),backend);
      for(const id of [0,3,215,2,17,418,1,20]){
        const result=await p.evaluate(async id=>{
          const h=hotel;
          if(id===418)document.querySelector('#weatherToggle').click();
          if(id>99)h.visit(id);else h.go(id);
          if(!await h.detailReady())throw Error('Missing room data');
          h.snapshot(5);
          const canvas=document.querySelector('#view');
          if(h.gl.isContextLost()||h.rendering.reused||h.rendering.width!==canvas.width)throw Error('Lost frame or reduced detail');
          return canvas.toDataURL().split(',')[1];
        },id);
        const frame=Buffer.from(result,'base64');
        const key=(mobile?'touch':'pc')+'-'+id;
        fs.writeFileSync(path.join(out,backend+'-'+key+'.png'),frame);
        images.set(key,await sharp(frame).removeAlpha().raw().toBuffer());
      }
      await p.close();
    }
    assert.deepEqual(errors,[]);
    return images;
  }finally{await b.close()}
}
(async()=>{
  fs.mkdirSync(out,{recursive:true});
  const ref=await collect('webgl2'),test=await collect('webgpu'),rows=[];
  for(const [key,a] of ref){
    const b=test.get(key);
    assert.equal(a.length,b.length);
    let diff=0,large=0,squared=0;
    for(let i=0;i<a.length;i++){
      const d=Math.abs(a[i]-b[i]);
      diff+=d;large+=d>20;squared+=d*d;
    }
    const row={key,mean:diff/a.length,rms:Math.sqrt(squared/a.length),over20:large/a.length};
    console.log(key,row.mean.toFixed(2),row.rms.toFixed(2),(row.over20*100).toFixed(2)+'%');rows.push(row);
  }
  fs.writeFileSync(path.join(out,'parity.json'),JSON.stringify(rows,null,2));
  assert.ok(rows.every(r=>r.mean<5&&r.over20<.04),'Inspect changed material or missing detail');
})().catch(e=>{console.error(e);process.exitCode=1});
