// Usage: node check_visibility_ahead.cjs OUTPUT http://127.0.0.1:PORT/
// Validate against the scalar filter while room records are loaded and evicted.
// No timing assertions here. The reference path intentionally does double work.
const {chromium}=require('playwright');
const fs=require('node:fs'),path=require('node:path'),assert=require('node:assert/strict');
const [out,base]=process.argv.slice(2);
(async()=>{
  fs.mkdirSync(out,{recursive:true});
  const browser=await chromium.launch({headless:false,executablePath:process.env.CHROME||'/usr/bin/google-chrome',
    args:['--window-position=-2800,-1800','--disable-renderer-backgrounding','--disable-backgrounding-occluded-windows']});
  const results=[],errors=[];
  try{
    for(const [mode,width,height] of [['desktop',960,540],['touch',390,844],['landscape',844,390]]){
      const mobile=mode!=='desktop';
      const page=await browser.newPage({viewport:{width,height},isMobile:mobile,hasTouch:mobile});
      page.on('pageerror',e=>errors.push(e.message));
      await page.goto(new URL('?fixed&capture&strictGpu&validateFilter&'+(process.env.OPTIONS||'')+'&'+(mode==='touch'?'winter':'day'),base).href);
      await page.waitForFunction(()=>!!window.hotel,null,{timeout:60000});
      const stats=await page.evaluate(async()=>{
        const h=window.hotel,g=h.gl;
        if(h.backend!=='webgpu'||!h.roomStream)throw Error('Use the streamed WebGPU edition');
        const ids=[...h.suiteKeys.keys()].sort((a,b)=>a-b);
        for(let i=0;i<ids.length;i++){
          // Alternate wings and floors. A late worker packet or stale GPU
          // record after an eviction must never determine the next view.
          const id=ids[(i*37)%ids.length];
          h.visit(id);
          if(!await h.detailReady())throw Error('Missing suite '+id);
          const a=h.pos.slice(),yaw=h.yaw;
          for(const delta of [0,.058,.087,.151,-.56]){
            h.look(a,[a[0]+Math.sin(yaw+delta),a[1]-.08,a[2]-Math.cos(yaw+delta)]);
            h.render(5+delta);
            if(delta===0||delta===.151)await g.drain();
          }
          if(g.isContextLost()||h.rendering.moving||h.rendering.reused)throw Error('Rendering changed');
        }
        await g.drain();await g.warmVariants();
        return {suites:ids.length,ahead:h.delivery.visibilityAhead,uploads:h.delivery.uploads,
          stream:h.roomStream.stats,variantFailures:g.stats.variantFailures,occlusionCandidates:g.stats.occlusionCandidates||0};
      });
      const options=new URLSearchParams(process.env.OPTIONS||'');
      if(options.has('hiz'))assert.ok(stats.occlusionCandidates>0);
      if(options.has('hiz')||options.get('instances')==='ids')assert.equal(stats.uploads.instanceMode,'ids');
      assert.equal(stats.suites,100);assert.ok(stats.uploads.validated>0);
      assert.ok(stats.ahead.hits>0&&stats.ahead.misses>0&&!stats.ahead.disabled);
      assert.equal(stats.stream.failures,0);assert.equal(stats.variantFailures,0);assert.deepEqual(errors,[]);
      results.push({mode,...stats});console.log('PASS',mode,stats.suites,stats.uploads.validated,stats.ahead.hits);
      fs.writeFileSync(path.join(out,'visibility.json'),JSON.stringify({results,errors},null,2));
      await page.close();
    }
  }finally{await browser.close()}
})().catch(e=>{console.error(e);process.exitCode=1});
