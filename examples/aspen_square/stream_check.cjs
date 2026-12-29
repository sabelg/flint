// Test uncached hallway approaches, rapid reversals and corrupt downloads.
// Run against the HTTP edition. This deliberately introduces 120 ms of latency.
const {chromium}=require('playwright');
const path=require('node:path'),fs=require('node:fs'),assert=require('node:assert/strict');
const out=path.resolve(process.argv[2]),url=process.argv[3];
if(!url)throw Error('usage: stream_check.cjs OUT http://127.0.0.1:PORT/');
(async()=>{
 const browser=await chromium.launch({headless:!process.env.DISPLAY,executablePath:process.env.CHROME||'/usr/bin/google-chrome',
   args:['--window-position=-2600,-1800','--ignore-gpu-blocklist','--disable-backgrounding-occluded-windows','--disable-renderer-backgrounding']});
 const results=[],errors=[];
 try{
  for(const mobile of [false,true]){
   const p=await browser.newPage({viewport:mobile?{width:565,height:1223}:{width:1920,height:1080},isMobile:mobile,hasTouch:mobile});
   p.on('pageerror',e=>errors.push(e.message));
   let corrupt=0;
   await p.route('**/detail-*.bin',async route=>{
     const name=new URL(route.request().url()).pathname.split('/').at(-1);
     await new Promise(r=>setTimeout(r,120));
     if(name.startsWith('detail-404.')&&!corrupt){
       const bytes=fs.readFileSync(path.join(out,'stream',name));
       bytes[bytes.length-1]^=1;corrupt++;
       return route.fulfill({body:bytes,contentType:'application/octet-stream'});
     }
     await route.continue();
   });
   await p.goto(url+'?capture&fixed&day');
   await p.waitForFunction(()=>window.hotel,null,{timeout:60000});
   const row=await p.evaluate(async()=>{
     const h=window.hotel,s=h.roomStream;
     if(!s||!globalThis.crypto?.subtle)throw Error('need localhost or HTTPS with SHA-256');
     const frame=()=>new Promise(r=>requestAnimationFrame(r));
     const sleep=ms=>new Promise(r=>setTimeout(r,ms));
     let canceled=0,peak=0;
     const watch=()=>{
       peak=Math.max(peak,s.requests.size);
       for(const job of s.requests.values()){
         if(job.watched)continue;
         job.watched=true;
         job.signal.addEventListener('abort',()=>canceled++,{once:true});
       }
     };
     function render(){
       h.render(5);watch();
       if(h.gl.isContextLost()||h.gl.getError())throw Error('GL error');
     }
     const [[x,y,z],[n,depth]]=h.rooms.find(r=>r[1][0]===215),sign=Math.sign(depth);
     if(s.loaded.has(n))throw Error('expected a cold approach');
     // Approach the doorway at 2 m/s. Turn back and re-enter before leaving this floor.
     let requested=false,available=false,arrived=0;
     const start=performance.now();
     for(let i=0;i<=60;i++){
       const offset=(i<=36?i:72-i)/15-1.5;
       const eye=[x,y+1.6,z+sign*offset];
       h.look(eye,[x+Math.sin(i*.17)*.4,y+1.5,eye[2]+(i<=36?1:-1)*sign*1.5]);
       render();
       if(s.requests.has(n))requested=true;
       if(!available&&s.loaded.has(n)){available=true;arrived=performance.now()-start}
       if(offset>=0&&!s.loaded.has(n))throw Error('cold crossing missed the room deadline');
       await frame();
     }
     // Warp across floors without waiting between requests. Only the final pages should be required.
     for(const target of [110,318,110,215,318]){
       if(!h.visit(target))throw Error('missing suite');
       render();await sleep(12);
     }
     if(!await h.detailReady()||!s.loaded.has(318))throw Error('failed to settle after reversal');
     if(s.stats.failures)throw Error('unexpected network failure');
     // An invalid response must leave the shell usable. Retrying it should restore the room.
     h.visit(404);render();
     if(await h.detailReady()||s.loaded.has(404)||s.stats.failures!==1)throw Error('damaged page was accepted');
     render();await sleep(2050);
     if(!await h.detailReady()||!s.loaded.has(404))throw Error('retry failed');
     render();
     return {requested,available,arrived,canceled,peak,capacity:s.capacity,stats:s.stats};
   });
   assert.ok(row.requested&&row.available&&row.canceled>0&&row.peak<=3);
   assert.equal(row.capacity,mobile?6:10);
   assert.ok(row.stats.peak<=row.capacity);
   assert.equal(corrupt,1);
   results.push({mobile,...row});
   console.log('PASS',mobile?'touch':'desktop',row);
   await p.close();
  }
  assert.deepEqual(errors,[]);
  fs.writeFileSync(path.join(out,'cold-stream.json'),JSON.stringify({addedDelayMs:120,expectedFailuresPerRun:1,results,errors},null,2)+'\n');
 } finally{await browser.close()}
})().catch(e=>{console.error(e);process.exitCode=1});
