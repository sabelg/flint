// Render matched views with and without spatial rejection. Keep both scene
// streams deterministic. A visibility speedup must not change a window view.
const {chromium}=require('playwright'),path=require('path'),fs=require('fs'),assert=require('node:assert/strict');
const {pathToFileURL}=require('url');
const out=path.resolve(process.argv[2]||'../../build/aspen');
const origin=process.argv[3]||pathToFileURL(path.join(out,'AspenSquare.html')).href;
(async()=>{
 const b=await chromium.launch({headless:!process.env.DISPLAY,executablePath:process.env.CHROME||'/usr/bin/google-chrome',args:['--window-position=-2600,-1800','--ignore-gpu-blocklist','--disable-backgrounding-occluded-windows','--disable-renderer-backgrounding']});
 const report=[],errors=[];
 try{
 for(const mobile of [false,true]){
  const reference=[];
  for(const enabled of [false,true]){
   const p=await b.newPage({viewport:mobile?{width:316,height:580}:{width:624,height:390},isMobile:mobile,hasTouch:mobile});
   p.on('pageerror',err=>errors.push(err.message));
   await p.goto(origin+'?capture&day'+(enabled?'':'&unculled'));
   await p.waitForFunction(()=>window.hotel);
   const order=await p.evaluate(()=>[...hotel.shots.keys(),...hotel.rooms.map(r=>r[1][0])]);
   assert.equal(order.length,128);
   for(const id of order){
    const frame=await p.evaluate(async id=>{
     const h=hotel,g=h.gl;
     if(id>=100)h.visit(id);else h.go(id);
     h.render(5);
     const raw=new Uint8Array(g.drawingBufferWidth*g.drawingBufferHeight*4);
     await g.readPixels(0,0,g.drawingBufferWidth,g.drawingBufferHeight,g.RGBA,g.UNSIGNED_BYTE,raw);
     let sample='';
     for(let i=0;i<raw.length;i+=28)sample+=String.fromCharCode(raw[i],raw[i+1],raw[i+2]);
     return {sample:btoa(sample),...h.visibility,tris:h.triangles,maps:h.materialSize,gl:g.getError()};
    },id);
    assert.equal(frame.gl,0);assert.equal(frame.maps,mobile?512:1024);
    const pix=Buffer.from(frame.sample,'base64');delete frame.sample;
    if(!enabled){reference[id]={...frame,pix};continue}
    const old=reference[id];let changed=0,total=0,peak=0;
    for(let i=0;i<pix.length;i++){
     const d=Math.abs(old.pix[i]-pix[i]);
     if(d>5)changed++;
     total+=d;peak=Math.max(peak,d);
    }
    report.push({id,mobile,...frame,original:old.tris,peak,error:total/pix.length,changed:changed/pix.length});
   }
   await p.close();
  }
  const rows=report.filter(r=>r.mobile===mobile),sum=k=>rows.reduce((s,r)=>s+r[k],0);
  console.log(mobile?'touch':'desktop',rows.length,'triangles',sum('original'),sum('tris'),'largest differences',rows.sort((a,b)=>b.error-a.error).slice(0,3));
 }
 fs.writeFileSync(path.join(out,'visibility.json'),JSON.stringify({report,errors},null,2));
 assert.equal(report.length,256);
 assert.deepEqual(errors,[]);
 assert.ok(report.every(r=>r.error<.15&&r.changed<.004),'Inspect mismatches in visibility.json');
 }finally{await b.close()}
})().catch(e=>{console.error(e);process.exitCode=1});
