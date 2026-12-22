// Compare moving frames with just the sight-line rejection switched on/off.
// Test arrivals, looking out of the room, sliding doors and both gallery wings.
const {chromium}=require('playwright'),path=require('path'),fs=require('fs'),assert=require('node:assert/strict');
const {pathToFileURL}=require('url');
const out=path.resolve(process.argv[2]||'../../build/aspen');
const origin=process.argv[3]||pathToFileURL(path.join(out,'AspenSquare.html')).href;
(async()=>{
 const b=await chromium.launch({headless:!process.env.DISPLAY,executablePath:process.env.CHROME||'/usr/bin/google-chrome',
   args:['--window-position=-2600,-1800','--ignore-gpu-blocklist','--disable-backgrounding-occluded-windows','--disable-renderer-backgrounding']});
 const report=[],errors=[];
 try{
 for(const mobile of [false,true]){
  const reference=new Map();
  for(const enabled of [false,true]){
   const p=await b.newPage({viewport:mobile?{width:316,height:580}:{width:624,height:390},isMobile:mobile,hasTouch:mobile});
   p.on('pageerror',err=>errors.push(err.message));
   await p.goto(origin+'?capture&day&auto'+(enabled?'':'&noportals'));
   await p.waitForFunction(()=>window.hotel);
   const order=await p.evaluate(()=>{
     const cases=[];
     hotel.rooms.forEach(([[x,y,z],[id,d]],idx)=>{
       const sign=Math.sign(d),e=y+1.6;
       cases.push([id,'arrival',...hotel.arrivals[idx]]);
       cases.push([id,'inside',[x,e,z+sign*1.41],[x+.12,e-.4,z-sign*2]]);
       if(id>=200)cases.push([id,'hall',[x-.52,e,z-sign*1.09],[x+.69,e-.21,z+sign*3]]);
     });
     for(const floor of [1,2,3])for(const x of [-34,-12,-4.5,4.5,12,34])for(const sign of [-1,1]){
       const y=floor*3.2+1.6;
       cases.push([x,'wing'+floor+'/'+sign,[x,y,20.21],[x+sign*8,y-.55,20]]);
     }
     return cases.map(([id,tag,a,c])=>[id,tag,Array.from(a),Array.from(c)]);
   });
   for(const [id,tag,a,c] of order){
    const frame=await p.evaluate(async({a,c})=>{
     const h=hotel,g=h.gl;
     h.look(a,c);for(let i=0;i<3;i++)h.render(5);
     h.look([a[0]+.09,a[1],a[2]+.03],[c[0]-.17,c[1],c[2]+.07]);h.render(5);
     const raw=new Uint8Array(g.drawingBufferWidth*g.drawingBufferHeight*4);
     await g.readPixels(0,0,g.drawingBufferWidth,g.drawingBufferHeight,g.RGBA,g.UNSIGNED_BYTE,raw);
     let sample='';
     for(let i=0;i<raw.length;i+=44)sample+=String.fromCharCode(raw[i],raw[i+1],raw[i+2]);
     return {sample:btoa(sample),tris:h.triangles,moving:h.rendering.moving,gl:g.getError()};
    },{a,c});
    assert.equal(frame.gl,0);assert.ok(frame.moving);
    const pix=Buffer.from(frame.sample,'base64'),key=id+':'+tag;
    if(!enabled){reference.set(key,{tris:frame.tris,pix});continue}
    const old=reference.get(key);let changed=0,total=0,peak=0;
    for(let i=0;i<pix.length;i++){
     const d=Math.abs(old.pix[i]-pix[i]);
     if(d>5)changed++;
     total+=d;peak=Math.max(peak,d);
    }
    report.push({id,tag,mobile,tris:frame.tris,original:old.tris,peak,error:total/pix.length,changed:changed/pix.length});
   }
   await p.close();
  }
  const rows=report.filter(r=>r.mobile===mobile),sum=k=>rows.reduce((s,r)=>s+r[k],0);
  console.log(mobile?'touch':'desktop',rows.length,'triangles',sum('original'),sum('tris'),'worst difference',rows.sort((a,b)=>b.error-a.error)[0]);
 }
 fs.writeFileSync(path.join(out,'motion-visibility.json'),JSON.stringify({report,errors},null,2));
 assert.deepEqual(errors,[]);
 assert.equal(report.length,2*(200+69+36));
 assert.ok(report.every(r=>r.error<.15&&r.changed<.004),'Inspect mismatches in motion-visibility.json');
 console.log('PASS',report.length,'motion comparisons');
 }finally{await b.close()}
})().catch(e=>{console.error(e);process.exitCode=1});
