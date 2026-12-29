// Moving-camera smoke test. One synchronous completion read per series, on the local GPU.
const {chromium}=require('playwright'),path=require('path'),fs=require('fs');
const {pathToFileURL}=require('url');
const out=path.resolve(process.argv[2]||'../../build/aspen');
(async()=>{
 const b=await chromium.launch({headless:!process.env.DISPLAY,executablePath:process.env.CHROME||'/usr/bin/google-chrome',args:['--window-position=-2600,-1800','--ignore-gpu-blocklist','--disable-backgrounding-occluded-windows','--disable-renderer-backgrounding']});
 const result=[];
 try{
 for(const mobile of [false,true]){
   const p=await b.newPage({viewport:mobile?{width:390,height:844}:{width:1280,height:800},isMobile:mobile,hasTouch:mobile});
   await p.context().setOffline(true);
   await p.goto(pathToFileURL(path.join(out,'AspenSquare.html')).href+'?capture'+(process.env.SINGLE_PASS?'&singlepass':''));
   await p.waitForFunction(()=>window.hotel);
   const cases=await p.evaluate(()=>[...hotel.shots.keys(),...hotel.rooms.map(([,r])=>r[0])]);
   if(cases.length!==128||new Set(cases).size!==128)throw Error('Incomplete tour');
   for(const id of cases){
     const row=await p.evaluate(async({id,mobile})=>{
       const h=hotel,g=h.gl,buf=new Uint8Array(4),read=()=>g.readPixels(1,1,1,1,g.RGBA,g.UNSIGNED_BYTE,buf);
       const suite=id>=100;
       const [from,at]=suite?h.arrivals[h.rooms.findIndex(([,r])=>r[0]===id)]:h.shots[id],n=24;
       if(suite)h.visit(id);else h.go(id);
       for(let j=0;j<4;j++)h.render(j/24);
       await read();const t=performance.now();
       for(let j=0;j<n;j++){
         const u=j/n;
         // A short physical walk uses the same Mojo controller and contacts as the player.
         if(suite){
           h.navigate(1/60,1,.45*Math.sin(u*6.28),1.09);
           const eye=h.pos;
           h.look(eye,[at[0]-.59*u,at[1]+.147*u,at[2]+.328*u]);
         }else h.look([from[0]+.22*u,from[1],from[2]-.19*u],[at[0]-.61*u,at[1],at[2]]);
         h.render(4+u);
       }
       await read();const elapsed=performance.now()-t;
       return {mode:mobile?'touch emulation':'desktop',id,frames:n,size:[g.drawingBufferWidth,g.drawingBufferHeight],triangles:h.triangles,streamed:h.visibility.streamed,msPerFrame:+(elapsed/n).toFixed(2),error:g.getError()};
     },{id,mobile});
     result.push(row);console.log(row.mode,id,row.msPerFrame,row.triangles);
     if(row.error)throw Error('GL '+row.error);
   }
   const rows=result.filter(r=>r.id>=100&&r.mode===(mobile?'touch emulation':'desktop'));
   const times=rows.map(r=>r.msPerFrame).sort((a,b)=>a-b);
   console.log('Suite summary',mobile?'touch emulation':'desktop',times.length,'median ms',times[49],'p95 of case means',times[94]);
   await p.close();
 }
 fs.writeFileSync(path.join(out,process.env.SINGLE_PASS?'motionSingle.json':'motion.json'),JSON.stringify(result,null,2));
 }finally{await b.close()}
})().catch(e=>{console.error(e);process.exitCode=1});
