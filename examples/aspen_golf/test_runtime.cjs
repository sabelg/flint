// Paired behavior and full-resolution image regression. No readbacks in the
// timed runs. Both implementations use the same field pages and camera clock.
const {chromium}=require('playwright'),assert=require('node:assert/strict');
const fs=require('node:fs'),path=require('node:path');
const out=path.resolve(__dirname,'../../build/golf/runtime');
fs.mkdirSync(out,{recursive:true});
(async()=>{
 const b=await chromium.launch({headless:false,executablePath:process.env.CHROME||'/usr/bin/google-chrome',
   args:['--window-position=-2600,-1800','--disable-backgrounding-occluded-windows']});
 try{
   const base=new URL(process.env.URL||'http://127.0.0.1:8737/');
   for(const touch of [false,true]){
     const p=await b.newPage({viewport:touch?{width:390,height:844}:{width:1280,height:760},isMobile:touch,hasTouch:touch,deviceScaleFactor:touch?2:1});
     const errors=[];p.on('pageerror',e=>errors.push(e.message));p.on('console',m=>{if(m.type()==='error')errors.push(m.text())});
     const url=new URL(base);url.searchParams.set('benchmark','1');await p.goto(url.href);
     await p.waitForSelector('#start-benchmark');
     const result=await p.evaluate(async()=>{
       const a=aspen,r=a.renderer,c=document.getElementById('stage'),dest=document.createElement('canvas');
       dest.width=c.width;dest.height=c.height;const ctx=dest.getContext('2d',{willReadFrequently:true});
       const stats={frames:0,probes:0,maxError:0,pairs:0,peak:0,unequal:0,failures:[],size:[c.width,c.height]};
       function compare(x,y,key){
         if(Object.is(x,y))return;
         if(!Number.isFinite(x)||!Number.isFinite(y)||Math.abs(x-y)>1e-8)throw Error(key+' '+x+' versus '+y);
         stats.maxError=Math.max(stats.maxError,Math.abs(x-y));
       }
       function trace(v,mode){
         a.selectRuntime(mode);a.jump(v);const data=[];
         a.keys.add('KeyW');a.keys.add('ArrowRight');
         for(let i=0;i<40;i++){
           if(i===9)a.keys.add('ShiftLeft');
           if(i===16)a.keys.add('KeyA');
           if(i===30){a.keys.clear();a.stick[0]=.31;a.stick[1]=-.78}
           a.move([1/120,1/60,1/30,.065][i%4]);
           data.push(...a.loc,a.yaw,a.pitch,a.feet,a.support(a.loc[0],a.loc[2],a.feet));
         }
         return data;
       }
       for(const [id,v] of a.areas){
         const js=trace(v,'js'),wasm=trace(v,'wasm');
         js.forEach((x,i)=>compare(x,wasm[i],id+' trace '+i));
         stats.frames+=40;
       }
       function probes(mode){
         a.selectRuntime(mode);const data=[];
         for(let i=0;i<16000;i++){
           const x=(i*153.157)%1322-293,z=(i*713.579)%1320-548;
           data.push(a.support(x,z,a.height(x,z)));
         }
         for(let i=0;i<a.scene.boxes.length;i+=8){
           const q=a.scene.boxes;
           data.push(a.support(q[i],q[i+2],q[i+1]));
         }
         return data;
       }
       const js=probes('js'),mojo=probes('wasm');stats.probes=js.length;
       js.forEach((x,i)=>compare(x,mojo[i],'support '+i));
       function image(mode,v,j){
         a.selectRuntime(mode);a.jump(v);a.stick[1]=1;
         for(let i=0;i<10+j*6;i++){a.look(v[5]+Math.sin(i*.12),v[6]+.12*Math.sin(i*.34));a.move(1/60)}
         a.look(v[5]+[0,.72,-.95,1.8][j],v[6]+[0,.07,-.16,.1][j]);a.draw();
         ctx.drawImage(c,0,0);
         const data=ctx.getImageData(0,0,c.width,c.height).data;
         return {data,planes:r.mirrors.planes.map(p=>[p.id,p.area,...p.rect]).flat()};
       }
       for(const id of ['0-0','0-5','0-6','0-13','0-15','0-9','0-23','1-7','4-1','4-196','10-15','10-18']){
         const v=a.areas.get(id);a.jump(v);
         for(let i=0;i<8;i++){
           a.draw();await r.device.queue.onSubmittedWorkDone();await new Promise(requestAnimationFrame);
           if(i>=3&&!r.detail.pending)break;
         }
         for(let j=0;j<4;j++){
           const x=image('js',v,j),y=image('wasm',v,j);
           if(x.planes.length!==y.planes.length)throw Error(id+' water count');
           x.planes.forEach((f,k)=>compare(f,y.planes[k],id+' plane '+k));
           let peak=0,changed=0;
           for(let k=0;k<x.data.length;k++){
             const d=Math.abs(x.data[k]-y.data[k]);if(d)changed++;if(d>peak)peak=d;
           }
           stats.peak=Math.max(peak,stats.peak);stats.unequal+=changed;stats.pairs++;
           if(peak>1)stats.failures.push({id,j,peak,changed});
         }
       }
       if(r.detail.errors)throw Error('Field data lost');
       return stats;
     });
     console.log(touch?'touch':'desktop',result);
     fs.writeFileSync(path.join(out,(touch?'touch':'desktop')+'-parity.json'),JSON.stringify(result,null,2));
     assert.deepEqual(errors,[]);assert.deepEqual(result.failures,[]);assert.equal(result.frames,541*40);
     await p.close();
   }
 }finally{await b.close()}
})().catch(e=>{console.error(e);process.exitCode=1});
