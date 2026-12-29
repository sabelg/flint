const {chromium}=require('playwright'),assert=require('node:assert/strict'),fs=require('node:fs');
(async()=>{
const browser=await chromium.launch({headless:false,executablePath:'/usr/bin/google-chrome',args:['--window-position=-2600,-1800','--disable-backgrounding-occluded-windows']});
try{
 const runs=[];
 for(const touch of [false,true]){
 const page=await browser.newPage({viewport:touch?{width:390,height:844}:{width:1280,height:760},deviceScaleFactor:touch?2:1,hasTouch:touch,isMobile:touch});
 const errors=[];page.on('pageerror',e=>errors.push(e.message));page.on('console',m=>{if(m.type()==='error')errors.push(m.text())});
 await page.goto((process.env.URL||'http://127.0.0.1:8737/')+'?clean&manual');await page.waitForFunction(()=>window.aspen);
 const res=await page.evaluate(async()=>{
   const a=aspen,m=a.renderer.mirrors,c=document.querySelector('#stage'),d=document.createElement('canvas');
   const g=d.getContext('2d',{willReadFrequently:true});
   const ids=['0-0','0-13','0-4','0-5','0-6','0-15','0-19','0-30','0-32','4-1','4-100','7-1','1-7','10-15','10-18'];
   const result={pairs:0,walkSteps:0,visible:0,peak:0,failures:[]};
   function sample(policy){
     m.mode=policy;a.draw();g.drawImage(c,0,0);return g.getImageData(0,0,d.width,d.height).data;
   }
   a.draw();d.width=c.width;d.height=c.height;
   for(let id of ids){
     const v=a.areas.get(id);a.jump(v);
     for(let j=0;j<8;j++){
       const h=v[5]+.89*Math.sin(.694*j),p=v[6]+.157*Math.sin(.483*j);
       a.look(h,p);if(!a.flying&&a.step(.047*Math.sin(h),-.047*Math.cos(h)))result.walkSteps++;
       const e=sample('auto');result.visible+=Number(m.required);const b=sample('always');result.pairs++;
       let peak=0,count=0;
       for(let i=0;i<e.length;i++){const err=Math.abs(e[i]-b[i]);if(err>peak)peak=err;if(err>1)count++}
       if(count)result.failures.push([id,j,count,peak]);result.peak=Math.max(peak,result.peak);
     }
     await new Promise(requestAnimationFrame);
   }
   return result;
 }); console.log(touch,res);assert(!errors.length);runs.push({touch,...res});await page.close();
 }
 const out=require('node:path').resolve(__dirname,'../../build/golf/refit');fs.mkdirSync(out,{recursive:true});
 fs.writeFileSync(out+'/motion.json',JSON.stringify(runs));assert.equal(runs[0].failures.length+runs[1].failures.length,0)
}finally{await browser.close()}
})().catch(e=>{console.error(e);process.exitCode=1})
