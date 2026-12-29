// Compare the production reflection path with a forced, full-size layer
// for each of the two surveyed ponds. Only this test modifies the host.
const {chromium}=require('playwright');
const assert=require('node:assert/strict'),path=require('node:path'),fs=require('node:fs');
const output=path.resolve(__dirname,'../../build/golf/field');
fs.mkdirSync(output,{recursive:true});
(async()=>{
 const b=await chromium.launch({headless:false,executablePath:process.env.CHROME||'/usr/bin/google-chrome',
   args:['--window-position=-2600,-1800','--disable-backgrounding-occluded-windows']});
 const report=[];
 try{
 for(const touch of [false,true]){
   const page=await b.newPage({viewport:touch?{width:390,height:844}:{width:1280,height:760},deviceScaleFactor:touch?2:1,isMobile:touch,hasTouch:touch});
   const errors=[];
   page.on('pageerror',e=>errors.push(e.message));page.on('console',m=>{if(m.type()==='error')errors.push(m.text())});
   await page.route('**/app.js',async route=>{
     const response=await route.fetch(),src=await response.text();
     const anchor='const changed=planes.length';
     assert(src.includes(anchor));
     const probe=`if(mirrors.fixture){
        const wet=mirrors.stage!=='dry';
        const elevations=wet?[21,31]:[21];
        planes.splice(0,planes.length,...elevations.map(id=>({
          id,level:scene.water[(mirrors.fixture==='wrong'?21:id)*4-2],fade:1,rect:[0,0,1,1]})));
        if(mirrors.fixture==='reverse')planes.reverse();
      }`;
     await route.fulfill({response,body:src.replace(anchor,probe+anchor)});
   });
   const start=new URL(process.env.URL||'http://127.0.0.1:8737/');
   start.search='?view=10-15&manual&water=high';
   await page.goto(start.href);
   await page.waitForFunction(()=>window.aspen||!document.getElementById('status').innerText.includes('Preparing'));
   if(!await page.evaluate(()=>!!window.aspen))throw Error(await page.locator('#status').textContent());
   assert.equal(await page.locator('#water').inputValue(),'high');
   for(const stage of ['normal','dry','low','high','normal']){
     await page.locator('#explore').click();
     await page.locator('#water').selectOption(stage);
     assert(await page.locator('#guide').isHidden());
     const check=await page.evaluate(async()=>{
       const a=aspen,r=a.renderer,m=r.mirrors;
       const c=document.getElementById('stage'),d=document.createElement('canvas');
       d.width=c.width;d.height=c.height;
       const g=d.getContext('2d',{willReadFrequently:true});
       function sample(key){
         m.mode=key?'always':'auto';m.fixture=key;a.draw();g.drawImage(c,0,0);
         return g.getImageData(0,0,d.width,d.height).data;
       }
       await r.device.queue.onSubmittedWorkDone();
       const auto=sample(null);
       const planes=m.planes.map(p=>[p.id,p.level,p.fade,p.area]);
       function compare(img){
         let peak=0,pixels=0;
         for(let i=0;i<img.length;i+=4){
           const error=Math.max(...[0,1,2].map(j=>Math.abs(auto[i+j]-img[i+j])));
           if(error>1)pixels++;peak=Math.max(peak,error);
         }
         return {peak,pixels};
       }
       const ref=compare(sample('reference')),reverse=compare(sample('reverse')),wrong=compare(sample('wrong'));
       sample(null);
       return {stage:m.stage,area:m.stageArea,planes,ref,reverse,wrong,
         centerDry:Number.isFinite(a.support(794,154,a.height(794,154))),size:[d.width,d.height]};
     });
     console.log(touch?'portrait':'landscape',JSON.stringify(check));
     assert.equal(check.stage,stage);assert.equal(check.centerDry,stage==='dry');
     assert.equal(check.area===0,stage==='dry');
     assert.equal(check.planes.some(q=>q[0]===31),stage!=='dry');
     if(touch&&stage!=='dry')assert(check.planes.some(q=>q[0]===21));
     assert.equal(check.ref.pixels,0);assert.equal(check.reverse.pixels,0);
     if(stage!=='dry')assert(check.wrong.pixels>150);
     report.push({touch,...check});
     await page.evaluate(()=>document.body.classList.add('off'));
     await page.screenshot({path:path.join(output,(touch?'touch':'desktop')+'-'+stage+'.jpg'),quality:91});
     await page.evaluate(()=>document.body.classList.remove('off'));
   }
   const sizes=report.filter(q=>q.touch===touch).map(q=>q.area);
   assert(sizes[1]<sizes[2]&&sizes[2]<sizes[0]&&sizes[0]<sizes[3]&&sizes[0]===sizes[4]);
   assert.deepEqual(errors,[]);await page.close();
 }
 fs.writeFileSync(path.join(output,'pond.json'),JSON.stringify(report,null,2));
 }finally{await b.close()}
})().catch(e=>{console.error(e);process.exitCode=1});
