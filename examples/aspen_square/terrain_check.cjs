// Translate an elevated camera without turning it. A sky panorama would
// produce the same distant image. Save the paired views for visual inspection.
const {chromium}=require('playwright'),path=require('path'),fs=require('fs');
const assert=require('node:assert/strict'),sharp=require('sharp');
const out=path.resolve(process.argv[2]);
const url=process.argv[3]||require('node:url').pathToFileURL(path.join(out,'AspenSquare.html')).href;
(async()=>{
 const b=await chromium.launch({headless:!process.env.DISPLAY,executablePath:process.env.CHROME||'/usr/bin/google-chrome',args:['--window-position=-2600,-1800','--ignore-gpu-blocklist','--disable-backgrounding-occluded-windows','--disable-renderer-backgrounding']});
 const views=[],errors=[];
 const dir=path.join(out,'range');fs.mkdirSync(dir,{recursive:true});
 try{
   for(const mobile of [false,true]){
    const page=await b.newPage({viewport:mobile?{width:390,height:844}:{width:1120,height:700},isMobile:mobile,hasTouch:mobile});
    page.on('pageerror',e=>errors.push(e.message));
    await page.goto(url+'?capture&day');
    await page.waitForFunction(()=>window.hotel,null,{timeout:60000});
    const info=await page.evaluate(()=>hotel.terrain);
    assert.equal(info.triangles,mobile?98304:393216);
    assert.ok(info.conifers>5000);
    for(const season of ['summer','winter']){
     if(season==='winter')await page.evaluate(()=>{document.querySelector('#weatherToggle').click();if(!document.querySelector('#snowfall').hidden&&document.querySelector('#snowfall').textContent.includes('on'))document.querySelector('#snowfall').click()});
     for(const [name,x,z] of [['south',0,-1],['north',0,1],['west',1,0],['east',-1,0]]){
       const frames=[];
       for(const t of [-42,42]){
         const [pic,error]=await page.evaluate(({x,z,t})=>{
          const eye=[-z*t,64,x*t];
          hotel.look(eye,[eye[0]+x*800,130,eye[2]+z*800]);hotel.zoom=.594;hotel.snapshot(4);
          return [document.querySelector('#view').toDataURL('image/png').split(',')[1],hotel.gl.getError()];
         },{x,z,t});
         assert.equal(error,0);
         const frame=Buffer.from(pic,'base64');
         const stem=[mobile?'touch':'pc',season,name,t].join('-');
         await sharp(frame).jpeg({quality:93}).toFile(path.join(dir,stem+'.jpg'));
         frames.push(await sharp(frame).resize(280,180,{fit:'fill'}).removeAlpha().raw().toBuffer());
       }
       let changed=0,delta=0;
       // The central swath excludes near roofs and upper clouds.
       for(let j=64*280*3;j<107*280*3;j++){
         const d=Math.abs(frames[0][j]-frames[1][j]);delta+=d;
         if(d>6)changed++;
       }
       const n=43*280*3;
       const row={mobile,season,name,...info,mean:delta/n,fraction:changed/n};
       views.push(row);assert.ok(row.fraction>.024,JSON.stringify(row));
     }
    }
    await page.close();
   }
   fs.writeFileSync(path.join(out,'range.json'),JSON.stringify({views,errors},null,2));
   assert.deepEqual(errors,[]);
   console.log('PASS',views.length,'paired 3D landscape views',Math.min(...views.map(x=>x.fraction)).toFixed(3),'minimum changed fraction');
 }finally{await b.close()}
})().catch(e=>{console.error(e);process.exitCode=1});
