// Compare all common-room views without overlays. Save images and report the closest pair.
const {chromium}=require('playwright');
const {pathToFileURL}=require('node:url');
const path=require('path'),fs=require('fs'),assert=require('node:assert/strict'),sharp=require('sharp');
const out=path.resolve(process.argv[2]||'../../build/aspen');
const origin=process.argv[3]||pathToFileURL(path.join(out,'AspenSquare.html')).href;
(async()=>{
 const b=await chromium.launch({headless:!process.env.DISPLAY,executablePath:process.env.CHROME||'/usr/bin/google-chrome',args:['--window-position=-2600,-1800','--ignore-gpu-blocklist','--disable-backgrounding-occluded-windows','--disable-renderer-backgrounding']});
 try{
 const page=await b.newPage({viewport:{width:832,height:520}});
 const errors=[];
 page.on('pageerror',e=>errors.push(e.message));
 await page.goto(origin+'?capture&day');
 await page.waitForFunction(()=>window.hotel);
   if(process.env.EXPECT_BACKEND)assert.equal(await page.evaluate(()=>hotel.backend),process.env.EXPECT_BACKEND);
 const rooms=await page.evaluate(()=>hotel.rooms.map(([[,y],r])=>({n:r[0],name:hotel.suiteName(r[0]),key:hotel.suiteKeys.get(r[0]),floor:1+Math.round(y/3.2),kind:document.querySelector('#room option[value="'+r[0]+'"]').dataset.kind})).sort((a,b)=>a.n-b.n));
 for(const id of ['n','key','name'])assert.equal(new Set(rooms.map(r=>r[id])).size,100);
 const dir=path.join(out,'suites');fs.mkdirSync(dir,{recursive:true});
 const raw=[],cells=[],checks=[],issues=[];
 for(const {n,name,key} of rooms){
   const [image,clear,gl]=await page.evaluate(n=>{
     hotel.visit(n);hotel.snapshot(5);const [x,,z]=hotel.pos;
     return [document.querySelector('#view').toDataURL('image/jpeg',.94).split(',')[1],hotel.clear(x,z),hotel.gl.getError()];
   },n);
   if(!clear||gl)issues.push({n,clear,gl});
   const pic=Buffer.from(image,'base64'),file=path.join(dir,n+'.jpg');fs.writeFileSync(file,pic);
   await sharp(pic).resize(624,390).webp({quality:84}).toFile(path.join(dir,n+'.webp'));
   const frame=await sharp(pic).resize(48,30).removeAlpha().raw().toBuffer();
   for(const t of raw){
     let total=0;
     for(let j=0;j<frame.length;j++)total+=Math.abs(frame[j]-t.frame[j]);
     checks.push({a:t.n,b:n,mae:Math.round(total/frame.length*100)/100});
   }
   raw.push({n,frame});
   const k=raw.length-1,x=k%5*400,y=Math.floor(k%25/5)*284;
   cells.push({input:await sharp(pic).resize(392,245).jpeg({quality:90}).toBuffer(),left:x,top:y});
   const caption='<svg width="392" height="36"><text x="6" y="24" font-family="DejaVu Sans" font-size="17" fill="#e9dec6">'+n+'    '+name+'</text></svg>';
   cells.push({input:Buffer.from(caption),left:x,top:y+245});
   if(k%25===24){
     await sharp({create:{width:1992,height:1420,channels:3,background:'#1f2627'}}).composite(cells).jpeg({quality:92}).toFile(path.join(out,'suites-'+(1+Math.floor(k/25))+'.jpg'));
     cells.length=0;
   }
 }
 checks.sort((a,b)=>a.mae-b.mae);
 const report={source:await page.evaluate(()=>hotel.batches.reduce((count,b)=>count+b.src.length/15,0)),rooms,frames:raw.length,pairs:checks.length,closest:checks.slice(0,15),issues,errors};
 fs.writeFileSync(path.join(out,'suite-review.json'),JSON.stringify(report,null,2));
 console.log(report.frames,'frames',report.pairs,'pairs',checks.slice(0,5),issues,errors);
 assert.equal(checks.length,4950);assert.ok(checks[0].mae>0);assert.deepEqual(issues,[]);assert.deepEqual(errors,[]);
 }finally{await b.close()}
})().catch(e=>{console.error(e);process.exitCode=1});
