// Optional local photograph study. Adjust an inspection viewpoint without touching hotel geometry.
const {chromium}=require('playwright'),path=require('path'),fs=require('fs'),cp=require('child_process'),sharp=require('sharp');
const {pathToFileURL}=require('node:url');
const out=path.resolve(process.argv[2]);
(async()=>{
 const b=await chromium.launch({headless:!process.env.DISPLAY,executablePath:process.env.CHROME||'/usr/bin/google-chrome',args:['--window-position=-2600,-1800','--ignore-gpu-blocklist','--disable-backgrounding-occluded-windows']});
 try{
 const p=await b.newPage({viewport:{width:480,height:300}});
 await p.goto(pathToFileURL(path.join(out,'AspenSquare.html')).href+'?capture');
 await p.waitForFunction(()=>window.hotel);
 const plate=path.join(out,'reference.rgba'),sample=path.join(out,'render.rgba');
 fs.writeFileSync(plate,await sharp(process.argv[3]).resize(320,200).ensureAlpha().raw().toBuffer());
 const tests=[];
 for(const z of [.55,.64,.71,.79])for(const d of [3.12,3.38,3.61,3.9,4.25])for(const a of [.18,.217,.26]){
   let x=-24.55+d;
   const data=await p.evaluate(({x,a,z})=>{hotel.look([x,4.68,20],[x-10,4.68-a*10,20]);hotel.zoom=z;hotel.render(3);return document.querySelector('#view').toDataURL()}, {x,a,z});
   const pixels=await sharp(Buffer.from(data.split(',')[1],'base64')).resize(320,200).ensureAlpha().raw().toBuffer();fs.writeFileSync(sample,pixels);
   const r=JSON.parse(cp.execFileSync(path.join(out,'compare'),[sample,plate]));
   tests.push({x,a,z,error:r.global_rmse,delta:r.global_d_luma});
 }
 tests.sort((a,b)=>a.error-b.error);fs.writeFileSync(path.join(out,'hall-fit.json'),JSON.stringify(tests,null,2));console.log(tests.slice(0,3));
 } finally{await b.close()}
})().catch(e=>{console.error(e);process.exitCode=1});
