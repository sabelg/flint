const {chromium}=require('playwright');
const path=require('path'),fs=require('fs'),sharp=require('sharp');
const {pathToFileURL}=require('node:url');
const out=path.resolve(process.argv[2]||'../../build/aspen');
(async()=>{
 const b=await chromium.launch({headless:!process.env.DISPLAY,executablePath:process.env.CHROME||'/usr/bin/google-chrome',args:['--window-position=-2600,-1800','--ignore-gpu-blocklist','--disable-backgrounding-occluded-windows','--disable-renderer-backgrounding']});
 try{
 const page=await b.newPage({viewport:{width:1280,height:800}});
 page.on('console',msg=>console.log(msg.type(),msg.text().slice(0,390)));page.on('pageerror',e=>console.error(e));
 await page.goto(pathToFileURL(path.join(out,'AspenSquare.html')).href+'?capture'+(process.env.WINTER?'&winter':''));
 await page.waitForFunction(()=>window.hotel||!document.querySelector('#failure').hidden,null,{timeout:24000});
 if(!await page.evaluate(()=>!!window.hotel))throw Error(await page.locator('#failure').innerText());
 let list=process.argv.slice(3).map(Number);if(!list.length)list=Array.from({length:await page.evaluate(()=>hotel.shots.length)},(_,i)=>i);
 let images=[];
 for(let k of list){
   let data=await page.evaluate(k=>{hotel.go(k);hotel.snapshot(5);return document.querySelector('#view').toDataURL('image/jpeg',.94)},k);
   let pic=Buffer.from(data.split(',')[1],'base64');fs.writeFileSync(path.join(out,'shot'+k+'.jpg'),pic);
   const n=images.length;images.push({input:await sharp(pic).resize(420).jpeg({quality:87}).toBuffer(),left:n%3*420,top:Math.floor(n/3)*264});
 }
 await sharp({create:{width:1260,height:264*Math.ceil(list.length/3),channels:3,background:'#111'}}).composite(images).jpeg({quality:89}).toFile(path.join(out,'sheet.jpg'));
 console.log('GL',await page.evaluate(()=>hotel.gl.getError()));
 }finally{await b.close()}
})().catch(e=>{console.error(e);process.exitCode=1});
