// Independent eye-height and seated-height shots for inspecting silhouettes, materials and glancing light.
const {chromium}=require('playwright'),fs=require('fs'),path=require('path'),sharp=require('sharp');
const {pathToFileURL}=require('url');
const out=path.resolve(process.argv[2]);
const views=[
 [[-1.704,1.549,41.92],[.71,3.72,30.5],.828],
 [[.519,1.128,24.87],[5.14,1.192,24.593],.754],
 [[2.64,1.196,26.193],[4.334,.997,24.049],.898],
 [[-18.772,4.487,16.626],[-17.222,4.211,13.104],.924],
 [[-19.082,4.615,14.162],[-16.312,4.335,13.607],.944],
 [[-18.312,4.323,15.245],[-20.747,4.153,13.437],.797],
 [[-5.768,1.112,4.933],[-19.261,1.626,4.688],.818],
 [[-.294,1.411,10.112],[-10.648,1.998,2.372],.867],
 [[-8.27,1.69,41.02],[0,3.171,30.5],.912]
];
(async()=>{
 const b=await chromium.launch({headless:!process.env.DISPLAY,executablePath:process.env.CHROME||'/usr/bin/google-chrome',args:['--window-position=-2600,-1800','--ignore-gpu-blocklist','--disable-backgrounding-occluded-windows']});
 try{
 const page=await b.newPage({viewport:{width:1440,height:900}});
 page.on('pageerror',e=>console.error(e.message));
 await page.goto(pathToFileURL(path.join(out,'AspenSquare.html')).href+'?capture');
 await page.waitForFunction(()=>window.hotel);
 let images=[];
 for(const [i,config] of views.entries()){
   let data=await page.evaluate(([i,[p,t,z]])=>{
     if(i===6)document.querySelector('#light').click();
     if(i===8){document.querySelector('#light').click();document.querySelector('#weatherToggle').click()}
     hotel.look(p,t);hotel.zoom=z;
     if(hotel.snapshot)hotel.snapshot(3);else hotel.render(3);
     return document.querySelector('#view').toDataURL('image/jpeg',.972);
   },[i,config]);
   const pic=Buffer.from(data.split(',')[1],'base64');fs.writeFileSync(path.join(out,'lens'+i+'.jpg'),pic);
   images.push({input:await sharp(pic).resize(420).jpeg({quality:91}).toBuffer(),left:i%3*420,top:Math.floor(i/3)*264});
 }
 await sharp({create:{width:1260,height:792,channels:3,background:'#111'}}).composite(images).jpeg({quality:92}).toFile(path.join(out,'lenses.jpg'));
 console.log('GL',await page.evaluate(()=>hotel.gl.getError()));
 }finally{await b.close()}
})().catch(e=>{console.error(e);process.exitCode=1});
