// Capture unmodified frame buffers for thumbnails and a four-view feature matching exercise.
const {chromium}=require('playwright'),fs=require('node:fs'),path=require('node:path');
const {pathToFileURL}=require('node:url');
const out=path.resolve(process.argv[2]),refs=path.join(out,'plates');
const sharp=require('sharp');
(async()=>{
  fs.mkdirSync(refs,{recursive:true});
  const b=await chromium.launch({headless:!process.env.DISPLAY,executablePath:process.env.CHROME||'/usr/bin/google-chrome',
    args:['--window-position=-2600,-1800','--ignore-gpu-blocklist','--disable-backgrounding-occluded-windows','--disable-renderer-backgrounding']});
  try{
    const p=await b.newPage({viewport:{width:1360,height:810}});
    p.on('pageerror',e=>console.error(e));
    await p.goto(pathToFileURL(path.join(out,'RainRoom.html')).href+'?capture');
    await p.waitForFunction(()=>window.rain);
    for(let k=0;k<9;k++){
      const data=await p.evaluate(n=>{rain.go(n);rain.render(5);return document.querySelector('canvas').toDataURL()},k);
      fs.writeFileSync(path.join(out,'view'+k+'.png'),Buffer.from(data.split(',')[1],'base64'));
    }
    await p.setViewportSize({width:960,height:640});
    const cams={west:[-2.66,1.4,2.65],centre:[-1.36,1.6,2.86],east:[-.16,1.53,2.55],test:[-.81,1.81,2.23]};
    for(const [name,eye] of Object.entries(cams)){
      const data=await p.evaluate(xyz=>{
        resize();pos=xyz;yaw=0;pitch=0;zoom=.5/Math.tan(.474);
        render(5);return canvas.toDataURL()
      },eye);
      await sharp(Buffer.from(data.split(',')[1],'base64')).jpeg({quality:94,chromaSubsampling:'4:4:4'}).toFile(path.join(refs,name+'.jpg'));
    }
    if(await p.evaluate(()=>rain.gl.getError()))throw Error('WebGL capture failed');
    console.log('Captured nine views and four independent reference plates');
  }finally{await b.close()}
})().catch(e=>{console.error(e);process.exitCode=1});
