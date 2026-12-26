// Check every pocket-door assembly in the packed model and capture hall elevations.
const {chromium}=require('playwright'),fs=require('fs'),path=require('path'),sharp=require('sharp'),assert=require('node:assert/strict');
const out=path.resolve(process.argv[2]);
const origin=process.argv[3]||require('node:url').pathToFileURL(path.join(out,'AspenSquare.html')).href;
(async()=>{
 const browser=await chromium.launch({headless:!process.env.DISPLAY,executablePath:process.env.CHROME||'/usr/bin/google-chrome',args:['--window-position=-2600,-1800','--ignore-gpu-blocklist','--disable-backgrounding-occluded-windows','--disable-renderer-backgrounding']});
 const errors=[],results=[];
 try{
  for(const mobile of [false,true]){
   const page=await browser.newPage({viewport:mobile?{width:368,height:620}:{width:576,height:600},hasTouch:mobile,isMobile:mobile});
   page.on('pageerror',e=>errors.push(e.message));
   await page.goto(origin+'?capture&day');
   await page.waitForFunction(()=>window.hotel,null,{timeout:60000});
   const groups=await page.evaluate(()=>{
    const groups=hotel.rooms.map(([[x,y,z],[n,d]])=>({x,y,z,n,dir:Math.sign(d),parts:0,pivots:new Set()}));
    for(const b of hotel.batches)for(let j=0;j<b.src.length;j+=15){
      const s=b.src;if(s[j+12]!==15&&s[j+12]!==25)continue;
      const packed=s[j+13],x=(Math.floor(packed/4096)-2048)/40,z=((packed%4096)-2048)/40;
      const y=Math.floor(s[j+1]/3.2)*3.2;
      const group=groups.find(g=>Math.abs(g.y-y)<.01&&Math.hypot(x-g.x,z-g.z)<.02);
      if(!group||Math.abs(s[j]-x)>.64||Math.abs(s[j+2]-z)>.125)throw Error('Unanchored door part '+j);
      group.parts++;group.pivots.add(packed);
    }
    return groups.map(g=>[g.n,g.parts,g.pivots.size]);
   });
   assert.equal(groups.length,100);
   let sheet=[];
   for(const [n,parts,pivots] of groups){
    assert.equal(pivots,1);assert.ok(parts>15);
    const [photo,ratio,gl]=await page.evaluate(async({n,mobile})=>{
      const [[x,y,z],[,d]]=hotel.rooms.find(r=>r[1][0]===n),side=Math.sign(d);
      const g=hotel.gl,w=g.drawingBufferWidth,h=g.drawingBufferHeight;
      const draw=async(distance)=>{
        hotel.look([x,y+1.535,z-side*distance],[x,y+1.492,z]);
        hotel.zoom=mobile?1.349:1.385;hotel.render(4);
        const px=new Uint8Array(48*48*4);await g.readPixels((w-48)>>1,(h-48)>>1,48,48,g.RGBA,g.UNSIGNED_BYTE,px);return px;
      };
      const closedRead=draw(2.038);
      const pic=mobile?null:document.querySelector('#view').toDataURL('image/jpeg',.9).split(',')[1];
      const closed=await closedRead;
      const open=await draw(.583);
      let changed=0;
      for(let j=0;j<closed.length;j+=4)if(Math.abs(closed[j+1]-open[j+1])>4)changed++;
      return [pic,changed/2304,g.getError()];
    },{n,mobile});
    results.push({n,mobile,parts,pivots,ratio,gl});
    if(gl||ratio<.06)errors.push({n,mobile,gl,ratio});
    if(photo){
      const cell=await sharp(Buffer.from(photo,'base64')).resize(260).jpeg({quality:90}).toBuffer();
      sheet.push({input:cell,top:Math.floor(sheet.length/5)*274,left:(sheet.length%5)*263});
      if(sheet.length===25){
       await sharp({create:{width:1315,height:1370,channels:3,background:'#171c1d'}}).composite(sheet).jpeg({quality:92}).toFile(path.join(out,'entries-'+results.length+'.jpg'));
       sheet=[];
      }
    }
   }
   await page.close();
  }
  fs.writeFileSync(path.join(out,'entries.json'),JSON.stringify({results,errors},null,2));
  assert.equal(results.length,200);assert.deepEqual(errors,[]);
  console.log('PASS',results.length,'door assembly and approach checks');
 }finally{await browser.close()}
})().catch(e=>{console.error(e);process.exitCode=1});
