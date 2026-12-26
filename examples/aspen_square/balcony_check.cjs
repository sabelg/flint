// Both seasons, every balcony and both control profiles, with a walk back
// towards the suite. Generate the first sunny view for the public directory.
const {chromium}=require('playwright'),assert=require('node:assert/strict'),fs=require('fs'),path=require('path'),sharp=require('sharp');
const out=path.resolve(process.argv[2]),url=process.argv[3]||require('node:url').pathToFileURL(path.join(out,'AspenSquare.html')).href;
(async()=>{
 const browser=await chromium.launch({headless:!process.env.DISPLAY,executablePath:process.env.CHROME||'/usr/bin/google-chrome',args:['--window-position=-2600,-1800','--ignore-gpu-blocklist','--disable-backgrounding-occluded-windows','--disable-renderer-backgrounding']});
 const errors=[],views=[],dir=path.join(out,'decks');
 fs.mkdirSync(dir,{recursive:true});
 try{
  for(const mobile of [false,true]){
   const p=await browser.newPage({viewport:mobile?{width:390,height:844}:{width:960,height:600},isMobile:mobile,hasTouch:mobile});
   p.on('pageerror',e=>errors.push(e.message));
   await p.goto(url+'?capture&day&room=418&deck=2');
   await p.waitForFunction(()=>window.hotel,null,{timeout:60000});
   if(process.env.EXPECT_BACKEND)assert.equal(await p.evaluate(()=>hotel.backend),process.env.EXPECT_BACKEND);
   assert.equal(await p.evaluate(()=>hotel.deckNumber),2);
   const decks=await p.evaluate(()=>hotel.rooms.flatMap(([,r])=>r[2]>9?[[r[0],1],[r[0],2]]:[[r[0],1]]));
   assert.equal(decks.length,105);
   for(const summer of [true,false]){
    if(!summer)await p.evaluate(()=>document.querySelector('#weatherToggle').click());
    for(const [n,d] of decks){
     const row=await p.evaluate(async({n,d,mobile,summer})=>{
      const h=hotel;
      h.visit(n,false,0,d);
      const [x,y,z]=h.pos;
      const valid=h.deckNumber===d&&h.clear(x,z)&&h.summer===summer;
      if(!mobile&&summer)h.snapshot(5);else h.render(5);
      const pic=(!mobile&&(summer||[128,404,423].includes(n)))?document.querySelector('#view').toDataURL('image/jpeg',.93).split(',')[1]:null;
      const g=h.gl,buf=new Uint8Array(72*72*4);
      await g.readPixels(Math.floor(g.drawingBufferWidth/2)-36,Math.floor(g.drawingBufferHeight/2)-36,72,72,g.RGBA,g.UNSIGNED_BYTE,buf);
      let low=255,high=0;
      for(let i=0;i<buf.length;i+=4){low=Math.min(low,buf[i+1]);high=Math.max(high,buf[i+1])}
      for(let k=0;k<5;k++){h.navigate(.04,-1,0,1.91);h.render(5+k/25)}
      const delta=Math.hypot(h.pos[0]-x,h.pos[2]-z);
      return {n,d,mobile,summer,pic,range:high-low,valid:valid&&g.getError()===0&&h.clear(h.pos[0],h.pos[2])&&delta>.075};
     },{n,d,mobile,summer});
     const {pic,...check}=row;
     views.push(check);
     if(!check.valid||check.range<2)errors.push(check);
     if(pic){
      const buf=Buffer.from(pic,'base64');
      fs.writeFileSync(path.join(dir,n+'-'+d+(summer?'':'-winter')+'.jpg'),buf);
      if(summer&&d===1)await sharp(buf).resize(624,390).webp({quality:84}).toFile(path.join(dir,n+'.webp'));
     }
    }
    console.log(mobile?'touch':'desktop',summer?'summer':'winter',decks.length,'checks',errors.slice(0,3));
   }
   await p.close();
  }
  fs.writeFileSync(path.join(out,'decks.json'),JSON.stringify({views,errors},null,2));
  assert.equal(views.length,420);assert.deepEqual(errors,[]);
 }finally{await browser.close()}
})().catch(e=>{console.error(e);process.exitCode=1});
