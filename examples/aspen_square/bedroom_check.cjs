// Validate the alternate visits from the exact camera register supplied by Mojo.
const {chromium}=require('playwright'),fs=require('fs'),path=require('path'),assert=require('node:assert/strict'),sharp=require('sharp');
const out=path.resolve(process.argv[2]),origin=process.argv[3]||require('node:url').pathToFileURL(path.join(out,'AspenSquare.html')).href;
(async()=>{
 const b=await chromium.launch({headless:!process.env.DISPLAY,executablePath:process.env.CHROME||'/usr/bin/google-chrome',args:['--window-position=-2600,-1800','--ignore-gpu-blocklist','--disable-backgrounding-occluded-windows','--disable-renderer-backgrounding']});
 const errors=[],entries=[];
 try{
  const dir=path.join(out,'bedrooms');fs.mkdirSync(dir,{recursive:true});
  for(const mobile of [false,true]){
   const p=await b.newPage({viewport:mobile?{width:390,height:844}:{width:832,height:520},isMobile:mobile,hasTouch:mobile});
   p.on('pageerror',e=>errors.push(e.message));
   await p.goto(origin+'?capture&day');
   await p.waitForFunction(()=>window.hotel,null,{timeout:55000});
   if(process.env.EXPECT_BACKEND)assert.equal(await p.evaluate(()=>hotel.backend),process.env.EXPECT_BACKEND);
   const beds=await p.evaluate(()=>[...hotel.bedrooms].sort(([a],[b])=>a-b).flatMap(([id,views])=>views.map((_,j)=>[id,j+1])));
   assert.equal(beds.length,129);assert.equal(new Set(beds.map(b=>b[0])).size,100);
   let cells=[],n=0;
   for(const [id,k] of beds){
    const {uri,valid}=await p.evaluate(({id,k,mobile})=>{
      const h=hotel;h.visit(id,false,k);
      const [x,y,z]=h.pos;const [eye,t]=h.bedrooms.get(id)[k-1];
      const visible=h.bedNumber===k&&h.clear(x,z)&&document.querySelector('#place').textContent==='Suite '+id;
      if(mobile)h.render(5);else h.snapshot(5);
      const uri=document.querySelector('#view').toDataURL('image/jpeg',mobile?.83:.94).split(',')[1];
      // Step along the actual heading. A wall can halt the walk, but the camera must stay clear.
      for(let i=0;i<4;i++){h.navigate(.032,1,0,1.9);h.render(5+i/30)}
      return {uri,valid:visible&&h.gl.getError()===0&&h.clear(h.pos[0],h.pos[2],h.level,.205)};
    },{id,k,mobile});
    const pic=Buffer.from(uri,'base64'),sample=await sharp(pic).resize(90,54).removeAlpha().raw().toBuffer();
    let min=255,max=0;
    for(let j=0;j<sample.length;j+=3){min=Math.min(min,sample[j]);max=Math.max(max,sample[j])}
    if(max-min<32||!valid)errors.push({id,k,mobile,min,max,valid});
    entries.push({id,k,mobile,valid,min,max});
    if(mobile){n++;continue}
    await sharp(pic).resize(624,390).webp({quality:85}).toFile(path.join(dir,id+'-'+k+'.webp'));
    const i=n++%30,x=i%5*320,y=Math.floor(i/5)*224;
    cells.push({input:await sharp(pic).resize(316,197).jpeg({quality:90}).toBuffer(),left:x,top:y});
    cells.push({input:Buffer.from('<svg width="320" height="25"><text x="4" y="18" font-size="14" fill="white">'+id+' / '+k+'</text></svg>'),left:x,top:y+197});
    if(i===29||n===129){
     await sharp({create:{width:1600,height:Math.ceil((i+1)/5)*224,channels:3,background:'#111'}}).composite(cells).jpeg({quality:91}).toFile(path.join(out,'beds-'+Math.ceil(n/30)+'.jpg'));
     cells=[];
    }
   }
   console.log(mobile?'touch':'desktop',n,'bedroom visits',errors.slice(0,3));await p.close();
  }
  fs.writeFileSync(path.join(out,'bedrooms.json'),JSON.stringify({entries,errors},null,2));
  assert.deepEqual(errors,[]);
 }finally{await b.close()}
})().catch(e=>{console.error(e);process.exitCode=1});
