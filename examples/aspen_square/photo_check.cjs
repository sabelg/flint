// Fixed inspection poses for visual comparison, never used for fitting the capture controls.
const {chromium}=require('playwright'),path=require('node:path'),fs=require('node:fs'),sharp=require('sharp');
const {pathToFileURL}=require('node:url'),{execFileSync}=require('node:child_process');
const before=path.resolve(process.argv[2]),out=path.resolve(process.argv[3]),refs=path.resolve(process.argv[4]);
const base=process.argv[5]||pathToFileURL(path.join(out,'AspenSquare.html')).href;
const photos=[
 {name:'fountain',img:'7.jpg',role:'different photo, approximate view',from:[-15.4,1.25,4.122],at:[-18.72,1.25,4.122],zoom:.681},
 {name:'lounge',img:'input19.jpg',role:'training photo, visual check only',from:[.721,1.294,24.69],at:[5.36,1.294,24.69],zoom:1.15},
 {name:'corridor',img:'20.jpg',role:'existing artistic reference',id:3},
 {name:'entrance',img:'2.jpg',role:'existing artistic reference',id:0},
 {name:'pool',img:'6.jpg',role:'existing artistic reference',id:2}
];
const rows=[],errors=[];
async function resized(input){
  return sharp(input).resize(320,200,{fit:'cover'}).ensureAlpha().raw().toBuffer();
}
(async()=>{
 const b=await chromium.launch({headless:!process.env.DISPLAY,executablePath:process.env.CHROME||'/usr/bin/google-chrome',
   args:['--window-position=-2600,-1800','--ignore-gpu-blocklist','--disable-backgrounding-occluded-windows','--disable-renderer-backgrounding']});
 try{
  for(const touch of [false,true]){
   const mode=touch?'touch':'desktop';
   const p=await b.newPage({viewport:touch?{width:960,height:640}:{width:1440,height:960},hasTouch:touch,isMobile:touch});
   p.on('pageerror',e=>errors.push(e.message));
   for(const [version,url] of [['before',pathToFileURL(path.join(before,'AspenSquare.html')).href],['after',base]]){
    await p.goto(url+'?fixed&day&capture');
    await p.waitForFunction(()=>window.hotel,null,{timeout:50000});
    for(const photo of photos){
     const dest=path.join(out,photo.name+'-'+version+'-'+mode+'.png');
     const frame=await p.evaluate(async q=>{
       const h=hotel;
       if(q.from){h.look(q.from,q.at);h.zoom=q.zoom}else h.go(q.id);
       if(h.detailReady&&!await h.detailReady())throw Error('missing detail');
       h.snapshot(5);
       if(h.gl.getError()||h.gl.isContextLost())throw Error('invalid framebuffer');
       return {image:h.gl.canvas.toDataURL(),count:h.gaussians||0}
     },photo);
     if(photo.name==='fountain'&&version==='after'&&frame.count===0)throw Error('missing hybrid detail');
     const png=Buffer.from(frame.image.split(',')[1],'base64');
     fs.writeFileSync(dest,png);
     const ref=path.join(photo.img.startsWith('input')?out:refs,photo.img);
     const a=await resized(ref),c=await resized(png);
     const t=path.join(out,'test-shot.rgba'),r=path.join(out,'reference-shot.rgba');
     fs.writeFileSync(t,c);fs.writeFileSync(r,a);
     const metrics=JSON.parse(execFileSync(path.join(out,'compare'),[t,r]));
     rows.push({mode,version,name:photo.name,role:photo.role,gaussians:frame.count,...metrics});
     console.log(mode,version,photo.name,metrics.global_rmse);
    }
   }
   await p.close();
  }
  fs.writeFileSync(path.join(out,'photo-check.json'),JSON.stringify({rows,errors},null,2));
  if(errors.length)throw Error(errors.join(' '));
 }finally{await b.close()}
})().catch(e=>{console.error(e);process.exitCode=1});
