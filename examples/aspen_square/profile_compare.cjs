// Compare full resolved RGBA in the local diagnostic pages served by profile_variants.cjs.
// Includes the first two stationary frames to catch incorrect temporal history on stopping.
const {chromium}=require('playwright'),fs=require('node:fs'),path=require('node:path'),assert=require('node:assert/strict');
const [out,port='8793',variants='direct,eyes,both']=process.argv.slice(2);
const origin='http://127.0.0.1:'+port;
(async()=>{
 const b=await chromium.launch({headless:true,executablePath:process.env.CHROME||'/usr/bin/google-chrome',args:['--enable-gpu','--ignore-gpu-blocklist','--use-gl=angle','--use-angle=gl']});
 const result=[],errors=[];
 try{
 for(const [width,height,mobile] of [[2462,1385,false],[568,1229,true],[1229,568,true]]){
  const p=await b.newPage({viewport:{width,height},isMobile:mobile,hasTouch:mobile});p.on('pageerror',e=>errors.push(e.message));
  await p.goto(origin+'/compare');
  const versions=['base',...variants.split(',')];
  await p.evaluate(({width,height,versions})=>{
   for(const name of versions){
    const f=document.createElement('iframe');f.width=width;f.height=height;f.src='/'+name+'/?fixed&day&capture';document.body.appendChild(f);
   }
  },{width,height,versions});
  await p.waitForFunction(n=>[...document.querySelectorAll('iframe')].filter(f=>f.contentWindow.hotel).length===n,versions.length,{timeout:90000});
  for(const id of [0,3,215,2,1,15,110,318]){
   const rows=await p.evaluate(async({id,width,height,versions})=>{
    const hs=versions.map((v,i)=>frames[i].hotel),buf=hs.map(()=>new Uint32Array(width*height)),rows=[];
    for(const h of hs){
     if(id>=100)h.visit(id);else h.go(id);
     if(!await h.detailReady())throw Error('missing room '+id);
     h.render(3.9);
    }
    const initial=hs[0].yaw;
    for(let t=0;t<8;t++){
     const moving=t<=3||t===7;
     for(let i=0;i<hs.length;i++){
      const h=hs[i],g=h.gl;
      if(moving){
       h.navigate(1/30,1,.1,2.47);
       const [x,y,z]=h.pos,ang=initial+t*.115;
       h.look([x,y,z],[x+Math.sin(ang),y-.1, z-Math.cos(ang)]);
      }
      h.render(4+t/60);
      if(h.rendering.width!==width||h.rendering.height!==height||h.rendering.reused||g.isContextLost())throw Error('unexpected output');
      await g.readPixels(0,0,width,height,g.RGBA,g.UNSIGNED_BYTE,new Uint8Array(buf[i].buffer));
      if(g.getError())throw Error('readback failed');
     }
     for(let i=1;i<buf.length;i++){
      let diff=0,peak=0,gt2=0;
      const a=buf[0],c=buf[i];
      for(let j=0;j<a.length;j++)if(a[j]!==c[j]){
       diff++;let max=0;
       for(let k=0;k<32;k+=8)max=Math.max(max,Math.abs(((a[j]>>k)&255)-((c[j]>>k)&255)));
       peak=Math.max(peak,max);if(max>2)gt2++;
      }
      rows.push({name:versions[i],width,height,id,t,moving,diff,peak,gt2});
     }
    }
    return rows;
   },{id,width,height,versions});
   result.push(...rows);
  }
  await p.close();
  for(const name of versions.slice(1)){
   const rs=result.filter(r=>r.name===name&&r.width===width);
   console.log(width,height,name,rs.length,'frames',rs.filter(r=>r.diff).length,'changed',rs.reduce((s,r)=>s+r.diff,0),'pixels',Math.max(...rs.map(r=>r.peak)),'peak');
  }
  fs.writeFileSync(path.join(out,'comparison.json'),JSON.stringify({result,errors}));
 }
 assert.deepEqual(errors,[]);
 assert.ok(result.length>0&&result.every(r=>r.diff===0),'Changed pixels, see comparison.json');
 }finally{await b.close()}
})().catch(e=>{console.error(e);process.exitCode=1});
