// Compare the entire moving framebuffer against the last full-detail renderer.
// The default is two offline builds. ASPEN_SITE can point to the hosted
// release for a comparison against the same local reference and clock.
const {chromium}=require('playwright'),path=require('path'),fs=require('fs'),assert=require('node:assert/strict');
const site=process.env.ASPEN_SITE,origin=site?new URL(site).origin:'http://aspen.test';
const previous=path.resolve(process.argv[2]),out=path.resolve(process.argv[3]);
const query=process.argv[4]||'fixed',label=process.argv[5]||'full';
const sweep=process.argv.includes('--sweep'),quick=!!process.env.QUICK||sweep;
(async()=>{
 const b=await chromium.launch({headless:!process.env.DISPLAY,executablePath:process.env.CHROME||'/usr/bin/google-chrome',
   args:['--window-position=-2600,-1800','--ignore-gpu-blocklist','--disable-backgrounding-occluded-windows','--disable-renderer-backgrounding']});
 const rows=[],errors=[];
 try{
 for(const mobile of [false,true]){
   const width=mobile?565:1920,height=mobile?1223:1080;
   const p=await b.newPage({viewport:{width,height},isMobile:mobile,hasTouch:mobile});
   p.on('pageerror',e=>errors.push(e.message));
   await p.route('**/*',route=>{
     const u=new URL(route.request().url());
     if(u.origin!==origin)return route.abort();
     const html='<meta name="viewport" content="width=device-width"><style>iframe{position:absolute;inset:0;border:none}</style>';
     if(u.pathname==='/compare-local')return route.fulfill({contentType:'text/html',body:html+['old','new'].map(k=>
       '<iframe width="'+width+'" height="'+height+'" src="/'+(site&&k==='new'?'':k)+(sweep?'?capture&winter&high&':'?capture&day&')+(k==='old'?'fixed':query)+'"></iframe>').join('')});
     if(site&&u.pathname!=='/old')return route.continue();
     return route.fulfill({contentType:'text/html',path:path.join(u.pathname==='/old'?previous:out,'AspenSquare.html')});
   });
   await p.goto(origin+'/compare-local');
   await p.waitForFunction(()=>frames[0].hotel&&frames[1].hotel,null,{timeout:60000});
   const ids=await p.evaluate(()=>{
     const h=frames[0].hotel;
     return [...h.shots.keys(),...h.rooms.map(([,r])=>r[0])];
   });
   assert.equal(ids.length,128);
   for(const id of quick?[0,2,3,5,17,20,215,318,110,404,218,136]:ids){
     const data=await p.evaluate(async({id,width,height,sweep})=>{
       const hs=[frames[0].hotel,frames[1].hotel],suite=id>=100;
       const bufs=hs.map(()=>new Uint32Array(width*height));
       const path=hs[0],result=[];
       const [from,at]=suite?path.arrivals[path.rooms.findIndex(([,r])=>r[0]===id)]:path.shots[id];
       for(const h of hs){
         if(h.gl.drawingBufferWidth!==width||h.gl.drawingBufferHeight!==height)throw Error('output dimensions');
         if(suite)h.visit(id);else h.go(id);
         if(h.detailReady&&!(await h.detailReady()))throw Error("missing room detail "+id);
         h.render(3.8);
       }
       for(let j=1;j<=(sweep?12:6);j++){
         const t=j/6;
         for(let i=0;i<2;i++){
           const h=hs[i],g=h.gl;
           if(sweep){
             const angle=2*Math.PI*t*.5,tilt=[-.96,0,.92][j%3];
             h.look(from,[from[0]+Math.sin(angle),from[1]+tilt,from[2]-Math.cos(angle)]);
             h.zoom=j%2?.55:1.32;
           }else if(suite){
             h.navigate(1/24,1,.45*Math.sin(t*6.28),1.09);
             h.look(h.pos,[at[0]-.59*t,at[1]+.147*t,at[2]+.328*t]);
           }else h.look([from[0]+.22*t,from[1],from[2]-.19*t],[at[0]-.61*t,at[1],at[2]]);
           h.render(4+t);
           if(!sweep&&j!==1&&j!==3&&j!==6)continue;
           const r=h.rendering;
           if(r.width!==width||r.height!==height||r.reused||g.isContextLost())throw Error('reduced detail');
           await g.readPixels(0,0,width,height,g.RGBA,g.UNSIGNED_BYTE,new Uint8Array(bufs[i].buffer));
           if(g.getError())throw Error('GL');
         }
         if(!sweep&&j!==1&&j!==3&&j!==6)continue;
         const [a,c]=bufs;
         let diff=0,peak=0,total=0,visible=0;
         for(let i=0;i<a.length;i++)if(a[i]!==c[i]){
           diff++;
           let max=0;
           for(let k=0;k<24;k+=8){
             const value=Math.abs(((a[i]>>k)&255)-((c[i]>>k)&255));
             total+=value;max=Math.max(max,value);
           }
           peak=Math.max(peak,max);
           if(max>2)visible++;
         }
         result.push({id,j,diff,peak,visible,mae:total/(3*a.length),pixels:a.length});
       }
       return result;
     },{id,width,height,sweep});
     rows.push(...data.map(r=>({mobile,...r})));
   }
   await p.close();
   const set=rows.filter(r=>r.mobile===mobile),n=k=>set.reduce((a,v)=>a+v[k],0);
   console.log(mobile?'touch':'desktop',set.length,'frames',n('diff'),'pixels differ of',n('pixels'),'over 2',n('visible'),
     'worst',set.sort((a,b)=>b.mae-a.mae)[0]);
 }
 fs.writeFileSync(path.join(out,'fidelity-'+label+'.json'),JSON.stringify({rows,errors},null,2));
 assert.deepEqual(errors,[]);
 assert.ok(rows.every(r=>r.diff===0),'Inspect changed pixels in fidelity-'+label+'.json');
 }finally{await b.close()}
})().catch(e=>{console.error(e);process.exitCode=1});
