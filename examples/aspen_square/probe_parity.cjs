// Full resolution pixel comparison of diagnostic WebGPU variants, off the timing path.
// Use the portable edition to avoid comparing network arrival times.
const {chromium}=require('playwright'),path=require('node:path'),fs=require('node:fs'),assert=require('node:assert/strict');
const [out,portable,profiles='desktop,touch,landscape,large',names='resident,shader']=process.argv.slice(2);
const original=fs.readFileSync(portable,'utf8'),hdr=process.env.HDR==='1',mirrors=process.env.MIRRORS==='1';
if(mirrors&&!hdr)throw Error('Mirror probes require HDR=1');
const all=['original',...names.split(',')],sources=new Map();
for(const name of all){
  const html=name==='original'?original:name==='candidate'?fs.readFileSync(process.env.CANDIDATE,'utf8'):require('./probes/'+name+'.cjs')(original);
  assert.equal(html.split('window.hotel={').length,2);
  const source=hdr?require("./probes/inspect_hdr.cjs")(html):html;
  sources.set('/'+name,source.replace('window.hotel={',`window.replayStep=index=>{
    turn=(index<51||index>=144?1:-1)*1.73/60;
    navigate(1/60,1,0,2.47);locationInfo();render(5+index/60);
  };
  window.hotel={`));
}
(async()=>{
  fs.mkdirSync(out,{recursive:true});
  const b=await chromium.launch({headless:false,executablePath:process.env.CHROME||'/usr/bin/google-chrome',
    args:['--window-position=-2800,-1800','--disable-renderer-backgrounding','--disable-backgrounding-occluded-windows']});
  const rows=[],errors=[];
  try{
    for(const profile of profiles.split(',')){
      const [width,height,mobile]=({desktop:[1920,1080,false],touch:[568,1229,true],landscape:[1229,568,true],large:[2462,1385,false]})[profile];
      const p=await b.newPage({viewport:{width,height},hasTouch:mobile,isMobile:mobile});
      p.on('pageerror',e=>errors.push(e.message));
      p.on('console',m=>{if(m.type()==='error')errors.push(m.text().slice(0,500))});
      await p.route('**/*',route=>{
        const u=new URL(route.request().url());
        if(u.origin!=='http://localhost')return route.abort();
        if(u.pathname==='/')return route.fulfill({contentType:'text/html',body:'<meta name="viewport" content="width=device-width"><style>iframe{position:absolute;inset:0;border:0}</style>'+all.map(n=>
          '<iframe width="'+width+'" height="'+height+'" src="/'+n+'?capture&'+(n==='candidate'?(process.env.CANDIDATE_FLAGS||''):'')+'&'+(process.env.LIGHTING||'day')+'&fixed&strictGpu"></iframe>').join('')});
        if(sources.has(u.pathname))return route.fulfill({contentType:'text/html',body:sources.get(u.pathname)});
        return route.abort();
      });
      await p.goto('http://localhost/',{timeout:90000});
      await p.waitForFunction(n=>Array.from({length:n},(_,i)=>!!frames[i].hotel).every(Boolean),all.length,{timeout:90000});
      for(const id of (process.env.ROUTES||'0,3,215,2').split(',').map(Number)){
        const frameset=await p.evaluate(async({id,width,height,all,steps,hdr,mirrors,still})=>{
          const apps=all.map((_,j)=>frames[j].hotel);
          for(const h of apps){
            if(h.backend!=='webgpu'||h.gl.canvas.width!==width||h.gl.canvas.height!==height)throw Error('Wrong device or resolution');
            if(mirrors)frames[apps.indexOf(h)].inspectMirror(id);
            else if(id>=100)h.visit(id);else h.go(id);
            if(!await h.detailReady())throw Error('Missing detail');
            h.render(4);await h.gl.warmVariants?.();await h.gl.drain();
          }
          const pixels=apps.map(()=>new Uint8Array(width*height*4)),results=[];
          for(let k=0;k<steps;k++){
            for(let j=0;j<apps.length;j++)if(still)apps[j].render(5+k/60);else frames[j].replayStep(k);
            if(!still&&![0,24,50,83,109,131,143,165,197].includes(k)){
              if(k%6===5)await Promise.all(apps.map(h=>h.gl.drain()));
              continue;
            }
            await Promise.all(apps.map((h,j)=>{
              const g=h.gl;
              if(g.isContextLost()||h.rendering.moving||h.rendering.reused||h.yaw!==apps[0].yaw||
                h.pos.some((x,i)=>x!==apps[0].pos[i]))throw Error('Different camera or quality');
              return g.readPixels(0,0,width,height,g.RGBA,g.UNSIGNED_BYTE,pixels[j]);
            }));
            const a=pixels[0],raw=hdr?await Promise.all(apps.map((_,j)=>frames[j].inspectHDR())):null;
            for(let j=1;j<apps.length;j++){
              const b=pixels[j];
              let peak=0,total=0,changed=0,over5=0;
              for(let i=0;i<a.length;i+=4){
                const r=Math.abs(a[i]-b[i]),g=Math.abs(a[i+1]-b[i+1]),blue=Math.abs(a[i+2]-b[i+2]);
                const max=Math.max(r,g,blue);total+=r+g+blue;peak=Math.max(peak,max);changed+=max>0;over5+=max>5;
              }
              const row={variant:all[j],k,changed,over5,peak,mean:total/(width*height*3)};
              if(raw){
                row.hdrDiff=0;row.alphaDiff=0;
                for(let i=0;i<raw[0].length;i++){
                  if((raw[j][i]&0x7c00)===0x7c00)throw Error('Nonfinite HDR');
                  if(raw[0][i]!==raw[j][i]){if(i%4===3)row.alphaDiff++;else row.hdrDiff++}
                }
                row.culling=await frames[j].inspectCulling();
                row.cropped=apps[j].delivery.reflections.receiverTight||0;
              }
              results.push(row);
            }
          }
          return results;
        },{id,width,height,all,hdr,mirrors,still:mirrors||process.env.STILL==='1',steps:Number(process.env.STEPS||198)});
        rows.push({profile,width,height,id,frameset});
        console.log(profile,id,...all.slice(1).map(v=>v+' max MAE '+Math.max(...frameset.filter(x=>x.variant===v).map(x=>x.mean)).toFixed(5)));
        fs.writeFileSync(path.join(out,'pixels.json'),JSON.stringify({rows,errors},null,2));
      }
      await p.close();
    }
    assert.deepEqual(errors,[]);
  }finally{await b.close()}
})().catch(e=>{console.error(e);process.exitCode=1});
