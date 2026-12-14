// Replay the independent Brush test cameras in the browser shader and save its real pixels.
// Usage: PLAYWRIGHT_PATH=/path/to/playwright-core node gaussian_validate.cjs <experiment_dir> <localhost_base>
const fs=require('node:fs/promises');
const path=require('node:path');
const {chromium}=require(process.env.PLAYWRIGHT_PATH || 'playwright-core');
(async()=>{
  const [, , experiment, source, asset='/visuals/realcar/honda.splat']=process.argv;
  const base=new URL(source).origin;
  const {frames}=JSON.parse(await fs.readFile(path.join(experiment,'data','transforms_test.json')));
  const out=path.join(experiment,'web-heldout');
  await fs.mkdir(out,{recursive:true});
  const browser=await chromium.launch({
    executablePath:process.env.CHROME_BIN,
    args:process.platform==='darwin'?['--use-angle=metal']:[],
  });
  try {
    const page=await browser.newPage(), errors=[];
    page.on('pageerror',e=>errors.push(e.message));
    await page.route(base+'/calibrated-test',route=>route.fulfill({contentType:'text/html',body:'<body style="margin:0;position:relative"><canvas id="base" width="512" height="384"></canvas></body>'}));
    await page.goto(base+'/calibrated-test');
    await page.addScriptTag({path:path.resolve(__dirname,'../../../tools/flint_splats.js')});
    const count=await page.evaluate(async(url)=>{
      const viewer={getCameraState:()=>({target:[0,0,0],yaw:0,pitch:0,distance:4,zoom:1})};
      window.layer=await FlintSplats.attach({viewer,canvas:document.getElementById('base'),url});
      return layer.count;
    },new URL(asset,base).href);
    for (const frame of frames){
      const png=await page.evaluate(f=>{
        const m=f.transform_matrix;
        const column=(i,sign=1)=>[m[0][i]*sign,m[1][i]*sign,m[2][i]*sign];
        layer.drawCalibrated({eye:column(3),right:column(0),up:column(1),forward:column(2,-1),
                             fx:f.fl_x,fy:f.fl_y,cx:f.cx,cy:f.cy,width:f.w,height:f.h});
        const result=document.createElement('canvas');result.width=f.w;result.height=f.h;
        const ctx=result.getContext('2d');ctx.fillStyle='black';ctx.fillRect(0,0,f.w,f.h);ctx.drawImage(layer.canvas,0,0);
        return result.toDataURL('image/png').split(',')[1];
      },frame);
      await fs.writeFile(path.join(out,path.basename(frame.file_path)),Buffer.from(png,'base64'));
    }
    const timing=await page.evaluate(()=>{
      const gl=layer.canvas.getContext('webgl2');
      const ext=gl.getExtension('WEBGL_debug_renderer_info');
      const renderer=ext ? gl.getParameter(ext.UNMASKED_RENDERER_WEBGL) : gl.getParameter(gl.RENDERER);
      const width=1200,height=800,f=height/(2*Math.tan(Math.PI/8)),times=[];
      const target=[-.055,.055,.425],pixel=new Uint8Array(4);
      for(let i=0;i<96;i++){
        const yaw=2*Math.PI*i/96, pitch=.22;
        const sy=Math.sin(yaw),cy=Math.cos(yaw),sp=Math.sin(pitch),cp=Math.cos(pitch);
        const forward=[-sy*cp,-sp,-cy*cp],right=[cy,0,-sy],up=[-sy*sp,cp,-cy*sp];
        const eye=target.map((t,k)=>t-5.8*forward[k]);
        const start=performance.now();
        layer.drawCalibrated({eye,right,up,forward,fx:f,fy:f,cx:width/2,cy:height/2,width,height});
        gl.readPixels(width>>1,height>>1,1,1,gl.RGBA,gl.UNSIGNED_BYTE,pixel);
        if(i>=8)times.push(performance.now()-start);
      }
      times.sort((a,b)=>a-b);
      return {renderer,width,height,samples:times.length,median_ms:times[44],p95_ms:times[Math.floor(times.length*.95)],
              method:'96 synchronous 1200x800 orbit renders, depth sort, draw, synchronous center pixel readback, 8 warm-up excluded. Offscreen headless Chrome.'};
    });
    await fs.writeFile(path.join(out,'timing.json'),JSON.stringify(timing,null,2));
    if(errors.length)throw Error(errors.join('\n'));
    console.log(JSON.stringify({count,frames:frames.length,errors,browser:browser.version(),out}));
  } finally {await browser.close();}
})().catch(e=>{console.error(e);process.exitCode=1});
