// Capture actual post-deformation vertex positions on the GPU. This avoids
// false positives from rain, clock motion, exposure and lightning in images.
const {chromium}=require('playwright'),assert=require('node:assert/strict');
const path=require('node:path'),{pathToFileURL}=require('node:url');
const out=path.resolve(process.argv[2]),host=process.argv[3];
function vertexMotion(){
  const program=makeProgram($('vtx').textContent,'#version 300 es\nprecision highp float; void main(){}');
  gl.transformFeedbackVaryings(program,['wp','unitPos','attrs'],gl.INTERLEAVED_ATTRIBS);
  gl.linkProgram(program);
  if(!gl.getProgramParameter(program,gl.LINK_STATUS))throw Error(gl.getProgramInfoLog(program));
  const previous=gl.getParameter(gl.CURRENT_PROGRAM);
  gl.useProgram(program);gl.enable(gl.RASTERIZER_DISCARD);
  const uniform=name=>gl.getUniformLocation(program,name);
  gl.uniform2f(uniform('lens'),1,1);
  gl.uniform4f(uniform('sash'),...windowBay.center,windowBay.travel);
  const result={rail:0,hem:0,leaves:0,stalks:0,pots:0,cloth:0,rest:0};
  const buffer=gl.createBuffer();
  for(const id of [5,9,10,11,13]){
    const batch=batches[id];
    gl.bindVertexArray(batch.vao);
    gl.bindBuffer(gl.ARRAY_BUFFER,gl.getVertexAttrib(0,gl.VERTEX_ATTRIB_ARRAY_BUFFER_BINDING));
    const n=gl.getBufferParameter(gl.ARRAY_BUFFER,gl.BUFFER_SIZE)/12;
    gl.bindBufferBase(gl.TRANSFORM_FEEDBACK_BUFFER,0,buffer);
    gl.bufferData(gl.TRANSFORM_FEEDBACK_BUFFER,n*batch.count*36,gl.STREAM_READ);
    function read(t,amount){
      gl.uniform4f(uniform('breeze'),t,amount,...windAt(t));
      gl.beginTransformFeedback(gl.POINTS);
      gl.drawArraysInstanced(gl.POINTS,0,n,batch.count);
      gl.endTransformFeedback();
      const data=new Float32Array(n*batch.count*9);
      gl.getBufferSubData(gl.TRANSFORM_FEEDBACK_BUFFER,0,data);
      return data;
    }
    const a=read(3.22,1),b=read(5.14,1),c=read(3.22,0),d=read(5.14,0);
    for(let j=0;j<a.length;j+=9){
      const tag=a[j+6],y=a[j+4];
      const label=tag===17?'leaves':tag===38?'stalks':tag===12?'pots':
        tag===16&&a[j+7]!==0?(y===.5?'rail':y<-.4?'hem':null):id===9?'cloth':null;
      for(let k=j;k<j+3;k++){
        if(label)result[label]=Math.max(result[label],Math.abs(a[k]-b[k]));
        result.rest=Math.max(result.rest,Math.abs(c[k]-d[k]));
      }
    }
  }
  gl.bindBufferBase(gl.TRANSFORM_FEEDBACK_BUFFER,0,null);gl.deleteBuffer(buffer);
  gl.bindVertexArray(null);gl.bindBuffer(gl.ARRAY_BUFFER,null);
  gl.disable(gl.RASTERIZER_DISCARD);gl.useProgram(previous);gl.deleteProgram(program);
  return result;
}
async function check(browser,mobile){
  const name=mobile?'touch':'pc';
  const url=host?new URL(mobile?'/':'/pc/',host).href:pathToFileURL(path.join(out,mobile?'RainRoom.html':'RainRoomPC.html')).href;
  const p=await browser.newPage({viewport:mobile?{width:390,height:844}:{width:1400,height:840},isMobile:mobile,hasTouch:mobile,deviceScaleFactor:mobile?2:1});
  p.setDefaultTimeout(12500);
  const errors=[];p.on('pageerror',e=>{errors.push(e.message);console.log(e.message)});
  if(!host)await p.context().setOffline(true);
  const click=id=>mobile?p.tap('#'+id):p.click('#'+id);
  const shot=label=>p.screenshot({path:path.join(out,name+'-wind-'+label+'.jpg'),quality:93});
  const open=async()=>{await p.goto(url+'?view=6');await p.waitForFunction(()=>window.rain&&frames>4)};
  await open();await click('sound');await click('weather');
  await p.waitForFunction(()=>sound?.ctx.state==='running');
  await p.evaluate(()=>{
    const analyser=sound.ctx.createAnalyser();analyser.fftSize=4096;
    sound.windBus.connect(analyser);
    const data=new Float32Array(analyser.fftSize);
    window.windRMS=()=>{analyser.getFloatTimeDomainData(data);return Math.sqrt(data.reduce((s,x)=>s+x*x,0)/data.length)};
    window.windAmount=()=>gl.getUniform(stage,gl.getUniformLocation(stage,'breeze'))[1];
  });
  assert.equal(await p.evaluate(()=>windRMS()),0);
  await click('windowSwitch');
  await p.waitForFunction(()=>windAmount()>0&&windAmount()<1);
  await p.waitForFunction(()=>windAmount()===1&&windRMS()>.006);
  const movement=await p.evaluate(vertexMotion);
  console.log(name,'peak vertex movement (m)',JSON.stringify(movement));
  assert(movement.hem>.08&&movement.leaves>.035&&movement.stalks>.02);
  for(const prop of ['rail','rest','pots','cloth'])assert.equal(movement[prop],0);
  const levels=await p.evaluate(async()=>{
    const values=[];
    for(let i=0;i<17;i++){await new Promise(r=>setTimeout(r,115));values.push(windRMS())}
    return [Math.min(...values),Math.max(...values)];
  });
  console.log(name,'open wind RMS range',levels);
  assert(levels[0]>.001&&levels[1]>levels[0]*1.22);
  await click('weather');await shot('open');
  await click('mixOpen');await shot('mixer');
  await p.evaluate(()=>{$('windLevel').value='0';$('windLevel').dispatchEvent(new Event('input'))});
  await p.waitForFunction(()=>windRMS()<1e-7);
  assert(await p.evaluate(()=>windAmount()===1&&storm&&sound.rainBus.gain.value>.1));
  await p.evaluate(()=>{$('windLevel').value='62';$('windLevel').dispatchEvent(new Event('input'))});
  await p.waitForFunction(()=>windRMS()>.005);
  await click('mixDone');await click('windowSwitch');
  await p.waitForFunction(()=>windowBay.amount===0);
  await p.waitForTimeout(300);
  assert(await p.evaluate(()=>windAmount()===0&&windRMS()<1e-7&&sound.rainBus.gain.value>.1));
  await shot('closed');
  await p.emulateMedia({reducedMotion:'reduce'});await open();
  await click('windowSwitch');await p.waitForFunction(()=>windowBay.amount===1&&enabled);
  assert.equal(await p.evaluate(()=>gl.getUniform(stage,gl.getUniformLocation(stage,'breeze'))[1]),0);
  await click('mixOpen');await click('onlyRain');
  assert(await p.evaluate(()=>$('windLevel').value==='0'&&!ticking&&storm&&!stormEffect.active));
  assert.equal(await p.evaluate(()=>gl.getError()),0);assert.deepEqual(errors,[]);
  console.log('PASS',name,'gusts, anchors, dry wind, mixer, silence on close and reduced motion');
  await p.close();
}
(async()=>{
  const b=await chromium.launch({executablePath:process.env.CHROME||'/usr/bin/google-chrome',headless:!process.env.DISPLAY,
    args:['--window-position=-2700,-1600','--ignore-gpu-blocklist','--disable-backgrounding-occluded-windows','--disable-renderer-backgrounding','--mute-audio']});
  try{for(const mobile of [false,true])await check(b,mobile)}finally{await b.close()}
})().catch(e=>{console.error(e);process.exitCode=1});
