// Optional offline preview. Every frame is drawn in the actual browser renderer.
const path=require('path'),fs=require('fs'),{chromium}=require('playwright');
const {once}=require('events'),{spawn}=require('child_process'),{pathToFileURL}=require('url');
const out=path.resolve(process.argv[2]||'../../build/aspen');
const shots=[
  [[-10.4,1.72,41.52],[-4.332,1.67,38.7],[-.82,3.52,31.5],[.53,2.91,29.572],.988,104],
  [[.24,1.604,28.72],[.906,1.555,26.19],[3.063,1.239,24.83],[4.895,1.255,24.319],1.06,76],
  [[.519,1.137,24.87],[.977,1.146,24.73],[5.14,1.202,24.593],[5.12,1.064,24.73],.781,68],
  [[-3.77,4.68,20],[-6.11,4.68,20],[-13.77,3.34,20],[-16.11,3.536,20],.78,58],
  [[-18.45,4.765,19.686],[-18.492,4.76,15.049],[-18.45,4.319,12.641],[-19.027,4.252,12.121],1.07,119],
  [[-18.547,4.412,14.831],[-18.684,4.393,14.006],[-16.271,4.289,13.446],[-16.27,4.271,13.827],.872,68],
  [[-18.364,4.771,10.179],[-17.719,4.806,9.613],[-15.475,3.929,-3.215],[-6.6,3.94,-3.731],1.02,83],
  [[-5.955,1.646,.764],[-6.109,1.459,4.972],[-13.34,1.011,6.331],[-17.143,1.157,3.764],1,97],
  [[-6.102,1.159,5.105],[-5.939,1.198,4.118],[-19.246,1.763,4.693],[-18.842,1.632,4.248],.78,80],
  [[-8.27,1.69,41.02],[-6.608,1.691,40.02],[0,3.171,30.5],[.172,2.814,30.509],.912,75]
];
(async()=>{
 const b=await chromium.launch({headless:!process.env.DISPLAY,executablePath:process.env.CHROME||'/usr/bin/google-chrome',args:['--window-position=-2600,-1800','--ignore-gpu-blocklist','--disable-backgrounding-occluded-windows','--disable-renderer-backgrounding']});
 const enc=spawn(process.env.FFMPEG||'ffmpeg',['-v','error','-y','-f','image2pipe','-framerate','24','-c:v','mjpeg','-i','-','-pix_fmt','yuv420p','-c:v','libx264','-threads','5','-preset','fast','-crf','18','-movflags','+faststart',path.join(out,'Aspen-Square.mp4')],{stdio:['pipe','inherit','inherit']});
 const done=once(enc,'close');
 try{
 const page=await b.newPage({viewport:{width:1920,height:1080}});
 await page.goto(pathToFileURL(path.join(out,'AspenSquare.html')).href+'?capture');await page.waitForFunction(()=>window.hotel);
 let frame=0,scene=0;
 for(const [start,end,from,to,zoom,count] of shots){
  if(scene===8||scene===9)await page.evaluate(()=>document.querySelector('#light').click());
  if(scene===9)await page.evaluate(()=>document.querySelector('#weatherToggle').click());
  scene++;
  for(let j=0;j<count;j++){
    const u=j/(count-1),t=u*u*(3-2*u)*.6+u*.4;
    const lerp=(a,b)=>a.map((x,i)=>x+(b[i]-x)*t);
    const pic=await page.evaluate(({eye,aim,zoom,time})=>{
      if(!hotel.clear(eye[0],eye[2],Math.round((eye[1]-1.6)/3.2)))throw Error('Blocked at '+eye);
      hotel.look(eye,aim);hotel.zoom=zoom;for(let sample=0;sample<4;sample++)hotel.render(time);
      return document.querySelector('#view').toDataURL('image/jpeg',.966).split(',')[1];
    },{eye:lerp(start,end),aim:lerp(from,to),zoom,time:frame/24+3});
    if(!enc.stdin.write(Buffer.from(pic,'base64')))await once(enc.stdin,'drain');
    frame++;
  }
  console.log(frame,'frames');
 }
 }finally{enc.stdin.end();await b.close()}
 const [code]=await done;if(code)throw Error('Encoder exit '+code);
})().catch(e=>{console.error(e);process.exitCode=1});
