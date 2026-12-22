// Local-only what-if tests. Serves the web assets and in-memory test variants on loopback.
// node profile_variants.cjs SITE OUTPUT PORT. Never package these diagnostic pages.
const fs=require('node:fs'),path=require('node:path'),http=require('node:http'),assert=require('node:assert/strict');
const [site,,port='8793']=process.argv.slice(2);
const source=fs.readFileSync(path.join(site,'index.html'),'utf8');
function patch(src,a,b){assert.equal(src.split(a).length,2,'check render hook '+a);return src.replace(a,()=>b)}
function direct(src){
 // During movement the post shader reads no history. Resolve directly to the canvas.
 // Keep the previous HDR targets alive. On the first stationary frame, rerun the
 // preceding post pass into the exact history slot before overwriting its inputs.
 src=patch(src,'let floorView=null,reusedPlane=false;','let floorView=null,reusedPlane=false,pendingResolve=false;');
 src=patch(src,'  previousPose=signature;',`  previousPose=signature;
  if(pendingResolve&&stable===1&&!inMotion){
    gl.bindFramebuffer(fb,history[output].fbo);
    gl.disable(gl.DEPTH_TEST);gl.viewport(0,0,W,H);use(post);
    bind('previousFrame',2,history[1-output].texture);
    bind('image',0,main.color);bind('depthMap',1,main.z);
    gl.drawArrays(gl.TRIANGLES,0,3);gl.bindFramebuffer(fb,null);
  }
  pendingResolve=!inMotion&&motionMode==='fixed'&&stable===0;`);
 src=patch(src,'  gl.bindFramebuffer(fb,history[output].fbo);\n  gl.disable(gl.DEPTH_TEST);gl.viewport(0,0,w,h);',`  gl.bindFramebuffer(fb,pendingResolve?null:history[output].fbo);
  gl.disable(gl.DEPTH_TEST);gl.viewport(0,0,w,h);`);
 return patch(src,'  gl.bindFramebuffer(gl.DRAW_FRAMEBUFFER,null);','  if(pendingResolve)return;\n  gl.bindFramebuffer(gl.DRAW_FRAMEBUFFER,null);');
}
function specialize(src){
 // Preserve the original vertex program and all sample counts. Let the GLSL
 // compiler eliminate the unused fragment branches separately for each eye.
 src=patch(src,"const stage=makeProgram($('vtx').textContent,$('frag').textContent);",`function compileEye(pass){
 const src=$('frag').textContent.replace('uniform bool mirrorPass,clay,compact,summer,reuseFloor;',
   'uniform bool clay,compact,summer,reuseFloor;\\n#define mirrorPass '+pass+'\\n');
 return makeProgram($('vtx').textContent,src);
}
const stage=compileEye(false),reflectionStage=compileEye(true);`);
 return patch(src,"    use(stage);i('skipClip',!spatial);setCamera();","    use(mirror?reflectionStage:stage);i('skipClip',!spatial);setCamera();");
}
const variants={base:source,direct:direct(source),eyes:specialize(source),both:specialize(direct(source))};
const server=http.createServer((req,res)=>{
 const url=new URL(req.url,'http://localhost'),parts=url.pathname.split('/'),which=parts[1],name=parts[2];
 if(Object.hasOwn(variants,which)&&!name){
  res.writeHead(200,{'Content-Type':'text/html'});return res.end(variants[which]);
 }
 if(which==='compare'){
  res.writeHead(200,{'Content-Type':'text/html'});
  return res.end('<meta name="viewport" content="width=device-width"><style>body{margin:0}iframe{position:absolute;inset:0;border:none}</style>');
 }
 if(/^[a-z0-9-]+\.[a-f0-9]+\.(bin|webp|png)$/.test(name||'')&&fs.existsSync(path.join(site,name))){
  const mime=name.endsWith('webp')?'image/webp':name.endsWith('png')?'image/png':'application/octet-stream';
  res.writeHead(200,{'Content-Type':mime,'Cache-Control':'public, max-age=3600'});return fs.createReadStream(path.join(site,name)).pipe(res);
 }
 res.writeHead(404);res.end();
});
server.listen(+port,'127.0.0.1',()=>console.log('Only local diagnostic variants on',port));
