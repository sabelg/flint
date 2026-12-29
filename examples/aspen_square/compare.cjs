const sharp=require('sharp'),path=require('node:path'),fs=require('node:fs'),cp=require('node:child_process');
const [, ,folder,photo,view='3']=process.argv;
(async()=>{
  for(const [img,key] of [[photo,'reference'],[path.join(folder,'shot'+view+'.jpg'),'render']]){
    const pixels=await sharp(img).resize(320,200,{fit:'cover'}).ensureAlpha().raw().toBuffer();
    fs.writeFileSync(path.join(folder,key+'.rgba'),pixels);
  }
  cp.execFileSync(path.join(folder,'compare'),[path.join(folder,'render.rgba'),path.join(folder,'reference.rgba')],{stdio:'inherit'});
})().catch(e=>{console.error(e);process.exitCode=1});
