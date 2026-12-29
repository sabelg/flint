// Keep the full-size captures for review. Web thumbnails are only for
// picking a camera. The 3D viewer gets the original material maps.
const fs=require('fs'),path=require('path'),sharp=require('sharp');
const root=path.resolve(process.argv[2]);
(async()=>{
 const out=path.join(root,'netlify','thumbs');
 fs.mkdirSync(out,{recursive:true});
 for(const dir of ['suites','bedrooms','decks']){
   const sub=path.join(root,dir);
   const todo=fs.readdirSync(sub).filter(n=>dir==='bedrooms'?/^\d+-1\.webp$/.test(n):/^\d+\.webp$/.test(n));
   if(todo.length!==100)throw Error('Incomplete previews for '+dir);
   const worker=async()=>{
    while(todo.length){
     const name=todo.pop();
     await sharp(path.join(sub,name)).resize(432,270).webp({quality:71,effort:5}).toFile(path.join(out,dir+'-'+name));
    }
   };
   await Promise.all(Array.from({length:5},worker));
 }
})().catch(e=>{console.error(e);process.exitCode=1});
