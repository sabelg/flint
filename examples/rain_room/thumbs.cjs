const sharp=require('sharp'),fs=require('node:fs'),path=require('node:path');
const out=path.resolve(process.argv[2]),dest=path.join(out,'thumbs');
fs.mkdirSync(dest,{recursive:true});
(async()=>{for(let k=0;k<9;k++)await sharp(path.join(out,'view'+k+'.png')).resize(232,132).jpeg({quality:88}).toFile(path.join(dest,k+'.jpg'));})()
