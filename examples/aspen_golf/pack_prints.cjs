// Texture atlas built solely from eight in-engine WebGPU camera captures.
// CLEAN=1 node test.cjs 0-0 0-6 0-12 0-13 1-7 1-15
// Copy those v*.jpg into a day folder. Capture 0-0, 0-8 and 0-12 with
// LIGHT=sunset and copy them into dusk. Run node pack_prints.cjs <parent>.
const sharp=require('sharp'),path=require('node:path');
const frames=['day/v1-7','dusk/v0-0','day/v0-12','day/v0-13','day/v0-0','dusk/v0-8','day/v1-15','dusk/v0-12'];
(async()=>{
 const captures=await Promise.all(frames.map(async(id,i)=>({
   input:await sharp(path.join(process.argv[2],id+'.jpg')).resize(512,256).png().toBuffer(),
   left:(i%2)*512,top:Math.floor(i/2)*256
 })));
 await sharp({create:{width:1024,height:1024,channels:3,background:'#172924'}})
   .composite(captures).jpeg({quality:95}).toFile(path.join(__dirname,'art','prints.jpg'));
})().catch(e=>{console.error(e);process.exitCode=1});
