// Build helper for original 1K Poly Haven maps. Shipping builds use the packed WebP assets.
const sharp=require('sharp'),fs=require('fs'),path=require('path');
const folder=process.argv[2],size=process.argv[3]==='hd'?1024:512,dest=path.join(__dirname,size===1024?'textures/hd':'textures');
const entries=['brick_wall_08','oak_wood_planks','american_walnut_veneer','stacked_stone_wall','rectangular_paving','marble_01','denim_fabric_04','brown_leather','plastered_wall','snow_02'];
(async()=>{
  fs.mkdirSync(dest,{recursive:true});
  const credits=JSON.parse(fs.readFileSync(path.join(folder,'library.json')));
  const notes=['# Materials','','[Poly Haven CC0 assets](https://polyhaven.com/license) used for this local scene. The first packed map holds sRGB albedo. The second contains tangent normal X, normal Y and linear roughness.','','| Layer | Source | Artist |','|---|---|---|'];
  for(const [i,k] of entries.entries()){
    const info=credits[k];
    notes.push('| '+i+' | ['+info.name+'](https://polyhaven.com/a/'+k+') | '+Object.keys(info.authors).join(', ')+' |');
    const read=type=>sharp(path.join(folder,k+'_'+type+'.jpg')).resize(size,size).toColourspace('srgb').removeAlpha();
    const normal=await read('nor_gl').raw().toBuffer(),arm=await read('arm').raw().toBuffer();
    for(let t=2;t<normal.length;t+=3)normal[t]=arm[t-1];
    await read('Diffuse').webp({quality:87,effort:5}).toFile(path.join(dest,i+'-color.webp'));
    await sharp(normal,{raw:{width:size,height:size,channels:3}}).webp({quality:91,effort:5}).toFile(path.join(dest,i+'-surface.webp'));
  }
  if(size===512)fs.writeFileSync(path.join(dest,'CREDITS.md'),notes.join('\n')+'\n');
})().catch(e=>{console.error(e);process.exitCode=1});
