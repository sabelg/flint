// Offline packer for Poly Haven's 2K Radiance skies. Keep the upper hemisphere
// in WebGPU RGB9E5 so interpolation runs in linear light, including the solar disc.
// node pack_sky.cjs input.hdr art/sky.gz
const fs=require('node:fs'),zlib=require('node:zlib');
const data=fs.readFileSync(process.argv[2]);
const size=data.toString('latin1',0,256).match(/-Y (\d+) \+X (\d+)\n/);
if(!size||+size[1]!==1024||+size[2]!==2048)throw Error('Expected a 2K Radiance sky');
let cursor=size.index+size[0].length;
const w=2048,h=512,output=Buffer.alloc(4*w*h),scan=Buffer.alloc(w*4);
for(let y=0;y<h;y++){
 if(data.readUInt16BE(cursor)!==514||data.readUInt16BE(cursor+2)!==w)throw Error('Invalid scanline');
 cursor+=4;
 for(let c=0;c<4;c++){
  for(let x=0;x<w;){
   const n=data[cursor++],run=n>128,count=run?n-128:n;
   if(!count||x+count>w||cursor+(run?1:count)>data.length)throw Error('Invalid RGBE packet');
   for(let k=0;k<count;k++)scan[4*(x++)+c]=data[run?cursor:cursor++];
   if(run)cursor++;
  }
 }
 for(let x=0;x<w;x++){
  const p=x*4,e=Math.max(0,Math.min(31,scan[p+3]-113));
  const scale=2**(scan[p+3]-112-e);
  const channel=k=>Math.min(511,Math.round((scan[p+k]+.5)*scale));
  output.writeUInt32LE((channel(0)|(channel(1)<<9)|(channel(2)<<18)|(e<<27))>>>0,4*(y*w+x));
 }
}
fs.writeFileSync(process.argv[3],zlib.gzipSync(output,{level:9}));
