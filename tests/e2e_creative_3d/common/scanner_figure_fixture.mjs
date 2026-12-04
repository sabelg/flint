// Synthetic views and landmarks shared by the gallery scanner tests.
import {readFileSync} from 'node:fs';
import {pathToFileURL} from 'node:url';
import {actingGLB, readScan} from '../../../examples/art_gallery/scan/acting-asset.mjs';
import {encodeGLB} from '../../../examples/art_gallery/scan/asset.mjs';
import {reconstruct} from '../../../examples/art_gallery/scan/reconstruct.mjs';
import {joints, makeTake, solveFrame} from '../../../examples/art_gallery/scan/rig.mjs';

const width = 128, height = 180;
export function makeView(index, count=8) {
  const mask = new Uint8Array(width * height);
  const angle = index * 2 * Math.PI / count;
  const scale = 142 + index;
  function sphere(x, y, z, radius) {
    const u = width / 2 + index - 3 + (x * Math.cos(angle) - z * Math.sin(angle)) * scale;
    const v = height - 12 - index - y * scale;
    const r = radius * scale;
    for (let row = Math.max(0, Math.floor(v-r)); row <= Math.min(height-1, Math.ceil(v+r)); row++) {
      for (let col = Math.max(0, Math.floor(u-r)); col <= Math.min(width-1, Math.ceil(u+r)); col++) {
        if ((col-u)**2 + (row-v)**2 <= r*r) mask[row*width+col] = 1;
      }
    }
  }
  sphere(0, .90, 0, .092);
  for (let i = 0; i <= 24; i++) {
    const t = i/24;
    sphere(0, .47 + .34*t, 0, t > .83 ? .065 : .112);
    for (const side of [-1, 1]) {
      sphere(side * (.065 + .06*t), .44 - .39*t, .014*t, .047);
      sphere(side * (.09 + .17*t), .72 - .28*t, .018*t, .039);
    }
  }
  return {mask, w:width, h:height};
}

export function actor(reach) {
  const marks=Array.from({length:33},()=>({x:0,y:0,z:0,visibility:1}));
  const assign=(i,[x,y,z])=>{marks[i]={x,y:-y,z:-z,visibility:1}};
  assign(7,[.04,.91,0]);assign(8,[-.04,.91,0]);
  for(let side=0;side<2;side++) {
    [11,13,15,19,23,25,27,31].forEach((n,k)=>assign(n+side,joints[4+side*8+k][2]));
  }
  assign(15,[.28,.525+reach,.008]);
  return marks;
}
export const armFrames=()=>Array.from({length:12},(_,i)=>{
  const image=actor(i*.02);
  return {...solveFrame(image,image,1),time:i/12};
});

// CLI: pass a JPEG atlas on standard input to write the scanner's animated GLB.
if (process.argv[1] && import.meta.url === pathToFileURL(process.argv[1]).href) {
  const views = Array.from({length: 8}, (_, i) => makeView(i));
  const mesh = reconstruct(views, 1.72, 54);
  const scan = readScan(encodeGLB(mesh, readFileSync(0)).buffer);
  process.stdout.write(actingGLB(makeTake(armFrames()), scan));
}
