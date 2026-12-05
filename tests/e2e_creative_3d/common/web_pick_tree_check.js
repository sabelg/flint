// Compare static acceleration against the mutable geometry triangle walk.
const fs = require("node:fs");
const path = require("node:path");
const assert = require("node:assert/strict");
const source = fs.readFileSync(path.join(__dirname, "../../../tools/sketch_pick.js"), "utf8");
const createPicker = new Function(source + "\nreturn createFlintPicker")();
const identity = [1,0,0,0, 0,1,0,0, 0,0,1,0, 0,0,0,1];

function grid(indexed) {
  const positions = [], uvs1 = [], indices = [];
  for (let y=0; y<12; y++) for (let x=0; x<12; x++) {
    const start = positions.length/3, corners = [[x,y],[x+1,y],[x+1,y+1],[x,y+1]];
    for (const i of indexed ? [0,1,2,3] : [0,1,2,0,2,3]) {
      positions.push(...corners[i],0);
      uvs1.push(corners[i][0]/12, corners[i][1]/12);
    }
    if (indexed) for (const i of [0,1,2,0,2,3]) indices.push(start+i);
  }
  return {vertices: positions.length/3, source:{positions,uvs1,indices}, positionRevision:0, topologyRevision:0};
}

function check(indexed, matrix) {
  const mesh = grid(indexed);
  const draws = [7,3].map(handle => ({handle, id:0, matrix, uvMask:1}));
  const resolve = d => d;
  const tree = createPicker([mesh],draws,resolve);
  const mutable = createPicker([{...mesh,mutable:true}],draws,resolve);
  function compare(x,y) {
    const ox=matrix[0]*x+matrix[4]*y+matrix[12], oy=matrix[1]*x+matrix[5]*y+matrix[13];
    const ray=[ox,oy,10,0,0,-1,resolve];
    const result=tree.intersect(...ray);
    assert.deepEqual(result, mutable.intersect(...ray));
    return result;
  }
  for (const n of [0,.25,.5,1,3,5,8,12]) {
    compare(n,n);
    compare(n, 12-n);
  }
  const hit=compare(.25,.25);
  assert.deepEqual(hit.ids,[7,0,1]); // Both triangles own the diagonal; the earlier draw and triangle win.
  assert(Math.abs(hit.values[4] - .25/12) < 1e-8 && Math.abs(hit.values[5] - .25/12) < 1e-8);
  assert.equal(compare(-2,-2),null);
}
for (const indexed of [false,true]) {
  check(indexed,identity);
  check(indexed,[-2,.25,0,0, .5,1,0,0, 0,0,0,0, 5,-3,2,1]); // Shear, reflection and zero depth scale.
}
const editable=grid(true);
const resolve=d=>d, draw={handle:42,id:0,matrix:identity};
const query=createPicker([editable],[draw],resolve);
const ray=[.2,.3,10,0,0,-1,resolve];
assert.equal(query.intersect(...ray).ids[1],1);
editable.source.indices.fill(0);
editable.topologyRevision++;
assert.equal(query.intersect(...ray),null);
editable.source.indices.splice(0,6,0,1,2,0,2,3);
for(let i=0; i<editable.source.positions.length; i+=3) editable.source.positions[i]+=20;
editable.positionRevision++;
assert.equal(query.intersect(...ray),null);
assert.equal(query.intersect(20.2,.3,10,0,0,-1,resolve).ids[0],42);
console.log("Static pick tree matched scalar rays on corners, shared ties, UV1, flattened transforms and mesh edits.");
