// Regression for the inherited basis, portable object identity and atomic replacement.
import assert from "node:assert/strict";
import fs from "node:fs";
import vm from "node:vm";
const source = fs.readFileSync(new URL("../../../tools/sketch_edits.js", import.meta.url), "utf8");
const storage = new Map();
const SceneEdits = vm.runInNewContext(source+"\nFlintSceneEdits", {
    localStorage: {getItem:k=>storage.get(k),setItem:(k,v)=>storage.set(k,v)}
});
const matrix = [0,0,-2,0, 0,3,0,0, 4,0,0,0, 12,4,-1,1];
const edited = SceneEdits.transform(matrix,Math.PI/2,.5,[-1,3,6]);
const expected = [-1,0,0,0,0,1.5,0,0,0,0,-2,0,11,7,5,1];
assert.ok(edited.every((v,i)=>Math.abs(v-expected[i])<1e-5));
const valid = value=>typeof value?.hidden==="boolean";
const original = new SceneEdits("example",["barn","tree"],valid);
original.change("tree",{hidden:true});
original.undo();
assert.equal(original.values.size,0);
original.redo();
const rebuilt = new SceneEdits("example",["new-tree","tree","barn"],valid);
assert.equal(rebuilt.values.get("tree").hidden,true);
const file = original.serialize();
assert.throws(()=>rebuilt.replace(rebuilt.decode(file.replace('"example"','"other"'))));
assert.throws(()=>rebuilt.replace(rebuilt.decode(file.replace('"tree"','"missing"'))));
assert.equal(rebuilt.serialize(),file);
console.log("Portable identity, atomic validation and parent-aware transform passed.");
