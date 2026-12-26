import assert from 'node:assert/strict';
import {readFile} from 'node:fs/promises';
import {classifyFrame,summaryOf} from '../../../examples/art_gallery/scan/glade-release-route.mjs';
const good=JSON.parse(await readFile(new URL('../../../docs/research/glade-release/creator-five-gb10.json',import.meta.url),'utf8'));
assert.ok(summaryOf(good));
for(const bad of [{p95RenderIntervalMs:null},{pixelSamples:0},{contextLosses:1},{waypoints:[]},{slowFramePercent:101}]){
  for(const i of [0,1]){
    const report=structuredClone(good);Object.assign(report.stages[i],bad);assert.equal(summaryOf(report),null);
  }
}
for(const [rgba,expected] of [
  [[0,0,0,255,0,0,0,0],'dark'], [[255,255,255,0],'empty'],
  [[0,0,0,130],'dark'], [[250,240,230,255],'visible']
])assert.equal(classifyFrame(Uint8Array.from(rgba)),expected);
console.log('Release report rejects invalid metrics, incomplete routes and invisible recovery frames.');
