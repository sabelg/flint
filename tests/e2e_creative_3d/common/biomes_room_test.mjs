// Two concurrent mining attempts must award one log across the entire room.
import assert from 'node:assert/strict';
import {randomUUID} from 'node:crypto';
import {biomesRequest} from '../../../examples/art_gallery/transfer/biomes-room.mjs';

const values=new Map();
const bucket={
  async list(){return {objects:[]}},
  async get(key){return values.get(key)},
  async put(key,body,options){
    if(options && values.get(key)?.etag!==options.onlyIf.etagMatches)return null;
    const record={etag:randomUUID(),uploaded:new Date(),async json(){return JSON.parse(body)}};
    values.set(key,record);return record;
  }
};
const region=new Uint8Array(64*64*48);
const cell=17+29*64+15*4096;
region[cell]=3;
const env={BUCKET:bucket,ASSETS:{fetch:async()=>new Response(region)}};
function send(path,player,op){
  const data=JSON.stringify({player,pose:[17.5,15,27.5,0,0],op});
  return biomesRequest(new Request('https://gallery.example/api/biomes'+path,{
    method:'POST',headers:{'Content-Type':'application/json','Content-Length':String(data.length)},body:data
  }),env);
}
const a=randomUUID(),b=randomUUID();
const room=await (await send('',a)).json();
const path='/'+room.id;
assert.equal((await send(path,b)).status,200);
const mine={kind:1,seq:1,cell,expected:3};
const results=await Promise.all([send(path,a,mine),send(path,b,mine)]);
assert.deepEqual(results.map(r=>r.status).sort(),[200,409]);
const winner=results[0].ok?a:b;
const replay=await (await send(path,winner,mine)).json();
assert.equal(replay.bag[3],1);
assert.equal(replay.edits[cell],256);
assert.equal(replay.version,1);
assert.equal(replay.players.length,1);
assert.ok(!JSON.stringify(replay).includes(winner));
assert.equal((await send(path,winner,{kind:2,seq:2,cell,material:4})).status,409);
assert.equal((await send(path,winner,{kind:2,seq:2,cell,material:3})).status,200);
const resumed=await (await send(path,winner)).json();
assert.equal(resumed.edits[cell],259);
assert.equal(resumed.bag[3],0);
console.log('Shared crossing conflict, replay, inventory and rejoin checks passed.');

const {tend,gardenTick,SEED,GRAIN,GROW_MS}=await import('../../../examples/art_gallery/transfer/biomes-garden.mjs');
const field=new Map([[cell,132]]),plots={},harvestBag={};
const get=i=>field.get(i)||0,put=(i,b)=>field.set(i,b),now=1700000000000;
tend(plots,cell,get,put,harvestBag,now,()=>.049);
assert.equal(harvestBag[SEED],1);
put(cell,1);tend(plots,cell,get,put,harvestBag,now);
assert.equal(get(cell),77);
tend(plots,cell,get,put,harvestBag,now);
const plant=cell+4096;
assert.equal(get(plant),203);
gardenTick(plots,get,put,now+GROW_MS/2);
assert.equal(get(plant),204);
put(plant+4096,4);gardenTick(plots,get,put,now+GROW_MS/2);
gardenTick(plots,get,put,now+GROW_MS);
assert.equal(plots[plant].grown,GROW_MS/2);
put(plant+4096,0);gardenTick(plots,get,put,now+GROW_MS);
gardenTick(plots,get,put,now+1.5*GROW_MS);
tend(plots,plant,get,put,harvestBag,now+1.5*GROW_MS,()=>.19);
assert.equal(harvestBag[GRAIN],1);assert.equal(harvestBag[SEED],1);assert.equal(get(plant),0);
console.log('Seed collection, sunlight, two-hour maturation and harvest passed.');
