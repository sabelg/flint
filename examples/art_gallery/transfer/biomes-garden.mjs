// Compact item and visual IDs used by the Flint crossing. Crop clocks are in milliseconds.
export const SEED=220, GRAIN=221, SWITCH_GRASS=132, SOIL=77, FIRST_STAGE=203, LAST_STAGE=207;
export const GROW_MS=2*3600000, WATER_MS=24*3600000, WILT_MS=5*WATER_MS;
const layer=64*64, cells=layer*48;
const edibleCrop=b=>b>=FIRST_STAGE&&b<=LAST_STAGE;
const passable=b=>b===0||b===192;
function sunlit(cell,get){
  for(let i=cell+layer;i<cells;i+=layer)if(!passable(get(i)))return false;
  return true;
}
function tickPlot(plot,now){
  const dt=Math.max(0,now-plot.at);
  if(plot.sun)plot.grown=Math.min(GROW_MS,plot.grown+Math.min(dt,Math.max(0,plot.wetUntil-plot.at)));
  plot.at=Math.max(plot.at,now);
}
function appearance(plot,now){
  if(now>plot.wetUntil+WILT_MS&&plot.grown<GROW_MS)return LAST_STAGE;
  return FIRST_STAGE+Math.floor(Math.ceil(100*plot.grown/GROW_MS)/33);
}
// Settle clocks before terrain changes and recompute sunlight afterwards.
export function gardenTick(plots,get,put,now){
  let changed=false;
  for(const [key,p] of Object.entries(plots)){
    const i=Number(key);tickPlot(p,now);p.sun=sunlit(i,get);
    const v=appearance(p,now);
    if(get(i)!==v){put(i,v);changed=true}
  }
  return changed;
}
export function tend(plots,cell,get,put,bag,now,random=Math.random){
  const b=get(cell);
  const earn=(id,n)=>{bag[id]=(bag[id]||0)+n};
  if(b===SWITCH_GRASS){
    put(cell,0);
    if(random()<.05){earn(SEED,1);return 'Found a wheat seed.'}
    return 'Gathered Switch Grass. Keep looking for seeds.';
  }
  if(b===1||b===2){put(cell,SOIL);return 'Tilled the soil.'}
  if(b===SOIL){
    const above=cell+layer;
    if(above>=cells||get(above)!==0||!sunlit(above,get))throw Error('Plant in open sunlight.');
    if(!(bag[SEED]>0))throw Error('Gather wild Switch Grass to find wheat seeds.');
    if(Object.keys(plots).length>=128)throw Error('Harvest an existing plot before planting another.');
    earn(SEED,-1);plots[above]={at:now,grown:0,wetUntil:now+WATER_MS,sun:true};
    put(above,FIRST_STAGE);return 'Wheat planted. It matures after two hours of sun.';
  }
  if(edibleCrop(b)){
    const plot=plots[cell];if(!plot)throw Error('Crop data unavailable.');
    tickPlot(plot,now);
    let message;
    if(appearance(plot,now)===LAST_STAGE){message='Cleared wilted wheat.'}
    else if(plot.grown>=GROW_MS){
      earn(GRAIN,1);message='Harvested wheat.';
      if(random()<=.2){earn(SEED,1);message='Harvested wheat and a seed.'}
    }else{earn(SEED,1);message='Recovered the seed from the young crop.'}
    put(cell,0);delete plots[cell];return message;
  }
  throw Error('Aim at grass, dirt, tilled soil or planted wheat.');
}
export function isPlanted(b){return edibleCrop(b)}
export function protectedSoil(plots,cell){return Object.hasOwn(plots,cell+layer)}
