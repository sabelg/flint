// Reserve a guaranteed base level and use the remaining vertex/index ranges
// for detail. Prices include rebased indices, transforms, IDs and the atlas.
// The cache is local to a renderer. Shared scenes never lose CPU pages unless
// the caller explicitly grants ownership (the standalone viewer does).
export function residency(scene,layout,tableBytes,options){
  const {pages,attrs,Index}=layout;
  const stride=attrs.length===4?17:13,unit=Index.BYTES_PER_ELEMENT;
  const fixed=tableBytes+(scene.atlas?.byteLength||0);
  const budget=options.gpuBudgetBytes??Infinity;
  if(!(budget>0))throw Error('Invalid GPU budget');
  let baseV=0,baseI=0;
  for(let id=0;id<pages.length;id+=2){
    const slot=pages[id];baseV+=slot.vertices;baseI+=slot.count;
  }
  const cost=(v,i)=>v*stride+i*unit;
  const min=fixed+cost(baseV,baseI),full=fixed+cost(layout.vertices,layout.indices);
  if(min>budget)throw Error('Base scene requires '+min+' GPU bytes');
  const stats={budget,evictions:0,generation:0,minimumBytes:min,fullBytes:full,tableBytes,atlasBytes:fixed-tableBytes};
  if(full<=budget)return {stats,vertices:layout.vertices,indices:layout.indices};
  const fraction=(budget-min)/(full-min);
  const capV=Math.floor(fraction*(layout.vertices-baseV)),capI=Math.floor(fraction*(layout.indices-baseI));
  let v=0,i=0,clock=0;
  const details=[];
  pages.forEach((slot,id)=>{
    if(id&1){details.push(id);slot.used=0;slot.enabled=false;return;}
    slot.vertex=v;slot.first=i;v+=slot.vertices;i+=slot.count;
  });
  function select(frame){
    clock++;
    const weight=id=>frame.wanted[id>>1];
    for(const id of details)if(weight(id))pages[id].used=clock;
    details.sort((a,b)=>weight(b)-weight(a)||pages[b].used-pages[a].used||a-b);
    let limitV=capV,limitI=capI;
    for(const id of details){
      const slot=pages[id];
      slot.enabled=slot.vertices<=limitV&&slot.count<=limitI&&(weight(id)>0||slot.uploaded);
      if(slot.enabled){limitV-=slot.vertices;limitI-=slot.count;}
    }
    let compact=false;
    for(const id of details){
      const slot=pages[id];
      if(!slot.enabled){
        if(slot.uploaded){slot.uploaded=false;stats.evictions++;compact=true;}
        if(options.ownPages)scene.release(id);
      }else if(!slot.uploaded&&scene.pages[id])compact=true;
    }
    if(compact){
      // A still-visible page may get a different vertex/index range.
      stats.generation++;
      let v=baseV,i=baseI;
      for(const id of details){
        const slot=pages[id];
        if(!slot.enabled||!scene.pages[id])continue;
        if(slot.vertex!==v||slot.first!==i)slot.uploaded=false;
        slot.vertex=v;slot.first=i;v+=slot.vertices;i+=slot.count;
      }
    }
    for(let j=0;j<frame.levels.length;j++){
      const id=frame.levels[j];
      if(id>=0&&(id&1)&&!pages[id].enabled){
        frame.levels[j]--;frame.coarse++;
        frame.triangles+=(pages[id-1].count-pages[id].count)/3;
      }
    }
  }
  return {vertices:baseV+capV,indices:baseI+capI,stats,select};
}
