// Plan view shares room extents and IDs with the physical camera collision test.
function plan(f){
  const ns='http://www.w3.org/2000/svg',chart=$('chart');
  chart.replaceChildren();
  for(const b of $('plans').children)b.setAttribute('aria-pressed',String(f===+b.dataset.level));
  function add(tag,attrs,label){
    const el=document.createElementNS(ns,tag);
    for(const [k,v] of Object.entries(attrs))el.setAttribute(k,v);
    if(label)el.textContent=label;chart.append(el);return el;
  }
  function rect(x,z,w,d,c){return add('rect',{x:x-w*.5,y:z-d*.5,width:w,height:d,fill:c,rx:.43})}
  function text(x,z,s,size=1.63,col='#eee8dd'){
    return add('text',{x,y:z,'font-size':size,fill:col,'text-anchor':'middle','dominant-baseline':'central'},s)
  }
  function zone(x,z,w,d,c,name,cb,size=1.63){
    const btn=rect(x,z,w,d,c);
    if(cb){
      btn.setAttribute('role','button');btn.setAttribute('tabindex','0');
      btn.setAttribute('aria-label',String(name));btn.onclick=cb;
      btn.onkeydown=e=>{if(e.key==='Enter'||e.key===' '){e.preventDefault();cb()}};
    }
    text(x,z,String(name),size);
  }
  const hall='#495659',lane='#2b3d43',wood='#81593f',blue='#316066';
  text(0,-32,'D U R A N T    S T R E E T',1.52,'#b6c4c5');
  text(0,34,'C O O P E R    A V E N U E',1.52,'#b6c4c5');
  if(f>=0){
    rect(0,20,79.6,18.4,lane);
    if(f<3)rect(0,-18.46,76,16.31,lane);
    if(!f){
      zone(0,20,12.24,18.2,wood,'Lobby',()=>go(1));
      for(let j of [-1,1]){
        zone(j*14.55,20,16.3,18.2,hall,j===1?'Café':'Wool',()=>{preset=false;closePanels();look([j*14.55,1.6,27.97],[j*14.55,1.31,22])});
        zone(j*31.31,20,16.3,18.2,hall,j===1?'Ski shop':'Bakery',()=>{preset=false;closePanels();look([j*31.31,1.6,27.97],[j*31.31,1.36,22])});
      }
      zone(-30.4,-19.7,14.9,13.1,hall,'Sport',()=>{preset=false;closePanels();look([-30.4,1.6,-14.1],[-30.4,1.4,-20])});
    }
    zone(-13,4.12,11.5,6.26,'#287981','Pool',()=>go(2));
    for(const [x,z] of [[-12.76,-3],[-18.6,-5.4]])rect(x,z,3.7,3.7,'#287981');
    zone(10.25,-5.77,13.6,7.41,hall,'Meeting',()=>go(8));
    text(4,4.83,'C O U R T Y A R D',1.26,'#a4b6b8');
    for(const [[x,y,z],[n,d,w]] of rooms)if(Math.round(y/3.2)===f){
      zone(x,z+d*.5,w-.259,Math.abs(d)-.218,n>=200?wood:blue,n,()=>visit(n),2.29);
    }
  }else{
    zone(0,20,79.6,18.4,hall,'Cooper parking',()=>go(10));
    zone(0,-15.5,79.6,23,hall,'Durant parking',()=>floorChange(cores[1],-1));
    zone(18.38,-18.1,14.5,6.31,blue,'Fitness',()=>go(9));
  }
  for(const c of cores)if(f<=c.top){
    zone(0,c.z+2.41*c.a,6.14,4.21,'#a07849','Lift',()=>floorChange(c,f),1.52);
  }
  if(level===f){
    add('circle',{cx:pos[0],cy:pos[2],r:1.27,fill:'#fbdb94',stroke:'#132027','stroke-width':.4});
    add('path',{d:'M0 -3.3 L-1.02 -1.47 L1.02 -1.47Z',fill:'#ffcf79',transform:'translate('+pos[0]+' '+pos[2]+') rotate('+yaw*180/Math.PI+')'});
  }
}
for(let f=-1;f<=3;f++){
  const b=document.createElement('button');b.dataset.level=f;b.textContent=f<0?'B':String(f+1);
  b.onclick=()=>plan(f);$('plans').append(b);
}
$('seePlan').onclick=()=>{show('floorPlan');plan(level)};
$('returnMap').onclick=()=>show('map');
