const {chromium}=require('playwright'),path=require('node:path'),fs=require('node:fs'),assert=require('node:assert/strict');
const out=path.resolve(__dirname,'../../build/golf'),url=process.env.URL||'http://127.0.0.1:8737/';
(async()=>{
 const browser=await chromium.launch({headless:false,executablePath:process.env.CHROME||'/usr/bin/google-chrome',args:['--window-position=-2600,-1800','--disable-backgrounding-occluded-windows']});
 try{
 const mobile=!!process.env.TOUCH;
 const page=await browser.newPage({viewport:mobile?(process.env.WIDE?{width:844,height:390}:{width:390,height:844}):{width:1280,height:760},deviceScaleFactor:mobile?2:1,isMobile:mobile,hasTouch:mobile});
 const errors=[];
 page.on('pageerror',e=>{errors.push(e.message);console.log('error',e.message.slice(0,900))});
 page.on('console',m=>{if(m.type()==='error')errors.push(m.text());if(errors.length<4)console.log(m.type(),m.text().slice(0,1250))});
 const entry=new URL(url);
 if(process.env.CLEAN)entry.searchParams.set('clean','1');
 if(process.env.LIGHT)entry.searchParams.set('light',process.env.LIGHT);
 await page.goto(entry.href);await page.waitForFunction(()=>window.aspen?.frames>=3||!document.getElementById('status').innerText.includes('Preparing'),null,{timeout:30000});
 if(!await page.evaluate(()=>!!window.aspen))throw Error(await page.locator('#status').textContent());
 console.log(await page.evaluate(()=>[aspen.renderer.adapter,aspen.views.length,aspen.loc,aspen.scene.meshes.map(m=>m.data.length/12)]));
 for(const id of process.argv.slice(2)){
    await page.evaluate(id=>{aspen.jump(aspen.areas.get(id));},id);
    await page.evaluate(()=>new Promise(r=>requestAnimationFrame(()=>requestAnimationFrame(()=>requestAnimationFrame(r)))));
    await page.screenshot({path:path.join(out,(mobile?(process.env.WIDE?'w':'m'):'v')+id+'.jpg'),quality:93});
 }
 if(process.env.CLEAN)await page.evaluate(()=>document.body.classList.remove('off'));
 assert.deepEqual(await page.evaluate(()=>[aspen.views.length,aspen.areas.size,...Array.from({length:11},(_,i)=>aspen.views.filter(v=>v[0]===i).length)]),[541,541,41,18,18,20,196,196,8,6,2,18,18]);
 const initialLight=entry.searchParams.get('light')==='sunset';
 const toggle=page.locator('#light');
 assert.equal(await toggle.getAttribute('aria-pressed'),String(initialLight));
 if(mobile)await toggle.tap();else await page.keyboard.press('KeyL');
 assert.equal(await toggle.getAttribute('aria-pressed'),String(!initialLight));
 await page.waitForFunction(n=>aspen.frames>=n+3,await page.evaluate(()=>aspen.frames));
 await toggle.click();
 assert.equal(await toggle.getAttribute('aria-pressed'),String(initialLight));
 assert(await page.locator('.options').evaluate(m=>m.getBoundingClientRect().right<=innerWidth+1));
 const result=await page.evaluate(async()=>{
    function assertAirborne(a,v){if(!a.flying||a.loc[1]-a.height(v[2],v[4])<10)throw Error("invalid aerial start "+v[1]);}
    const a=aspen,bad=[],homes=[],map=new Set(),stairs=[],flights=[],failedExit=[],back=[],green=[];
    let count=0;
    for(const v of a.views){
      const [g,n,x,y,z,angle]=v;a.jump(v);if(g===9||g===10||g===0&&[11,12,25].includes(n)){assertAirborne(a,v);continue;}
      if(!Number.isFinite(a.support(x,z,a.feet)))bad.push(g+'-'+n);
      if(g===1||g===2||g===6){let steps=0;for(let j=0;j<19;j++)if(a.step(Math.sin(angle)*.09,-Math.cos(angle)*.09))steps++;
        if(steps!==19)green.push([g,n,steps]);}
      if(g!==5)continue;
      map.add(n);
      let j=0;
      for(;j<36;j++)if(!a.step(Math.sin(angle)*.086,-Math.cos(angle)*.086)){homes.push([n,j]);break}
      for(let k=0;k<j;k++)if(!a.step(-Math.sin(angle)*.086,Math.cos(angle)*.086)){failedExit.push([n,k]);break}
      count++;
    }
    const allocation=[0,0,0,0];
    for(const v of a.views)if(v[0]===4)allocation[v[7]<6?0:v[7]<8?1:v[7]===8?2:3]++;
    if(allocation.join()!=='41,46,51,58')throw Error('Truscott counts '+allocation);
    const boxes=a.scene.boxes;
    for(let i=0;i<boxes.length;i+=8){
      if(boxes[i+7]!==2)continue;
      const [x,y,z,w,h,,angle]=boxes.slice(i,i+7);
      let sx=Math.cos(angle),sz=Math.sin(angle);
      a.jump([3,1,x-sx*(w/2+.5),y+1.6,z-sz*(w/2+.5),angle,0]);
      const steps=72,t=(w+1)/steps;
      for(let j=0;j<steps;j++)if(!a.step(sx*t,sz*t)){stairs.push([flights.length,j,x,z]);break}
      if(Math.abs(a.feet-y-h)>.04)stairs.push([flights.length,'height',a.feet,y+h]);
      for(let j=0;j<steps;j++)if(!a.step(-sx*t,-sz*t)){back.push([flights.length,j]);break}
      if(Math.abs(a.feet-y)>.04)back.push([flights.length,a.feet,y]);
      flights.push(i);
    }
    // Approach every home from its ground gallery, using the same walking
    // rules as manual input. A route fails if it falls off a floor.
    const routes=[],wings=[];let routeCount=0;
    for(const p of a.views){
      if(p[0]===3)wings.push({group:p,doors:[]});
      if(p[0]===5)wings.at(-1).doors.push(p);
    }
    for(const {group,doors} of wings){
      const y=group[3]-1.65, ground=doors.filter(p=>Math.abs(p[3]-1.58-y)<.05);
      // A laundry can make the spacing asymmetric. Opposite end doors
      // are still equidistant from the central stair landing.
      const ax=(ground[0][2]+ground.at(-1)[2])/2,az=(ground[0][4]+ground.at(-1)[4])/2;
      const angle=doors[0][5],c=Math.cos(angle),s=Math.sin(angle);
      for(const p of doors){
        routeCount++;
        const levels=Math.round((p[3]-1.58-y)/3.08);
        const x=(p[2]-ax)*c+(p[4]-az)*s;
        a.jump([3,1,ax-3.23*c,y+1.6,az-3.23*s,angle,0]);
        let error=null;
        function walk(u,v){
          if(error)return;
          const dx=ax+c*u-s*v-a.loc[0],dz=az+s*u+c*v-a.loc[2];
          const n=Math.ceil(Math.hypot(dx,dz)/.09);
          for(let i=0;i<n;i++)if(!a.step(dx/n,dz/n)){
            error=[u,v,i,n];return;
          }
        }
        for(let l=0;l<levels;l++){
          walk(-3.23,0);walk(-3.23,1.73);walk(3.23,1.73);walk(3.23,0);
        }
        walk(x,0);walk(x,-3.096);
        if(error||Math.abs(a.feet-p[3]+1.58)>.07)routes.push([p[1],error,a.feet]);
      }
    }
    const passages=[];
    for(const [id,steps] of [['0-2',132],['0-3',159],['0-4',66],['0-5',35],['0-6',45],['0-15',12],['0-17',13],['0-18',10],['0-19',18],['0-7',42],['0-16',37],['0-20',18],['0-21',42],['0-22',42],['0-23',38],['0-24',24],['0-26',38],['0-27',19],['0-28',22],['0-29',40],['0-8',22],['0-39',36],['0-40',9]]){
      const point=a.areas.get(id);a.jump(point);
      for(let k=0;k<steps;k++)if(!a.step(.08*Math.sin(point[5]),-.08*Math.cos(point[5]))){passages.push([id,k]);break}
    }
    // Reach the gallery, cross the service aisle to the rear wall
    // (or through to the winter garden in the long wing), and return.
    for(let n=34;n<=38;n++){
      const p=a.areas.get('0-'+n),theta=p[5]+.32;a.jump(p);
      const span=p[7]+(n===34?1.08:0.25);
      for(const distance of [1.31,-span,span-1.31]){
        const count=Math.ceil(Math.abs(distance)/.06),step=distance/count;
        for(let j=0;j<count;j++)if(!a.step(-Math.sin(theta)*step,Math.cos(theta)*step)){
          passages.push(['laundry',n,distance,j]);break;
        }
      }
    }
    // Approach and leave every charging space along its center line.
    const entry=a.areas.get('0-39'),bearing=entry[5]-.459;
    const east=Math.cos(bearing),south=Math.sin(bearing);
    let baysWalked=0;
    for(const side of [-1,1])for(let j=0;j<4;j++){
      const u=(j-1.5)*2.81+4.984,v=side*7.5-7.852;
      const x=entry[2]+u*east-v*south,z=entry[4]+u*south+v*east;
      a.jump([0,39,x,a.height(x,z)+1.6,z,bearing,0]);
      for(const dir of [1,-1])for(let k=0;k<67;k++){
        if(!a.step(south*.08*side*dir,-east*.08*side*dir)){
          passages.push(['parking',side,j,k]);break;
        }
      }
      if(Math.hypot(a.loc[0]-x,a.loc[2]-z)>.01)passages.push(['return',side,j]);
      baysWalked++;
    }
    // Traverse the shop, lobby, grill and patio as one continuous route.
    const hall=a.areas.get('0-3'),angle=hall[5],c=Math.cos(angle),s=Math.sin(angle);
    a.jump(hall);
    let lastX=0,lastZ=5.5;
    for(const [x,z] of [[0,0],[-10.65,0],[-10.65,2.16],[-11.35,2.16],[-11.35,4.35],[-11.35,2.432],[-13.81,2.432],[-13.81,4.061],[-13.81,2.432],
      [-9.12,2.432],[-9.12,4.337],[-9.12,2.432],[-10.65,2.432],[-10.65,0],
      [-4.102,0],[-4.102,-2.928],[-3.94,-2.928],[-3.94,-4.445],[-3.94,-2.928],
      [-6.91,-2.928],[-6.91,-4.445],[-6.91,-2.928],[-4.102,-2.928],[-4.102,0],
      [-2.81,0],[-2.81,3.06],[-6.96,3.06],[-6.96,4.74],[-2.59,4.74],[-2.59,0.28],[-4.52,0.28],[-2.59,0.28],[-2.59,4.74],
      [-6.96,4.74],[-6.96,3.06],[-2.81,3.06],[-2.81,0],[5.7,0],[5.7,-1.75],[7.678,-1.75],[7.678,-2.32],[12.993,-2.32],[12.993,2.109],[17.164,2.109],[17.164,-.117],
      [17.164,4.737],[17.164,2.109],[12.993,2.109],[12.993,-2.32],[7.678,-2.32],[7.678,-3.15],
      [8.48,-3.15],[8.48,-4.21],[9.05,-4.21],[10.76,-5.92],[12.06,-5.92],[12.06,-4.04],[16.63,-4.04],[16.63,-2.48],[20.983,-2.48],[20.983,.43],[22,.43]]){
      const steps=Math.ceil(Math.hypot(x-lastX,z-lastZ)/.067);
      const dx=(c*(x-lastX)-s*(z-lastZ))/steps,dz=(s*(x-lastX)+c*(z-lastZ))/steps;
      let ok=true;
      for(let i=0;i<steps;i++)if(!a.step(dx,dz)){passages.push(['through-walk',x,z,i]);ok=false;break}
      if(!ok)break;
      lastX=x;lastZ=z;
    }
    a.jump(a.areas.get('0-0'));
    return {baysWalked,allocation,routeCount,routes,blocked:bad,doors:homes,exits:failedExit,tested:count,unique:map.size,stairsUp:stairs,stairsDown:back,flights:flights.length,startingPaths:green,passages};
 });
 console.log(JSON.stringify(result));
 if(process.env.ALL_VIEWS){
   // Read a small frame after a complete WebGPU submission at each destination.
   // Keep these synchronous readbacks out of the walking timing loop below.
   result.renderChecks=await page.evaluate(async()=>{
     const test=document.createElement('canvas');test.width=48;test.height=32;
     const g=test.getContext('2d',{willReadFrequently:true});
     const screen=document.getElementById('stage'),blank=[];
     const records=[];
     for(const [id,v] of aspen.areas){
       aspen.jump(v);aspen.draw();g.drawImage(screen,0,0,48,32);
       const rgba=g.getImageData(0,0,48,32).data;
       let lo=255,hi=0,sum=0;
       for(let i=0;i<rgba.length;i+=4){
         const y=.213*rgba[i]+.715*rgba[i+1]+.072*rgba[i+2];
         lo=Math.min(lo,y);hi=Math.max(hi,y);sum+=y;
       }
       if(hi-lo<5||hi<10||lo>248)blank.push(id);
       records.push([id,Math.round(sum/(48*32)),Math.round(hi-lo)]);
       if(records.length%8===0)await new Promise(resolve=>requestAnimationFrame(resolve));
     }
     aspen.jump(aspen.areas.get('0-0'));
     return {count:records.length,blank,records};
   });
   console.log('Readbacks',result.renderChecks.count,'blank',result.renderChecks.blank.slice(0,12));
   assert.equal(result.renderChecks.count,541);assert.deepEqual(result.renderChecks.blank,[]);
 }
 const control=await page.evaluate(()=>[...aspen.loc,aspen.yaw]);
 if(mobile){
    const client=await page.context().newCDPSession(page);
    const pt=await page.locator('#pad').boundingBox();
    const touch=(type,touchPoints)=>client.send('Input.dispatchTouchEvent',{type,touchPoints});
    const a={x:pt.x+pt.width*.5,y:pt.y+pt.height*.09,id:1},b={x:212,y:321,id:2};
    await touch('touchStart',[a]);await touch('touchStart',[a,b]);
    await touch('touchMove',[a,{...b,x:278}]);await page.waitForTimeout(350);
    await touch('touchEnd',[]);
 }else{
    await page.keyboard.down('KeyW');await page.mouse.move(500,245);await page.mouse.down();await page.mouse.move(609,246,{steps:5});await page.mouse.up();await page.waitForTimeout(330);await page.keyboard.up('KeyW');
 }
 const moved=await page.evaluate(()=>[...aspen.loc,aspen.yaw]);
 result.controlDistance=Math.hypot(moved[0]-control[0],moved[2]-control[2]);result.controlYaw=Math.abs(moved[3]-control[3]);
 await page.locator('#explore').click();await page.locator('#group').selectOption('4');
 assert.equal(await page.locator('#places button').count(),196);
 assert(await page.locator('#guide').evaluate(m=>m.scrollWidth<=m.clientWidth+1));
 await page.locator('#places button').last().click();
 assert.equal(await page.locator('#title').textContent(),'Home 196');
 await page.locator('#mode').click();assert(await page.evaluate(()=>aspen.flying));
 if(mobile){
   for(const id of ['up','down']){
     const free=await page.locator('#'+id).evaluate(b=>{
       const rect=b.getBoundingClientRect();
       return b===document.elementFromPoint(rect.x+rect.width/2,rect.y+rect.height/2);
     });
     assert(free,id+' flight button obscured');
   }
 }
 await page.locator('#mode').click();
 for(const group of ['9','10']){
    await page.locator('#explore').click();await page.locator('#group').selectOption(group);
    assert.equal(await page.locator('#places button').count(),18);
    await page.locator('#places button').last().click();
    assert(await page.evaluate(()=>aspen.flying));
    assert.match(await page.locator('#subtitle').textContent(),/410 yd/);
 }
 await page.locator('#explore').click();await page.locator('#group').selectOption('1');
 assert.equal(await page.locator('#places button').count(),18);
 await page.locator('#map').click({position:{x:100,y:100}});assert(await page.locator('#guide').isHidden());
 result.frames=await page.evaluate(async()=>{
    const a=aspen,metrics=[];
    for (const k of ['0-0','1-7','0-9','4-85','0-10','1-11','0-12','0-13','0-4','0-5','0-6','0-15','0-17','0-18','0-19','0-20','0-23','0-25','9-7','10-18','7-3','0-26','0-39','0-40','10-15','0-35']){
      a.jump(a.areas.get(k));a.keys.add('KeyW');a.keys.add('ArrowRight');
      let ts=[];for(let i=0;i<22;i++)ts.push(await new Promise(r=>requestAnimationFrame(r)));
      a.keys.clear();let times=ts.slice(3).map((t,j)=>t-ts[j+2]).sort((x,y)=>x-y);
      metrics.push([k,Math.round(19000/(ts[21]-ts[2])*10)/10,Math.round(times[17]*10)/10]);
    }return metrics;
 });
 result.errors=errors;result.size=await page.evaluate(()=>[innerWidth,innerHeight,document.getElementById('stage').width,document.getElementById('stage').height]);
 console.log('input and frames',result.controlDistance,result.controlYaw,result.frames);
 fs.writeFileSync(out+'/'+(mobile?(process.env.WIDE?'landscape':'touch'):(process.env.URL?.startsWith('file:')?'standalone':'desktop'))+'-audit.json',JSON.stringify(result,null,2));
 assert.equal(errors.length,0);assert.equal(result.tested,196);assert.equal(result.routeCount,196);assert.equal(result.unique,196);
 assert.equal(result.flights,40);assert(result.controlDistance>.15&&result.controlYaw>.075);
 for(const key of ['routes','blocked','doors','exits','stairsUp','stairsDown','startingPaths','passages'])assert.deepEqual(result[key],[],key);
 console.log('PASS',result.size);
 }finally{await browser.close()}
})().catch(e=>{console.error(e);process.exitCode=1})
