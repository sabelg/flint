import * as T from 'three';
import { GLTFLoader } from 'three/addons/loaders/GLTFLoader.js';
import { configureOrbit, installWalk } from './navigation.js';
import { installCartography } from './cartography.js';

const $ = id => document.getElementById(id);
const target = '/file/' + location.pathname.split('/').pop() + '/';
async function asset(kind) {
  const r = await fetch(target + kind);
  if (!r.ok) throw Error('Unavailable layer ' + kind);
  return r;
}

async function review() {
  const meta = await (await asset('map')).json();
  const jobs = await (await fetch('/flights')).json();
  const active = jobs.find(f=>f.key===location.pathname.split('/').pop());
  const surface = new URLSearchParams(location.search).has('surface');
  if(active?.title && active.title !== active.key){
    document.querySelector('h1').textContent = active.title;
    document.title = active.title + ' · Flint Studio';
  }
  $('coverage').textContent = active?.coverage || '';
  if(active?.products.surface){
    $('switch').hidden=false;
    $('switch').href=location.pathname+(surface ? '' : '?surface');
    $('switch').textContent=surface?'Inspect estimated terrain':'Inspect textured surface';
  }
  $('fullscreen').onclick=async()=>{
    try {
      if(document.fullscreenElement) await document.exitFullscreen();
      else await document.documentElement.requestFullscreen();
    } catch(e) { $('status').textContent=e.message; }
  };
  document.addEventListener('fullscreenchange',()=>{
    $('fullscreen').textContent=document.fullscreenElement?'Exit fullscreen':'Fullscreen';
  });
  const canvas = $('view');
  const scene = new T.Scene(), camera = new T.PerspectiveCamera(52, 1, .05, 5000);
  const renderer = new T.WebGLRenderer({ canvas, antialias: true });
  renderer.setClearColor(0x1a272f);
  const orbit = configureOrbit(camera, canvas);
  const draw = () => renderer.render(scene, camera);
  const manager = new T.LoadingManager();
  manager.setURLModifier(url => {
    if (!url.startsWith('blob:')) throw Error('Only embedded textures are supported');
    return url;
  });
  const loader = new GLTFLoader(manager);
  if(surface){
    const { DRACOLoader } = await import('three/addons/loaders/DRACOLoader.js');
    loader.setDRACOLoader(new DRACOLoader().setDecoderPath('/three/examples/jsm/libs/draco/gltf/'));
  }
  const file = await loader.parseAsync(await (await asset(surface?'surface':'glb')).arrayBuffer(), '');
  const model = file.scene;
  scene.add(model);
  if(surface){
    // ODX exports local Z-up geometry. Inspect separately from DTM measurements.
    model.rotation.x = -Math.PI/2;
    model.position.sub(new T.Box3().setFromObject(model).getCenter(new T.Vector3()));
    $('travel').disabled = true;
    $('eye').disabled = true;
    $('note').textContent = 'Reconstructed surface · Free flight only. Return to estimated terrain for ground follow and measurements.';
  }
  const mesh = model.getObjectByProperty('isMesh', true);
  model.traverse(part=>{
    if(!part.isMesh) return;
    const map=part.material.map;
    if(map) map.anisotropy = Math.min(8, renderer.capabilities.getMaxAnisotropy());
    // Photographic colors already include lighting.
    part.material = new T.MeshBasicMaterial({map,side:T.DoubleSide});
  });
  const box = new T.Box3().setFromObject(model);
  const center = box.getCenter(new T.Vector3());
  const extent = box.getSize(new T.Vector3()).length();
  camera.far = Math.max(500,extent*10);
  orbit.addEventListener('change',draw);
  const resize = () => {
    camera.aspect = innerWidth / innerHeight;
    camera.updateProjectionMatrix();
    renderer.setPixelRatio(Math.min(2,devicePixelRatio));
    renderer.setSize(innerWidth,innerHeight,false);
    draw();
  };
  addEventListener('resize',resize);
  const number = el => T.MathUtils.clamp(Number(el.value),Number(el.min),Number(el.max));
  const exit = installWalk({camera, orbit, canvas, button:$('walk'), status:$('status'),
    model:()=>model, size:()=>extent, draw, grounded:()=>$('travel').value==='walk',
    eye:()=>number($('eye')),speed:()=>number($('speed'))});
  $('travel').onchange = $('eye').onchange = exit;
  $('home').onclick = () => {
    exit();
    camera.position.copy(center).addScaledVector(new T.Vector3(.1,.78,.59),extent);
    orbit.target.copy(center);
    orbit.update();
    resize();
  };
  $('home').click();
  $('status').textContent = 'Drag to orbit · Right drag to pan · Scroll to zoom';
  if (surface) return;
  if (!meta.metric) {
    $('note').textContent = 'Local frame. Absolute position, height and scale unavailable. Speeds use local units.';
    return;
  }
  const controls = await installCartography({meta,asset:()=>asset('lines'),model,scene,camera,orbit,canvas,draw});
  if(location.hash==="#contours") { controls.setInterval(1); controls.setMode("atlas"); }
  // ODX reports projected camera centers in the same metric frame as the terrain.
  const shots = active?.products.shots ? await fetch(target+'shots') : null;
  if (shots?.ok) {
    const [east,north,base] = meta.origin;
    const locations = [];
    for (const f of (await shots.json()).features) {
      const t = f.properties.translation;
      if (!Array.isArray(t) || t.length!==3 || !t.every(Number.isFinite)) continue;
      locations.push(new T.Vector3(t[0]-east, t[2]-base, north-t[1]));
    }
    if (locations.length) {
      const cameras = new T.Points(new T.BufferGeometry().setFromPoints(locations),
        new T.PointsMaterial({color:0xff8027, size:8, sizeAttenuation:false}));
      scene.add(cameras);
      cameras.visible = false;
      $('poseControl').style.display='flex';
      $('poses').onchange = () => {
        cameras.visible=$('poses').checked;
        $('poseCount').textContent = cameras.visible ?
          locations.length+' estimated camera centers. Visibility below foliage is unknown.' : '';
        draw();
      };
    }
  }
  const points=[],ray = new T.Raycaster();
  const path = new T.Line(new T.BufferGeometry(), new T.LineBasicMaterial({color:0xffb160,depthTest:false}));
  path.renderOrder=9;
  scene.add(path);
  $('clear').onclick=()=>{
    $('profile').hidden=true;
    points.length=0;path.visible=false;$('metrics').textContent='';draw();
  };
  canvas.addEventListener('pointerup',e=>{
    if(!e.shiftKey) return;
    ray.setFromCamera({x:2*e.clientX/innerWidth-1,y:1-2*e.clientY/innerHeight},camera);
    const hit=ray.intersectObject(mesh)[0];
    if(!hit)return;
    if (points.length) {
      const a=points.at(-1), b=hit.point;
      const length=Math.hypot(b.x-a.x,b.z-a.z);
      const samples=Math.max(2,Math.min(96,Math.ceil(length/.5)));
      const probe=new T.Raycaster(), down=new T.Vector3(0,-1,0);
      const heights=[], rows=['distance_m,east_m,north_m,estimated_height_m'];
      for (let i=0; i<=samples; i++) {
        const p=a.clone().lerp(b,i/samples).setY(box.max.y+1);
        probe.set(p,down);
        const surface=probe.intersectObject(mesh,false)[0];
        const h=surface ? surface.point.y+meta.origin[2] : null;
        heights.push(h);
        rows.push([length*i/samples,meta.origin[0]+p.x,meta.origin[1]-p.z,h].join(','));
      }
      const valid=heights.filter(Number.isFinite);
      $('profile').hidden=!valid.length;
      if (valid.length) {
        const low=Math.min(...valid),high=Math.max(...valid);
        const ctx=$('chart').getContext('2d');
        ctx.clearRect(0,0,500,155);
        ctx.beginPath();
        ctx.lineWidth=3;
        ctx.strokeStyle='#a4efdc';
        heights.forEach((h,i)=>{
          if (h===null) return;
          const x=5+490*i/samples, y=141-126*(h-low)/Math.max(.01,high-low);
          if (i===0 || heights[i-1]===null) ctx.moveTo(x,y);
          else ctx.lineTo(x,y);
        });
        ctx.stroke();
        $('range').textContent=length.toFixed(1)+' m horizontal · '+low.toFixed(2)+' to '+high.toFixed(2)+
          ' m elevation · '+(heights.length-valid.length)+' missing samples';
        $('save').onclick=()=>{
          const a=document.createElement('a');
          a.download='estimated-profile-'+meta.crs.replace(':','-')+'.csv';
          a.href=URL.createObjectURL(new Blob([rows.join('\n')],{type:'text/csv'}));
          a.click();
          setTimeout(()=>URL.revokeObjectURL(a.href),1000);
        };
      }
    }
    points.push(hit.point);
    path.geometry.dispose();
    path.geometry=new T.BufferGeometry().setFromPoints(points.map(p=>p.clone().setY(p.y+.1)));
    path.visible=true;
    let distance=0,area=0;
    points.forEach((p,i)=>{
      const q = points[(i+1)%points.length];
      if(i+1<points.length) distance+=p.distanceTo(q);
      area+=p.x*q.z-p.z*q.x;
    });
    $('metrics').textContent=points.length+' marks · 3D segments '+distance.toFixed(2)+' m · ΔH '+
      (hit.point.y-points[0].y).toFixed(2)+' m · plan area '+Math.abs(area/2).toFixed(2)+' m²';
    draw();
  });
}
review().catch(e=>{$('status').textContent=e.message;console.error(e)});
