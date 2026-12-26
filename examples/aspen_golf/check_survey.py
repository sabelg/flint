"""Validate the compiled WebGPU scene against the individual city route and pad features."""
from fairways import PADS, sand_edges
from survey import Path, data, layer, ax, ay, foot, np, sh, math, json

out = Path('../../build/golf')
with (out/'scene.bin').open('rb') as f:
    def count():
        return int(np.fromfile(f,'<u4',1)[0])
    def chunk():
        return np.fromfile(f,'<f4',count())
    f.seek(24+2*869**2)
    collision=chunk().reshape(-1,8)
    places=chunk().reshape(-1,8)
    water=chunk()
    items=[]
    for _ in range(count()):
        nv,ni=count(),count()
        f.seek(4*(nv*6+ni),1)
        items.append(np.fromfile(f,'<f4',count()*12).reshape(-1,12))
views={(int(a[0]),int(a[1])):a[2:] for a in places if a[0]!=3}
points=items[2]
markers=points[np.isclose(points[:,4],.219)&np.isclose(points[:,5],.198)][:,[0,2]]
assert len(markers)==132 and len(places)==541
polys={p['city_id']:g for p,g in layer('surfaces') if p['type']=='tee'}
for key in (k for segment in PADS for k in segment):
    assert sh.contains_xy(polys[key],*markers.T).sum()==2,key
poles=items[1][np.isclose(items[1][:,5],2.364)][:,[0,2]]
assert len(poles)==18
records=[]
for p,g in sorted(layer('holes'),key=lambda a:a[0]['hole']):
    n=p['hole']
    t,pin=np.array(g.coords)[[0,-1]]
    tx,_,tz,_,_,info=views[(1,n)]
    assert np.linalg.norm(t-[tx,tz])<.001 and info==p['par']*1000+p['black_yd']
    assert np.linalg.norm(pin-poles[n-1])<.001
    x,y,z,yaw,pitch,_=views[(10,n)]
    ray=np.array([math.sin(yaw),-math.cos(yaw)])
    assert np.linalg.norm(pin-[x,z]-77*ray)<.002
    prev=np.array(g.coords[-2])
    assert (pin-prev)@ray/np.linalg.norm(pin-prev)>.99999
    assert views[(9,n)][1]>views[(1,n)][1]+10
    records.append(dict(hole=n,par=p['par'],yards=p['black_yd'],pads=PADS[n-1],
                        route_m=round(g.length,1),route=list(g.coords)))
assert sum(row['yards'] for row in records)==7114 and sum(row['par'] for row in records)==71
sand=sand_edges(data,ax,ay,foot)
old=sh.union_all([g for p,g in layer('surfaces') if p['type']=='sand'])
new=sh.union_all(sand)
stats=dict(places=len(places),markers=len(markers),approaches=len(records),sand=len(sand),
           old_m2=round(old.area),fitted_m2=round(new.area),overlap_m2=round(old.intersection(new).area))
print(stats)

# Raster distances refer to centers of labeled ground pixels in the shipped
# texture. They bound regression against the reviewed traces, not path access.
from PIL import Image
labels=np.asarray(Image.open('art/survey.png'))[:,:,0]
def nearest_class(hole,start,code):
    ox,oz=records[hole-1]['route'][0 if start else -1]
    j,i=np.where(labels==code*20)
    distance=np.hypot((i+.5)*1336/3072-300-ox,(j+.5)*1336/3072-556-oz)
    return round(float(distance.min()),2)
distances=dict(tee7_path=nearest_class(7,True,5),pin12_path=nearest_class(12,False,5),
               pin15_pool=nearest_class(15,False,9))
assert 10 < distances['tee7_path'] < 15
assert 18 < distances['pin12_path'] < 24
assert 26 < distances['pin15_pool'] < 30
# Inspect the final instance stream rather than the source loops.
def sized(mesh,w,h,d):
    a=items[mesh]
    return a[np.isclose(a[:,4:7],[w,h,d],atol=.0001).all(axis=1)]
stations=sized(3,.317,1.48,.238)
stalls=sized(3,1.09,.017,1.361)
screens=items[6][items[6][:,3]==20]
controls=sized(0,.022,.062,.156)
washers=controls[controls[:,7]==0x7FD7DF]
dryers=controls[controls[:,7]==0xFFAE52]
assert (len(stations),len(stalls),len(screens),len(washers),len(dryers))==(4,8,6,20,26)
assert np.linalg.norm(stations[:,[0,2]].mean(axis=0)-[-11.33,32.72])<.1
room_counts=[]
for room in range(34,39):
    x,y,z,ang,_,depth=views[0,room]
    def machines(a):
        u,v=a[:,0]-x,a[:,2]-z
        side=u*math.cos(ang+.32)+v*math.sin(ang+.32)
        along=-u*math.sin(ang+.32)+v*math.cos(ang+.32)
        return int(((abs(side)<2.5)&(along<.476)&(along>.476-depth)).sum())
    room_counts.append([machines(washers),machines(dryers)])
assert room_counts==[[6,6],[3,6],[3,6],[4,4],[4,4]],room_counts
stats.update(screens=len(screens),stations=len(stations),ev_spaces=len(stalls),laundry=room_counts)
groups=places[places[:,0]==4,7]
allocation=np.histogram(groups,[.5,5.5,7.5,8.5,16.5])[0].tolist()
assert allocation==[41,46,51,58]
stats.update(distances_m=distances,allocation=allocation)
print(distances,allocation)
(out/'survey-check.json').write_text(json.dumps(dict(stats=stats,holes=records),indent=2))
