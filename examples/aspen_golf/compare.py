"""Diagnostic only. Compare plan masks on a common grid plus rough, unregistered view colors."""
from survey import data,layer,sh,np,Path,Image
from shapely import affinity
from rasterio.features import rasterize
from rasterio.transform import from_bounds
out=Path('../../build/golf')
with (out/'scene.bin').open('rb')as f:
    f.seek(24+2*869**2)
    b=np.fromfile(f,'<f4',int(np.fromfile(f,'<u4',1)[0])).reshape(-1,8)
ids=[11465,11473,11476,11478,11486,11494,11495,11503,11515,11530,11532,11535,11538,11541,11542,11543]
# main.mojo writes homes, then the club, then the remaining site features.
# The first club floor and the first tennis court bound those sections.
floors=b[b[:,7]==1]
first_club=next(i for i,(x,y,z,w,*_) in enumerate(floors) if w>31 and abs(x)<6 and abs(z)<6)
first_court=next(i for i,(x,y,z,*_) in enumerate(floors) if x < -50)
segments={'housing':floors[:first_club], 'club':floors[first_club:first_court]}
for name,bounds in [('club',(-27,-23,32,23)),('housing',(45,16,298,248))]:
    measured=[g for p,g in layer('buildings') if p['source_id'] in ([11563] if name=='club' else ids)]
    model=[]
    for x,y,z,w,h,d,a,t in segments[name]:
        # Ground plates and verandas, including narrow corners of the club deck.
        # Omit the detached 1.57 x 1.63 m external stair pads.
        if y>3 or (w<1.6 and d<1.65):continue
        g=affinity.rotate(sh.box(x-w/2,z-d/2,x+w/2,z+d/2),float(a),origin=(float(x),float(z)),use_radians=True)
        model.append(g)
    for ext,polys in [('mapped',measured),('model',model)]:
        rasterize(polys,out_shape=(600,800),transform=from_bounds(*bounds,800,600),default_value=255,dtype='uint8').tofile(out/(name+'.'+ext))
for label,render,photo in [('pond','v0-0','course12'),('terrace','v0-6','events13'),('shop','v0-4','course18')]:
    for ext,path in [('view',out/(render+'.jpg')),('reference',data.parent/'reference-check'/(photo+'.img'))]:
        (out/(label+'.'+ext)).write_bytes(Image.open(path).convert('RGBA').resize((320,200)).tobytes())
