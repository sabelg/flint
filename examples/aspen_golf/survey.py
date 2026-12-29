"""Reproject the source GIS survey offline, without linking GIS libraries into Flint."""
import json,math,sys,csv
from pathlib import Path
import numpy as np, rasterio as rio, shapely as sh, pyproj
from shapely.geometry import shape, Point
from PIL import Image, ImageDraw
data=Path('../../build/aspen-golf-data/Aspen-Golf-Club')
proj=pyproj.Transformer.from_crs(4326,6428,always_xy=True)
grid=json.loads((data/'grid.json').read_text())
ax,ay=grid['anchor_xy_ftUS'];foot=grid['metres_per_foot'];terrain=grid['anchor_elevation_m']
def trans(x,y):
    x,y=proj.transform(x,y)
    return (x-ax)*foot,(ay-y)*foot
def layer(name):
    for f in json.loads((data/(name+'.geojson')).read_text())['features']:
        yield f['properties'],sh.transform(shape(f['geometry']),trans,interleaved=False)
def study():
    with rio.open(data/'aerial_2024.tif') as a:im=Image.fromarray(np.moveaxis(a.read(),0,2))
    x0,z0=(ax-grid['bounds_wsen_ftUS'][0]),(grid['bounds_wsen_ftUS'][3]-ay)
    def xy(x,z):return (x0+x/foot,z0+z/foot)
    def crop(x,z,u,v,s,name):
        pic=im.crop((*xy(x,z),*xy(u,v)))
        pic.thumbnail(s);pic.save('../../build/aspen-golf-data/'+name+'.jpg',quality=94)
    crop(-285,-545,1030,765,(950,950),'territory')
    t=ImageDraw.Draw(im)
    for p,g in layer('buildings'):
        x,z=g.centroid.coords[0]
        if -165<x<440 and -130<z<290:
            c=np.array(g.minimum_rotated_rectangle.exterior.coords)
            d=c[1:]-c[:-1];w=np.linalg.norm(d,axis=1)
            t.line([xy(*q)for q in g.exterior.coords],fill='yellow',width=1)
            t.text(xy(x,z),str(p['source_id']),anchor='mm',fill='white',stroke_width=1,stroke_fill='black')
            if x>=40 or p['source_id']==11563:print(p['source_id'],round(x,2),round(z,2),round(max(w),2),round(min(w),2),round(np.arctan2(*d[w.argmax()][::-1])%np.pi,3),round(g.area))
    for x in range(-125,450,25):
        for z in range(-100,300,25):
            t.ellipse([u+v for v in (-3,3) for u in xy(x,z)],fill='#ffff44')
            if z%50==x%50==0:t.text(xy(x,z),f' {x} {z}',stroke_width=1,stroke_fill='black')
    crop(-138,-95,425,275,(1500,990),'envelope')
    print('Water',[(p['source_id'],p['layer'],round(g.area),list(np.round(g.centroid.coords[0],1)))for p,g in layer('water')if g.distance(Point(0,0))<140])
if __name__=="__main__" and "--study" in sys.argv:study()

# Common raster frame. The fine grid and outer skirt share their boundary samples.
def prepare():
    from scipy.ndimage import map_coordinates,gaussian_filter,maximum_filter
    from rasterio.features import rasterize
    from rasterio.transform import from_origin
    from shapely import affinity
    import struct
    rng=np.random.default_rng(307)
    # Share the exact 2 m site boundary with a set of expanding square rings.
    # The previous Cartesian skirt spent almost all its vertices on the axes.
    u,v=np.meshgrid(np.arange(869)-434,np.arange(869)-434)
    radius=np.maximum(abs(u),abs(v))
    f=np.maximum(0,radius-334)/100
    def position(t):
        ramp=860*t+11440*t**2.08
        sx=668+ramp+np.where(u>0,6600*t*t,0.)
        sz=668+ramp+7450*t*t
        denom=np.maximum(334,radius)
        return 368+u*sx/denom,112+v*sz/denom
    xx,zz=position(f)
    with rio.open('../../build/aspen-summit/USGS_13_n40w107.tif') as ds:
        inverse=pyproj.Transformer.from_crs(6428,4326,always_xy=True)
        lng,lat=inverse.transform(ax+xx/foot,ay-zz/foot)
        i,j=(~ds.transform)*(lng,lat)
        x0,y0=int(i.min())-16,int(j.min())-16
        win=rio.windows.Window(x0,y0,int(np.ptp(i))+33,int(np.ptp(j))+33)
        assert x0>=0 and y0>=0 and x0+win.width<ds.width and y0+win.height<ds.height
        raw=ds.read(1,window=win)
        h=map_coordinates(raw,(j-.5-y0,i-.5-x0),order=1)-terrain
        # Keep the actual high ridges that would otherwise fall between rings.
        outer=f>0.1
        crest=h[outer].copy()
        for dt in [-.004,-.002,.002,.004]:
            x,z=position(np.maximum(f+dt,0))
            lng,lat=inverse.transform(ax+x[outer]/foot,ay-z[outer]/foot)
            i,j=(~ds.transform)*(lng,lat)
            high=map_coordinates(raw,(j-.5-y0,i-.5-x0),order=1,mode='nearest')-terrain
            crest=np.maximum(crest,high)
        h[outer]+=(crest-h[outer])*.80
    def local(n,x,z,order=1):
        with rio.open(data/(n+'.tif'))as ds:
            i,j=(~ds.transform)*(ax+x/foot,ay-z/foot)
            return map_coordinates(ds.read(1),(j-.5,i-.5),order=order,mode='nearest')-terrain
    delta=np.maximum(np.abs(xx-368),np.abs(zz-112))
    blend=np.clip((delta-632)/36,0,1)
    city=local('ground_m',xx,zz)
    h=city+(h-city)*blend**2*(3-2*blend)
    print(h.min(),h.max()); assert h.min()>-440 and h.max()<2260
    S=3072
    mat=[];t=from_origin(-300,556,1336/S,1336/S)
    def burn(g,k):mat.append((affinity.scale(g,xfact=1,yfact=-1,origin=(0,0)),k))
    for kind,i in [('fairway',1),('tee',2),('green',3)]:
        for p,g in layer('surfaces'):
            if p['type']==kind: burn(g,i)
    from fairways import route_data, sand_edges
    sand=sand_edges(data,ax,ay,foot)
    for g in sand:
        burn(g,4)
        # Keep the surveyed bowl. Add a narrow worn lip below grid resolution.
        x0,z0,x1,z1=g.bounds
        cut=(xx>x0-2)&(xx<x1+2)&(zz>z0-2)&(zz<z1+2)
        dist=sh.distance(g.boundary,sh.points(xx[cut],zz[cut]))
        inside=sh.contains_xy(g,xx[cut],zz[cut])
        h[cut]+=np.where(inside,-.125,.042)*np.exp(-dist**2/3.8)
    for p,g in layer('roads'):burn(g.buffer(4.7 if '82' in p['short_name'] else 3.6),6)
    for p,g in layer('paths'):burn(g.buffer(1.18),5)
    # Meter offsets traced on the 2024 ortho. The municipal trail layer
    # omits these short service/cart paths. Do not connect across uncut turf.
    for ox,oz,width,pts in [
        (712.01,462.20,1.55,[(-12,-80),(-6,-65),(-1,-54),(2,-40),(6,-25),(11,-9),
            (14,0),(19,6),(26,10),(35,14),(43,16),(57,15),(69,12),(80,10)]),
        (712.01,462.20,1.06,[(43,16),(36,30),(29,42),(22,53),(17,59)]),
        (712.01,462.20,1.1,[(-28,-80),(-24,-67),(-21,-58),(-16,-53),(-9,-51),(-1,-53)]),
        (712.01,462.20,1.0,[(-80,16),(-69,22),(-64,32),(-58,43),(-48,52),(-37,60),(-34,67),(-31,80)]),
        (350.93,343.64,1.14,[(-54,-42),(-44,-33),(-33,-25),(-26,-15),(-22,-4),
            (-21,7),(-17,15),(-11,21),(-6,25),(4,28),(14,32),(26,38),(42,45)]),
        (788.48,114.28,1.12,[(-80,-51),(-62,-38),(-45,-26),(-35,-22),(-30,-17),
            (-28,-11),(-28,1),(-28,18),(-26,33),(-21,55),(-20,80)])]:
        burn(sh.LineString([(ox+u,oz+v) for u,v in pts]).buffer(width),5)
    # Parking court, paths around the golf house and Truscott's galleries.
    def orient(g):return affinity.rotate(g,33,origin=(0,0))
    burn(orient(sh.box(-62,10,42,86)),7)
    # Paving follows the apron and the curving walk beyond the deck.
    burn(orient(sh.box(-15.8,-10.3,16,10.3)),5)
    burn(orient(sh.LineString([(-50,-7),(-35,-4),(-21,-4),(-16,-9),(-6,-13),(5,-13),(15,-10),(22,-8),(28,-2),(31,5),(32,13),(30,23)]).buffer(2.18)),5)
    burn(orient(sh.box(-37,-7,-17,-1).buffer(2.5)),5)
    burn(orient(sh.box(-126,-8,21,-3)),5)
    burn(orient(sh.box(-44,-4,21,1)),5)
    burn(orient(sh.box(-126,39,-53,46)),5)
    burn(orient(sh.box(-5,-25,4,18)),5)
    # A narrower residential drive, parking pockets and paths through lawns.
    burn(orient(sh.LineString([(66,18),(99,16),(212,18),(252,19),(282,20)]).buffer(3.4)),7)
    for u0,u1 in [(82,113),(131,152),(158,186),(198,219),(227,243)]:
        burn(orient(sh.box(u0,12,u1,23).buffer(1.6)),7)
    for x in [82,108,126,149,174,196,220,244,265]:
        burn(orient(sh.LineString([(x-2,0),(x-2,6),(x+1,11),(x+1,19),(x,25),(x-2,32)]).buffer(.85)),5)
    for path in [[(226,154),(233,160),(243,163),(248,173),(257,181),(264,188),(273,188)],
                 [(219,192),(226,185),(237,182),(243,177),(248,173)],[(235,205),(241,201),(244,192),(253,185),(263,183)],
                 [(199,168),(215,170),(220,182),(230,187),(237,194)]]:
        burn(sh.LineString(path).buffer(1.05),5)
    # Bare ground under the new raised timber play area, including its apron.
    burn(orient(sh.box(305.0,16.48,314.2,25.6).buffer(.21)),10)
    # The north singles enclosure is separated by a seating strip. The kiosk
    # and viewing walk sit on the cross aisle between the two banks of courts.
    for x,z,w,d in [(-106.5,24.8,37.0,35.7),(-71.7,21.7,18.3,34.1),(-97.5,64.2,55.5,37.6)]:
        burn(orient(sh.box(x-w/2,z-d/2,x+w/2,z+d/2)),8)
    burn(orient(sh.box(-126,42,-65,46.7)),5)
    burn(orient(sh.box(-83.9,4,-78.5,43)),5)
    burn(orient(sh.LineString([(-21,-21),(-21,-42),(-37,-42)]).buffer(1.42)),5)
    burn(orient(sh.LineString([(-103,-38),(-33,-44)]).buffer(1.47)),5)
    for z in (12.5,23.5):
        burn(orient(sh.LineString([(91,z),(250,z),(275,19)]).buffer(2.2)),7)
    # Arc of the canopied parking and access drive around the eastern buildings.
    burn(orient(sh.LineString([(273,18),(283,1),(292,-8),(307,-10),(331,-5),(344,1),(348,13),(345,27),(333,36),(313,37),(298,34),(287,25),(273,18)]).buffer(4.06)),7)
    for p,g in layer('buildings'):
        if p['source_id'] in [11465,11473,11476,11478,11486,11494,11495,11503,11515,11530,11532,11535,11538,11541,11542,11543]:
            burn(g.buffer(1.2),5)
    for p,g in layer('roads'):
        if p['short_name']=='TRUSCOTT PL':burn(g.buffer(3.5),6)
    water=[];stones=[];basins=[]
    for p,g in layer('water'):
        burn(g,9)
        if g.area<18 or p['layer']!='WATER_LAKE':continue
        line=g.exterior
        q=np.array([line.interpolate(i).coords[0]for i in np.arange(0,line.length,.95)])
        lvl=np.percentile(local('ground_m',*q.T),30)
        basins.append((affinity.scale(g,xfact=1,yfact=-1,origin=(0,0)),len(water)+1))
        water.append([g.centroid.x,g.centroid.y,lvl,math.sqrt(g.area)])
        rings=sh.contains_xy(g,xx,zz)
        h[rings]=lvl-.03
        # Keep the high, reinforced edges. Low turf banks down to the water
        # are visible in the summer album. Sample along the outward normal.
        dx,dz=(np.roll(q,-1,axis=0)-np.roll(q,1,axis=0)).T
        scale=1.65/np.maximum(.05,np.hypot(dx,dz))
        nx,nz=-dz*scale,dx*scale
        side=np.where(sh.contains_xy(g,q[:,0]+nx,q[:,1]+nz),-1,1)
        lip=local('ground_m',q[:,0]+nx*side,q[:,1]+nz*side)
        from scipy.ndimage import gaussian_filter1d
        for (x,z),bank_h in zip(q,gaussian_filter1d(lip,2.7,mode='wrap')):
            if bank_h>lvl+.155: stones.append((x,z,lvl))
    # Intermittent, separate lower pool on the 15th approach. Keep its lip
    # at the terrain break. The inferred summer stage is not a survey datum.
    from scipy.ndimage import label
    from rasterio.features import shapes
    level=2401.80-terrain
    gx,gz=np.meshgrid(np.arange(776,808,.25),np.arange(136,178,.25))
    limits=sh.Polygon([(783,144),(789,140),(797,141),(802,151),(806,171),
                       (800,175),(795,163),(787,158),(782,149)])
    wet=(local('ground_m',gx,gz)<level)&sh.contains_xy(limits,gx,gz)
    ids,count=label(wet)
    assert count and wet.sum()>1200
    mask=ids==np.argmax(np.bincount(ids.flatten())[1:])+1
    geom=next(shapes(mask.astype('uint8'),mask=mask,
              transform=rio.Affine(.25,0,775.875,0,.25,135.875)))[0]
    pool=shape(geom).buffer(.27).buffer(-.27).simplify(.14)
    assert 80<pool.area<600
    # Same 146 m projected square, north up, 720 pixels. The edges are
    # hand traces from the 2012 and 2020 AspenArea municipal orthophotos.
    def trace(vertices):
        return sh.Polygon([(790+(x-360)*146/720,142+(z-360)*146/720) for x,z in vertices])
    wet12=trace([(330, 394), (334, 378), (347, 363), (360, 356), (375, 355), (389, 357), (399, 363), (405, 376), (406, 391), (411, 409), (420, 428), (422, 459), (422, 472), (413, 499), (396, 505), (388, 486), (375, 468), (351, 446), (337, 426), (332, 412)])
    wet20=trace([(342, 385), (346, 374), (352, 367), (363, 363), (375, 364), (387, 369), (397, 378), (401, 390), (399, 408), (403, 426), (412, 445), (418, 465), (422, 480), (416, 491), (406, 487), (397, 477), (383, 459), (368, 448), (351, 433), (344, 419)])
    # Preserve one fixed stone margin. Small registration differences between
    # captures must never make the smaller water stage extend beyond the larger.
    outer=wet12.union(pool).union(wet20)
    inner=wet20.intersection(pool)
    bank15=outer.buffer(.72)
    burn(bank15,10)
    burn(pool,9)
    water.append([pool.centroid.x,pool.centroid.y,level,math.sqrt(pool.area)])
    h[sh.contains_xy(pool,xx,zz)]=level-.03
    for t0 in np.arange(0,bank15.exterior.length,.71):
        pt=bank15.exterior.interpolate(t0)
        stones.append((pt.x,pt.y,float(local('ground_m',np.array([pt.x]),np.array([pt.y]))[0])))
    print("15th seasonal basin",round(pool.area),round(pool.distance(Point(788.482,114.281)),2))
    # Approximate the run and pools on 18 from the May 2024 orthophoto.
    # The city lake polygons omit this intermittent narrow reach.
    reach=sh.LineString([(77.4,-4.5),(81.1,-10.6),(84.9,-15.1),(84.3,-20.9),
        (85.2,-25.3),(84.8,-29.9),(86.4,-33),(90.6,-39.6),(89.6,-46.8),
        (93.8,-53.3),(94.3,-56.5),(97.2,-63.4),(98.4,-67.6)])
    creek=reach.buffer(1.08)
    for x,z,w in [(85.2,-22,3.06),(90,-41,1.85),(93.5,-53.7,1.73)]:
        creek=creek.union(affinity.scale(Point(x,z).buffer(w),yfact=1.62))
    burn(creek.buffer(.67),10)
    burn(creek,9)
    for j in np.arange(0,creek.exterior.length,.68):
        pt=creek.exterior.interpolate(j)
        level=float(local('ground_m',np.array([pt.x]),np.array([pt.y]))[0])
        stones.append((pt.x,pt.y,level-.09))
    bank=sh.contains_xy(creek.buffer(1.28),xx,zz)
    bed=sh.contains_xy(creek,xx,zz)
    h[bank]-=.078
    h[bed]-=.105
    labels=rasterize(mat,out_shape=(S,S),transform=t,fill=0,dtype='uint8')
    with rio.open(data/'aerial_2024.tif') as ort:
        buf=ort.read(out_shape=(3,S,S),window=rio.windows.from_bounds(ax-300/foot,ay-780/foot,ax+1036/foot,ay+556/foot,ort.transform),resampling=rio.enums.Resampling.bilinear)
    lum=np.average(buf,axis=0,weights=[.25,.61,.14]).astype('f')
    # Keep the large patterns of grass color, remove baked photographic cast shadows.
    light=np.clip(gaussian_filter(lum,2),65,176)
    variation=np.clip(128+(light-113)*.68,83,180)
    bare=(labels==0)&(buf[0].astype('f')>buf[1].astype('f')-5)&(lum>125)
    # Pale tree crowns and spring grading must not turn into yellow turf.
    variation[bare]=np.minimum(160,variation[bare]+9)
    variation[(labels==0)&(variation<101)]=101
    # The classified map is numeric data, sampled without sRGB conversion.
    out=np.stack([labels*20,variation.astype('uint8'),np.clip(gaussian_filter((labels==9).astype('f'),3)*255,0,255).astype('uint8')],axis=-1)
    # Water carries a one-based plane in green. Zero denotes running
    # water. Values >= 224 encode the stage membership of the final basin.
    assert len(water)<128
    planes=rasterize(basins,out_shape=(S,S),transform=t,fill=0,dtype='uint8')
    out[labels==9,1]=96+planes[labels==9]
    stage=rasterize([(affinity.scale(g,xfact=1,yfact=-1,origin=(0,0)),value)
                      for g,value in [(bank15,224),(outer,228),(pool,230),(inner,231)]],
                      out_shape=(S,S),transform=t,fill=0,dtype='uint8')
    assert np.all(np.isin(labels[stage>0],[9,10]))
    out[stage>0,1]=stage[stage>0]
    print("15th stage areas (m2)",[round(np.count_nonzero((stage&i)!=0)*(1336/S)**2,1)for i in [1,2,4]])
    Image.fromarray(out).save('art/survey.png')
    # Individual inventory positions, with a local canopy-height estimate.
    trees=[]
    with rio.open(data/'surface_m.tif') as ds:
        dsm=ds.read(1);dt=ds.transform
    with rio.open(data/'ground_m.tif') as ds:canopy=dsm-ds.read(1)
    for p,g in layer('trees'):
        x,z=g.x,g.y
        i,j=map(int,(~dt)*(ax+x/foot,ay-z/foot))
        peak=np.percentile(canopy[j-3:j+4,i-3:i+4],94)
        species=p['species'].lower()
        kind=1 if any(k in species for k in ('fir','spruce','pine','juniper')) else 2 if 'aspen' in species else 0
        trees.append([x,z,np.clip(peak,3.1,30),kind])
    assert len(trees)==1923
    # Add isolated unmapped crowns in the shelter belt. Exclude roofs, courts and turf.
    roofs=rasterize([(g.buffer(2),1)for _,g in layer('buildings')],out_shape=canopy.shape,transform=rio.Affine(2*foot,0,(grid['bounds_wsen_ftUS'][0]-ax)*foot,0,2*foot,(ay-grid['bounds_wsen_ftUS'][3])*foot))
    from scipy.spatial import cKDTree
    tree=cKDTree(np.array(trees)[:,:2])
    smooth=gaussian_filter(canopy,1.8)
    jj,ii=np.where((smooth==maximum_filter(smooth,13))&(smooth>5)&(roofs==0))
    for i,j in zip(ii,jj):
        u,v=dt*(i+.5,j+.5);x,z=(u-ax)*foot,(ay-v)*foot
        if not (-299<x<1035 and -555<z<779) or labels[int((z+556)*S/1336),int((x+300)*S/1336)]!=0 or tree.query([x,z])[0]<5:continue
        # A tall canopy peak need not have a trunk below it. Preserve the
        # opening visible in the orthophoto along the west end of tee eleven.
        if 293<x<342 and abs(z-(309.65-.087*(x-293.88)))<4.25:continue
        trees.append((x,z,min(smooth[j,i]+1,26),int(rng.choice(3,p=[.45,.35,.2]))))
    # Tree line on the surrounding foothills. Use sparse *groups* on the
    # elevation surface, with angular gaps for clearings and exposed stone.
    forest=[]
    for ring in range(2,31):
        for edge in range(4):
            for along in range(102+ring*2):
                j=int(434+(334+ring)*(rng.uniform(-1.,1.)))
                i=434+(334+ring)*(1 if edge<2 else -1)
                a,b=(i,j) if edge%2 else (j,i)
                x,z,y=xx[a,b],zz[a,b],h[a,b]
                cover=math.sin(x*.012+math.sin(z*.013))+.81*math.sin(z*.016)+.44*math.cos(x*.021+z*.009)
                if y>790 or cover<-.45 or (y<52 and cover<1.06):continue
                forest.append((x,z,y,rng.uniform(9.5,19.0)))
    holes,markers=route_data(layer)
    print('Fitted sand areas',len(sand),'Tee pairs',len(markers))
    with open('site.survey','wb')as f:
        np.round((h+450)*24).astype('<u2').tofile(f)
        for arr in (holes,markers,trees,water,stones,forest):
            f.write(struct.pack('<I',len(arr)));np.asarray(arr,dtype='<f4').tofile(f)
    print('Survey',h.shape,len(holes),len(trees),len(water),len(stones),len(forest))
if __name__=='__main__':prepare()
