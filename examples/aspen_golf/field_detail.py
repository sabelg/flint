"""Project sparse summer surface splats onto the Flint survey grid.
Offline only. No street-level photographs or source pixels are distributed.
"""
from survey import np, Image, Path, layer, ax, ay, foot, data, rio
from scipy.ndimage import distance_transform_edt
import struct

def bake():
    rng=np.random.default_rng(50313)
    scale=1336/3072
    mask=np.array(Image.open('art/survey.png'))[:,:,0]//20
    wet=distance_transform_edt(mask!=9)
    path=distance_transform_edt(mask!=5)
    with rio.open(data/'aerial_2024.tif') as ds:
        r,g,b=(ds.read(out_shape=(3,3072,3072),window=rio.windows.from_bounds(
            ax-300/foot,ay-780/foot,ax+1036/foot,ay+556/foot,ds.transform),
            resampling=rio.enums.Resampling.bilinear).astype('f'))
    sites=[(60,7),(89,-26),(790,147),(729,464),(334,357),(-52,-44),(-52,76)]
    for props,line in layer('holes'):
        for x,z in [line.coords[0],line.coords[-1]]:
            if all((x-u)**2+(z-v)**2>24**2 for u,v in sites):sites.append((x,z))
    # Average colour cues separated from the baked sun and aerial cast shadows.
    grains=[]
    for x,z in sites:
        j,i=round((z+556)/scale),round((x+300)/scale)
        v,u=np.mgrid[max(0,j-105):min(j+105,3072),max(0,i-105):min(i+105,3072)]
        k=mask[v,u]
        edge=(k==0)&((wet[v,u]<5.4)|(path[v,u]<5.2))
        rough=(k==0)&(g[v,u]>b[v,u]+5)&(g[v,u]>72)
        useful=edge|rough|((k==5)&(path[v,u]==0))|(k==10)
        if useful.sum()<24:continue
        p,q=v[useful],u[useful]
        weights=np.where(edge[useful],7.,np.where(rough[useful],1.,3.))
        ii=rng.choice(len(p),size=1536,p=weights/weights.sum())
        p,q=p[ii],q[ii]
        points=np.zeros(len(p),dtype=[('xz','<f4',2),('rgba','u1',4)])
        points['xz'][:,0]=(q+rng.uniform(.15,.85,len(q)))*scale-300
        points['xz'][:,1]=(p+rng.uniform(.15,.85,len(q)))*scale-556
        stone=(mask[p,q]!=0)
        flower=(~stone)&(path[p,q]<5.2)&(rng.random(len(p))<.155)
        vigor=np.clip((g[p,q]-b[p,q]-3)/30,0,1)
        colors=np.array([119-48*vigor,126-10*vigor,57+2*vigor]).T
        colors[stone]=np.array([172,157,132])
        colors[flower]=np.array([238,183,51])
        points['rgba'][:,:3]=np.clip(colors*rng.uniform(.82,1.095,(len(p),1)),0,255)
        points['rgba'][:,3]=np.where(stone,rng.integers(12,42,len(p)),np.where(flower,215,rng.integers(62,180,len(p))))
        grains.append((x,z,points))
    with open('art/field.bin','wb')as a,open('art/detail.bin','wb')as b:
        a.write(struct.pack('<4I',0x31444641,len(grains),256,1280))
        for x,z,points in grains:
            a.write(struct.pack('<ff',x,z))
            a.write(points[:256].tobytes())
            b.write(points[256:].tobytes())
    print(len(grains),'patches',len(grains)*1536,'samples')
if __name__=='__main__':bake()
