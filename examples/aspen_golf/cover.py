"""Offline land-cover cues, sampled in the same projected metres as the USGS mesh."""
from survey import ax, ay, foot, data, rio, np, Image
from urllib.parse import urlencode
from urllib.request import urlopen
from scipy.ndimage import gaussian_filter

def fetch():
    src=data.parent/'foothills.tif'
    if not src.exists():
        bbox=(ax-4000/foot,ay-6000/foot,ax+4000/foot,ay+2000/foot)
        url='https://gispub.cityofaspen.com/server/rest/services/Images/AspenArea_2024_WM/ImageServer/exportImage?'
        args=dict(f='image',bbox=','.join(map(str,bbox)),bboxSR=6428,imageSR=6428,
              size='1024,1024',format='tiff',interpolation='RSP_BilinearInterpolation',
              pixelType='U16',compression='LZ77',adjustAspectRatio='false',bandIds='0,1,2,3')
        b=urlopen(url+urlencode(args),timeout=100).read()
        if len(b)<20000:raise ValueError(b[:250])
        src.write_bytes(b)
    with rio.open(src) as ds:
        assert ds.width==1024 and ds.crs.to_epsg()==6428
        bands=ds.read().astype('f')/257
        print(ds.bounds,np.percentile(bands,[0,10,30,70,90,100],axis=(1,2)))
        Image.fromarray(bands[:3].transpose(1,2,0).astype('uint8')).resize((768,768)).save(data.parent/'foothills.jpg')
        return bands

def cover(bands):
    # Sample semantics only. Do not double-bake snow or aerial illumination
    # into the summer lighting. Unsurveyed texels retain the procedural relief.
    r,g,b,nir=bands
    z,x=np.indices(r.shape)
    x=(x+.5)*8000/1024-4000
    z=(z+.5)*8000/1024-2000
    valid=(np.minimum(r,b)>1)&(nir>0)
    red=(x>-100)&(x<875)&(z< -550)&(z> -1950)
    ferric=red*np.clip((r-g-3)/20,0,1)*np.clip((r-99)/35,0,1)
    # Late-spring snow ribbons south of town reveal the open trail network.
    mountain=(z>1180)&((x< -570)|((x>925)&(x<3390)))
    clear=mountain*np.clip((np.minimum(r,b)-158)/53,0,1)
    out=np.stack([gaussian_filter(ferric,1.35),gaussian_filter(clear,1.15),
                  gaussian_filter(valid.astype('f'),2)],axis=-1)
    assert np.sum(out[:,:,0]>.25)>40 and np.sum(out[:,:,1]>.35)>200
    Image.fromarray(np.rint(np.clip(out,0,1)*255).astype('uint8')).save('art/cover.png')
    print('Exposed, cleared cells:',int((out[:,:,0]>.25).sum()),int((out[:,:,1]>.35).sum()))
if __name__=='__main__':cover(fetch())
