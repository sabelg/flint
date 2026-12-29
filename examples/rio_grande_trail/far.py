import urllib.request,urllib.parse,cv2,numpy as np,rasterio
from concurrent.futures import ThreadPoolExecutor
from site_ import O,F
import os
def one(a):
    kind,x0,z0,s,n,out=a
    if os.path.exists(out) and os.path.getsize(out)>3000: return out,"have"
    b=f'{O[0]+x0/F},{O[1]-(z0+s)/F},{O[0]+(x0+s)/F},{O[1]-z0/F}'
    u,k=('https://elevation.nationalmap.gov/arcgis/rest/services/3DEPElevation/ImageServer/exportImage?',dict(format='tiff',pixelType='F32')) if kind=='h' else ('https://imagery.nationalmap.gov/arcgis/rest/services/USGSNAIPImagery/ImageServer/exportImage?',dict(format='jpg',bandIds='0,1,2'))
    for t in range(4):
        try:
            d=urllib.request.urlopen(urllib.request.Request(u+urllib.parse.urlencode(dict(bbox=b,bboxSR=6428,imageSR=6428,size=f'{n},{n}',f='image',interpolation='RSP_BilinearInterpolation',**k)),headers={'User-Agent':'Mozilla/5.0'}),timeout=110).read(); open(out,'wb').write(d); return out,len(d)
        except Exception as e: r=str(e)
    return out,r
J=[('h',-700,-700,1400,1400,'n.tif'),('h',-5000,-5000,10000,1000,'m.tif'),('h',-16000,-16000,32000,800,'w.tif')]
J+=[('i',-2000+1000*i,-2000+1000*j,1000,1000,f'a{j}{i}.jpg') for j in range(4) for i in range(4)]+[('i',-5000+2500*i,-5000+2500*j,2500,1000,f'b{j}{i}.jpg') for j in range(4) for i in range(4)]+[('i',-16000+8000*i,-16000+8000*j,8000,1000,f'c{j}{i}.jpg') for j in range(4) for i in range(4)]
with ThreadPoolExecutor(8) as ex:
    for r in ex.map(one,J): print(*r,end=' | ',flush=True)
for f in('n','m','w'): a=rasterio.open(f+'.tif').read(1); print(f,a.shape,a.min(),a.max())
