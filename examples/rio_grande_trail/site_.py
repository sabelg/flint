import numpy as np, urllib.request, urllib.parse, sys, os
from concurrent.futures import ThreadPoolExecutor
F=1200/3937; d=np.load('line.npz'); p=d['ft']; s=np.r_[0,np.cumsum(np.hypot(*np.diff(p,axis=0).T))]*F
q=np.arange(1000,1701,2.); X=np.interp(q,s,p[:,0]); Y=np.interp(q,s,p[:,1]); O=(X.mean(),Y.mean())
R=700  # metres half-size
def get(sv,b,w,h,fmt,out,**k):
    u='https://gispub.cityofaspen.com/server/rest/services/'+sv+'/ImageServer/exportImage?'+urllib.parse.urlencode(dict(bbox=','.join('%.3f'%v for v in b),bboxSR=6428,imageSR=6428,size=f'{w},{h}',format=fmt,f='image',**k))
    for a in range(4):
        try: open(out,'wb').write(urllib.request.urlopen(urllib.request.Request(u,headers={'User-Agent':'flint-trail'}),timeout=50).read()); return out,os.path.getsize(out)
        except Exception as e: err=e
    return out,err
if __name__=='__main__':
    b=(O[0]-R/F,O[1]-R/F,O[0]+R/F,O[1]+R/F); E=dict(pixelType='F32',interpolation='RSP_BilinearInterpolation')
    J=[(f'Derived/{t}',(b[0],b[1]+(b[3]-b[1])*i/4,b[2],b[1]+(b[3]-b[1])*(i+1)/4),2296,574,'tiff',f'{t[5:8]}{i}.tif',E) for t in('AspenDTM_2024','AspenDSM_2024') for i in range(4)]
    J+=[('Images/AspenArea_2024_WM',(b[0]+(b[2]-b[0])*i/4,b[1]+(b[3]-b[1])*j/4,b[0]+(b[2]-b[0])*(i+1)/4,b[1]+(b[3]-b[1])*(j+1)/4),2000,2000,'jpg',f'im{j}{i}.jpg',{}) for j in range(4) for i in range(4)]
    with ThreadPoolExecutor(5) as ex:
        for r in ex.map(lambda a:get(*a[:6],**a[6]),J): print(*r,flush=True)
