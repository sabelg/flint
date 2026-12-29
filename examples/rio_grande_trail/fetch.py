import json,math,os,urllib.request,urllib.parse,io
import numpy as np
from PIL import Image
D=os.path.dirname(os.path.abspath(__file__))
def utm(lat,lon):
    a=6378137.;f=1/298.257222101;k0=.9996;e2=f*(2-f);ep=e2/(1-e2);la=math.radians(lat);lo=math.radians(lon+105)
    N=a/math.sqrt(1-e2*math.sin(la)**2);T=math.tan(la)**2;C=ep*math.cos(la)**2;A=lo*math.cos(la)
    M=a*((1-e2/4-3*e2**2/64-5*e2**3/256)*la-(3*e2/8+3*e2**2/32+45*e2**3/1024)*math.sin(2*la)+(15*e2**2/256+45*e2**3/1024)*math.sin(4*la)-(35*e2**3/3072)*math.sin(6*la))
    return k0*N*(A+(1-T+C)*A**3/6+(5-18*T+T*T+72*C-58*ep)*A**5/120)+500000,k0*(M+N*math.tan(la)*(A*A/2+(5-T+9*C+4*C*C)*A**4/24+(61-58*T+T*T+600*C-330*ep)*A**6/720))
W={w['id']:[utm(p['lat'],p['lon']) for p in w['geometry']] for w in json.load(open(D+'/rio_grande.json'))['elements']}
line=np.array(W[993199600][::-1]+W[591679797][::-1][1:]) if math.dist(W[993199600][0],W[591679797][-1])<5 else None
assert line is not None
s=np.r_[0,np.cumsum(np.hypot(*np.diff(line,axis=0).T))]
x0,y0=np.floor(line.min(0)/50)*50-600; x1,y1=np.ceil(line.max(0)/50)*50+600
print('length',round(s[-1]),'box',x0,y0,x1,y1,(x1-x0),(y1-y0)); print('1 km tiles',sorted({f'13SCD{int(x//1000)%100}{int(y//1000)%100}' for x,y in line}))
np.savez(D+'/line.npz',line=line,s=s,box=[x0,y0,x1,y1])
def get(u,p,t=55): return urllib.request.urlopen(u+'?'+urllib.parse.urlencode(p),timeout=t).read()
w,h=int(x1-x0),int(y1-y0)
if __name__=='__main__':
    b=f'{x0},{y0},{x1},{y1}'
    r=get('https://elevation.nationalmap.gov/arcgis/rest/services/3DEPElevation/ImageServer/exportImage',dict(bbox=b,bboxSR=26913,imageSR=26913,size=f'{w//2},{h//2}',format='tiff',pixelType='F32',interpolation='RSP_BilinearInterpolation',f='image'))
    open(D+'/dem.tif','wb').write(r); z=np.array(Image.open(io.BytesIO(r)),dtype=np.float32); print('dem',z.shape,z.min(),z.max()); np.save(D+'/dem.npy',z)
