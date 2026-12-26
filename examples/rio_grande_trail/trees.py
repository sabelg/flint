import numpy as np, rasterio, cv2, json
from scipy import ndimage as nd
from site_ import X,Y,O,R,F
def load(t): return np.vstack([rasterio.open(f'{t}{i}.tif').read(1) for i in (3,2,1,0)]).astype('f4')
g,t=load('DTM'),load('DSM'); bad=(g<5000)|(t<5000); g[bad]=np.nan; t[bad]=np.nan; g*=F; t*=F
n=g.shape[0]; px=2*R/n; print('grid',g.shape,'m/px',round(px,3),'missing',round(bad.mean(),3),'height m',np.nanmin(g),np.nanmax(g))
h=np.where(bad,0,np.clip(t-g,0,45)); sm=nd.gaussian_filter(h,1.2)
# bigger search window for taller trees
pk=np.zeros_like(sm,bool)
for lo,hi,w in((2,5,3),(5,10,5),(10,16,7),(16,46,9)): pk|=(sm==nd.maximum_filter(sm,w))&(sm>=lo)&(sm<hi)
i,j=np.nonzero(pk); top=np.array([h[max(0,a-1):a+2,max(0,b-1):b+2].max() for a,b in zip(i,j)])
im=np.vstack([np.hstack([cv2.imread(f'im{a}{b}.jpg') for b in range(4)]) for a in (3,2,1,0)]); k=im.shape[0]/n
hsv=cv2.cvtColor(cv2.resize(im,(n,n),interpolation=cv2.INTER_AREA),cv2.COLOR_BGR2HSV); val=cv2.blur(cv2.cvtColor(hsv,cv2.COLOR_HSV2BGR),(5,5))
x=(j+.5)*px-R; y=R-(i+.5)*px
tr=np.c_[x,y,g[i,j],top]; tx=(X-O[0])*F; ty=(Y-O[1])*F
dist=np.min(np.hypot(x[:,None]-tx[None,::5],y[:,None]-ty[None,::5]),1)
print('trees',len(tr),'over 10 m',(top>10).sum(),'tallest',round(top.max(),1),'within 30 m of trail',(dist<30).sum(),'over 10 m there',((dist<30)&(top>10)).sum())
np.savez('site.npz',ground=g,canopy=h,trees=tr,trail=np.c_[tx,ty],px=px)
sh=np.nan_to_num(nd.gaussian_filter(np.nan_to_num(g,nan=np.nanmean(g)),1)); gy,gx=np.gradient(sh,px); L=np.clip(.35+.65*((-gx*-.6+gy*-.6*-1+.7)/np.sqrt(1+gx**2+gy**2)),0,1)
a=np.dstack([L*255]*3).astype('u1'); c=(np.clip(h/20,0,1)[...,None]*np.array([60,170,40])).astype('f4'); a=np.clip(a*(1-np.clip(h/8,0,.8)[...,None])+c*1.2,0,255).astype('u1')
b=cv2.resize(im,(n,n),interpolation=cv2.INTER_AREA)
P=np.c_[(tx+R)/px,(R-ty)/px].astype('i4')
for q,col in((a,(0,140,255)),(b,(0,140,255))): cv2.polylines(q,[P],False,col,4,cv2.LINE_AA); cv2.circle(q,tuple(int(v) for v in P[0]),14,(255,255,255),-1); 
cv2.imwrite('look/trail_map.jpg',cv2.resize(np.hstack([b,a]),(1800,900),interpolation=cv2.INTER_AREA),[1,88])
# close crop of the first 200 m from the air
c0=P[:100]; m=c0.mean(0)*k; r=900; y0,x0=int(m[1]-r),int(m[0]-r); cv2.imwrite('look/trail_close.jpg',cv2.resize(im[max(0,y0):y0+2*r,max(0,x0):x0+2*r],(1100,1100)),[1,90])
