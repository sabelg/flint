"""Bake the garden's inlaid path, junction deck, and millrace surface sheets."""
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageOps

OUT = Path(__file__).resolve().parent
rng = np.random.default_rng(614)
N = 768
yy, xx = np.mgrid[:N, :N]
u, v = (xx+.5)/N, (yy+.5)/N

def noise(cols, rows, w=N, h=N):
    grid=Image.fromarray(rng.integers(0,256,(rows,cols),dtype=np.uint8))
    return np.asarray(grid.resize((w,h),Image.Resampling.BICUBIC),float)/255

def jpg(name, rgb):
    Image.fromarray(np.uint8(np.clip(rgb,0,255))).save(OUT/name,quality=88,optimize=True)

def parterre():
    x,z=19*(u-.5),20*(v-.5)
    gravel=noise(124,124)*17+noise(530,530)*22+noise(29,29)*11
    stone=np.array(Image.open(OUT/'court-cobbles.jpg').convert('L').resize((256,256)),float)
    tone=np.tile(stone,(3,3));tone=(tone-np.mean(tone))*.18
    path=104+gravel+tone
    rgb=path[:,:,None]*[1.06,.95,.78]
    # Mottled light from trees outside the conservatory.
    canopy=noise(10,7)*.55+noise(21,26)*.28+noise(107,107)*.17
    shade=np.clip((canopy-.41)*3.5,0,1)*(np.clip((abs(x)-.1)/5,0,1)*.75+.25)
    rib=np.minimum((z+.35*x)%2.6,2.6-(z+.35*x)%2.6)
    rgb*= (1-.30*shade-.12*np.exp(-(rib/.13)**2))[:,:,None]
    # Sweeping dark stone curb with a brass filet in the old circular track.
    radius=np.hypot(x,z+1.8)
    for distance,width,col in [(3.30,.14,[74,74,64]),(3.15,.040,[201,171,104]),(1.20,.13,[79,84,75]),(1.075,.033,[193,155,80])]:
        mask=np.clip((width-abs(radius-distance))*68,0,1)
        rgb=rgb*(1-mask[:,:,None])+mask[:,:,None]*(np.array(col)+tone[:,:,None])
    moss=np.clip((abs(x)-3.60)/2.1+.45*(canopy-.5),0,1)*(.5+.5*noise(67,57))
    rgb=rgb*(1-.66*moss[:,:,None])+np.array([63,76,40])*.66*moss[:,:,None]
    im=Image.fromarray(np.uint8(np.clip(rgb,0,255)))
    pen=ImageDraw.Draw(im)
    for _ in range(710):
        a,b=rng.integers(0,N,2);k=rng.integers(0,43)
        pen.line((a,b,a+int(rng.integers(0,3)),b+int(rng.integers(0,3))), fill=(124+k,112+k,78+k))
    im.save(OUT/'parterre-walk.jpg',quality=92,optimize=True)

def junction():
    w,h=384,512
    y,x=np.mgrid[:h,:w];v,u=y/h,x/w
    shade=noise(22,33,w,h)*11+noise(200,230,w,h)*14
    rgb=np.stack([61+shade,70+shade,83+shade],axis=-1)
    for k in range(3):
        stripe=np.abs((u*3)%1-.5)
        if k==0:
            seam=stripe>.485
            rgb[seam]*=.38
        elif k==1:
            field=(u>.38)&(u<.62)&(v>.12)&(v<.88)
            slat=((y%7)<2)
            rgb[field&slat]*=.33
        else:
            rgb[(y%128)<3]*=.35
    im=Image.fromarray(np.uint8(rgb));draw=ImageDraw.Draw(im)
    for sx in (9,119,137,245,264,375):
        for sy in (10,117,138,246,266,374,394,500):
            draw.ellipse((sx-2,sy-2,sx+2,sy+2),fill=(44,44,46),outline=(133,134,131))
    im.save(OUT/'junction-deck.jpg',quality=90)
    # The horizontal repeat allows several broad plates per coil, with luminous slits.
    body=noise(9,25,w,h)*10+noise(110,108,w,h)*13
    rgb=np.stack([37+body,41+body,56+body],axis=-1)
    rgb[(x%64)<4]*=.44;rgb[(y%103)<5]*=.52
    for c in range(6):
        left=c*64
        for r in range(3,52):
            sy=4+9*r
            if rng.random()<.39:
                rgb[sy:sy+2,left+8:left+int(rng.integers(29,55))]=[151,146,175]
    jpg('induction-tower.jpg',rgb)
    w,h=192,384;y,x=np.mgrid[:h,:w];u=(x+.5)/w;v=(y+.5)/h
    threads=noise(85,5,w,h)*.76+noise(128,44,w,h)*.24
    rag=np.clip((np.sin(np.pi*u)-.045)*5,0,1)
    alpha=np.clip((threads-.28)*1.35,0,.92)*rag
    col=150+91*threads
    rgba=np.uint8(np.clip(np.dstack((col*.90,col*.99,col,alpha*255)),0,255))
    Image.fromarray(rgba).save(OUT/'garden-spill.png',optimize=True)

def beech_spray():
    # Photograph-derived leaflets clustered on alternate, tapered branchlets.
    leaf=Image.open(OUT/'herbarium.png').convert('RGBA').crop((778,10,1014,500))
    leaf=leaf.crop(leaf.getchannel('A').getbbox())
    atlas=Image.new('RGBA',(768,768))
    for kind,palette in enumerate(([(95,83,39),(205,172,73)],[(88,55,29),(190,129,61)],
                                    [(62,69,35),(153,155,62)],[(107,73,41),(221,173,105)])):
        tile=Image.new('RGBA',(384,384))
        d=ImageDraw.Draw(tile)
        for branch in range(9):
            bx,by=191,351
            ex,ey=(50+branch*35, 29+3*(branch-4)**2+rng.uniform(-12,12))
            bend=rng.uniform(-12,12)
            for step in range(1,12):
                t=step/11
                x=bx+(ex-bx)*t+bend*np.sin(t*np.pi)
                y=by+(ey-by)*t
                last=(bx+(ex-bx)*(t-1/11)+bend*np.sin((t-1/11)*np.pi),by+(ey-by)*(t-1/11))
                d.line((last,(x,y)),fill=(89,70,45,255),width=max(1,round(3*(1-t))))
                for side in (-1,1):
                    lx=x+side*(13+15*(1-t))+rng.uniform(-7,7);ly=y-rng.uniform(6,18)
                    d.line(((x,y),(lx,ly)),fill=(109,88,50,255))
                    h=int(rng.uniform(22,43)*(1-.23*t));w=int(h*rng.uniform(.49,.72))
                    blade=leaf.resize((w,h),Image.Resampling.LANCZOS)
                    mono=ImageOps.grayscale(blade)
                    shade=rng.uniform(.76,1.17)
                    high=tuple(min(255,int(a*shade)) for a in palette[1])
                    rgb=ImageOps.colorize(mono,palette[0],high,blackpoint=18,whitepoint=167)
                    rgb.putalpha(blade.getchannel('A'))
                    rgb=rgb.rotate(-side*rng.uniform(27,71),Image.Resampling.BICUBIC,expand=True)
                    tile.alpha_composite(rgb,(int(lx-rgb.width*.5),int(ly-rgb.height*.52)))
        atlas.paste(tile,(384*(kind%2),384*(kind//2)))
    atlas.save(OUT/'beech-sprays.png',optimize=True)

def ground_relief():
    im=Image.open(OUT/'parterre-walk.jpg')
    a=np.asarray(im,dtype=float).copy()
    cobbles=np.asarray(Image.open(OUT/'court-cobbles.jpg').convert('L').resize((384,384)),float)
    chips=np.tile(cobbles,(2,2))
    a += ((chips-106)*.18+rng.normal(0,3,(N,N)))[:,:,None]
    # Project the individual leaves and crossing branches of the canopy.
    shadow=Image.new('L',(N,N));d=ImageDraw.Draw(shadow)
    for j in range(58):
        x0=rng.choice([0,N]);y0=rng.integers(-70,N+70);side=1 if x0==0 else -1
        reach=rng.integers(65,310);tip=(x0+side*reach,y0+rng.integers(-135,70))
        d.line(((x0,y0),tip),fill=90,width=int(rng.integers(2,6)))
        for k in range(120):
            t=rng.uniform(.25,1.15);x=x0+(tip[0]-x0)*t+rng.normal(0,17);y=y0+(tip[1]-y0)*t+rng.normal(0,17)
            r=rng.uniform(2,8);d.ellipse((x-r,y-r*.6,x+r,y+r*.6),fill=int(rng.uniform(65,190)))
    a*=1-.63*(np.asarray(shadow.filter(ImageFilter.GaussianBlur(2.1)),float)/255)[:,:,None]
    im=Image.fromarray(np.uint8(np.clip(a,0,255)));d=ImageDraw.Draw(im)
    for _ in range(4400):
        x,y=rng.integers(0,N,2)
        if rng.random()>.20+abs(x/N-.5)*1.34:continue
        z=rng.integers(-12,18);r=rng.uniform(.6,2.7);angle=rng.uniform(-3,3)
        dx=r*np.cos(angle);dy=r*np.sin(angle)
        d.polygon([(x-dx,y-dy),(x+dy*.53,y-dx*.53),(x+dx,y+dy),(x-dy*.53,y+dx*.53)],fill=(146+z,128+z,84+z))
    im.save(OUT/'parterre-walk.jpg',quality=93,optimize=True)
    gray=np.asarray(ImageOps.grayscale(im),float)/255
    dy,dx=np.gradient(gray)
    n=np.dstack((-dx*2.4,dy*2.4,np.ones_like(gray)))
    n/=np.linalg.norm(n,axis=2)[:,:,None]
    jpg('parterre-relief.jpg',127.5*(n+1))

def deck_polish():
    # Broad grating, overlapping plates and scuffs remain legible at walking scale.
    im=Image.open(OUT/'junction-deck.jpg');w,h=im.size
    d=ImageDraw.Draw(im); rng=np.random.default_rng(814)
    for j in range(4):
        x0=22 if j%2 else 269;y0=j*128+20
        d.rectangle((x0,y0,x0+79,y0+87),fill=(29,34,44),outline=(97,101,111),width=2)
        for k in range(16):
            y=y0+5+k*5;d.line((x0+3,y,x0+76,y),fill=(96,101,113))
        for k in range(3):d.line((x0+9+k*29,y0+3,x0+9+k*29,y0+84),fill=(53,57,67),width=2)
    for j in range(1100):
        x,y=rng.integers(0,w),rng.integers(0,h);l=rng.exponential(2.1)
        k=rng.integers(74,111);d.line((x,y,x+l,y+l*.4),fill=(k,k+1,k+3))
    im.save(OUT/'junction-deck.jpg',quality=92)
    gray=np.asarray(im.convert('L'),float)/255;dy,dx=np.gradient(gray)
    n=np.dstack((-dx*3.0,dy*3.0,np.ones_like(gray)));n/=np.linalg.norm(n,axis=2)[:,:,None]
    jpg('junction-relief.jpg',(n+1)*127.5)
    variance=noise(8,14,w,h)*.65+noise(86,99,w,h)*.35
    jpg('junction-surface.jpg',np.dstack((np.clip(gray+.50,0,1)*255,64+variance*94,118+variance*59)))

if __name__=='__main__':
    parterre()
    junction()
    beech_spray()
    ground_relief()
    deck_polish()
