"""Paint the conservatory's four original maps. Called by Blender's author.py."""
import math
import struct
import zlib
from pathlib import Path

import numpy as np


def png(path, rgb):
    rgb = np.ascontiguousarray(np.uint8(np.clip(rgb, 0, 255)))
    height, width, _ = rgb.shape
    def chunk(tag, data):
        return struct.pack('>I', len(data)) + tag + data + struct.pack('>I', zlib.crc32(tag + data) & 0xffffffff)
    raw = b''.join(b'\0' + row.tobytes() for row in rgb)
    path.write_bytes(b'\x89PNG\r\n\x1a\n' + chunk(b'IHDR', struct.pack('>2I5B', width, height, 8, 2, 0, 0, 0)) + chunk(b'IDAT', zlib.compress(raw, 6)) + chunk(b'IEND', b''))


def coords(w, h):
    return np.meshgrid(np.arange(w) / w, np.arange(h) / h)


def noise(x, y, seed):
    i, j = np.floor(x).astype(int), np.floor(y).astype(int)
    u, v = x - i, y - j
    u = u*u*(3-2*u)
    v = v*v*(3-2*v)
    table = np.random.default_rng(seed).random((337, 337))
    return ((1-u)*(1-v)*table[j%337,i%337] + u*(1-v)*table[j%337,(i+1)%337] +
            (1-u)*v*table[(j+1)%337,i%337] + u*v*table[(j+1)%337,(i+1)%337])


def fbm(x, y, seed):
    return sum(noise(x*2**i, y*2**i, seed+i*23) * weight for i, weight in enumerate([.51,.27,.13,.06,.03]))


def blend(a, b, amount):
    f = np.clip(amount, 0, 1)[...,None]
    return np.array(a)*(1-f) + np.array(b)*f


def sky(out):
    x, y = coords(1536, 768)
    n = fbm(x * 5.7, y * 11.2, 14)
    base = blend([54,88,96], [242,211,160], np.clip(y*1.29,0,1)**.81)
    glow = np.exp(-((x-.423)/.174)**2-((y-.63)/.30)**2)
    base = blend(base, [255,211,137], glow*.71)
    wisps=fbm(x*8.4 + n*.7, y*36 + n*2.8, 63)
    veil = np.clip((wisps-.48)*3.2,0,1) * (.24 + .65*y)
    base = blend(base,[255,223,184],veil)
    islands = fbm(x*8 + n*2.4, y*13.5+n*3.7, 28)
    belts = .66*np.exp(-((y-(.41+n*.25))/.127)**2) + .65*np.exp(-((y-(.65+n*.06))/.075)**2)
    cloud = np.clip((islands+belts*.22-.61)*6.7,0,1)*np.clip(belts,0,1)
    base=blend(base,blend([105,121,131],[210,155,120],glow),cloud*.89)
    fringe=np.clip((islands+belts*.22-.545)*12,0,1)*np.clip((.625-islands-belts*.22)*13,0,1)
    base=blend(base,[255,229,187],fringe*belts*.64)
    sun=np.sqrt(((x-.423)*2.0)**2+(y-.611)**2)
    base=blend(base,[255,236,183],np.exp(-sun*15)*.33)
    base=blend(base,[255,245,211],np.clip((.024-sun)*800,0,1))
    # Paint the stratified mountains in spatial-frequency bands. Their pigment
    # includes atmospheric falloff, all the way into the narrow distant saddle.
    ridge_noise=fbm(x*7,np.zeros_like(y),243)
    for layer in range(4):
        g=fbm(x*(9+layer*3),np.full_like(y,4*layer),891+layer*3)
        shoulders=np.minimum(1,abs(x-.52)*4.7)
        contour=.655+layer*.041-(ridge_noise-.42)*.22-(g-.44)*(.23+.04*layer)-shoulders*.033
        contour-=.012*np.sin(x*57+layer*.4)
        rock=y>=contour
        depth=np.maximum(0,y-contour)
        shapes=fbm(x*85+layer,depth*7,363+layer)
        details=fbm(x*214,depth*61,86+layer)
        gullies=np.abs(np.sin((x*(170+layer*37)+shapes*2.5)*math.pi))
        strata= np.cos((y*65+shapes*.52+np.sin(x*25)*.28)*math.pi)*.5+.5
        lighting=np.clip(shapes*.91 + details*.17 + (strata-.5)*.15 - .2*gullies + .2,0,1)
        dark=[[170,156,145],[162,147,141],[137,140,139],[112,128,127]][layer]
        bright=[[220,193,164],[217,183,150],[203,175,145],[190,165,139]][layer]
        lit=blend(dark,bright,lighting)
        lit=blend(lit,[225,194,162],np.exp(-depth*75)*.17)
        base=blend(base,lit,rock)
    grain=np.random.default_rng(91).normal(0,1.2,x.shape)
    png(out/'sky.png',base + grain[...,None])


def floor(out):
    x,y=coords(1200,1200)
    m=fbm(x*18,y*31,902)
    flow=fbm(x*41 + m*2.3,y*56 + m*2.5,87)
    fine=fbm(x*110,y*120,903)
    # Evaporite crystal albedo with raised pale rims and darker interlocking joints.
    px=x*24 + (m-.5)*.62
    py=y*26 + (flow-.5)*.32
    cx,cy=np.floor(px).astype(int),np.floor(py).astype(int)
    nearest=np.full_like(x,10.)
    second=nearest.copy()
    ta=np.random.default_rng(22).random((80,80,2))
    for a in (-1,0,1):
        for b in (-1,0,1):
            cell=ta[(cy+b)%80,(cx+a)%80]
            dd=(cx+a+.15+cell[:,:,0]*.7-px)**2+(cy+b+.15+cell[:,:,1]*.7-py)**2
            second=np.minimum(second,np.maximum(nearest,dd))
            nearest=np.minimum(nearest,dd)
    delta=np.sqrt(second)-np.sqrt(nearest)
    base=blend([143,156,154],[232,219,192],(m*.48+flow*.25+fine*.27-.14)*1.32)
    cracks=np.exp(-delta*46)*np.clip((m-.33)*3,.04,.9)
    base=blend(base,[122,127,125],cracks*.53)
    base=blend(base,[248,232,206],np.exp(-((delta-.047)/.029)**2)*.40)
    # Long receding graphic shadows cast by the ribs from low left.
    worldx=(x-.5)*38
    worldz=18-y*59
    # Project the elliptical nave frames onto the floor under a low sun.
    # The near steel rails cast separated pairs of bowed shadows over the salt.
    ell=np.sqrt(np.clip(1-(worldx/8.9)**2,0,1))
    bands=np.abs((worldz+2.0+worldx*.31+2.8*ell+2.25)%4.5-2.25)
    near=np.clip(1-(abs(worldx)/9.5)**5,0,1)*np.clip((worldz+24)/5,0,1)*np.clip((8-worldz)/4,0,1)
    base=blend(base,[99,128,140],np.exp(-(bands/.16)**2)*.74*near)
    base=blend(base,[117,133,134],np.exp(-((bands-.34)/.055)**2)*.61*near)
    pools=.55+.45*np.sin(worldz*.93-worldx*.57+flow*.6)
    pools*=np.exp(-((worldx+1.3)/6.5)**2)*near
    base=blend(base,[255,221,173],pools*.36)
    for X,Z,wx,wz in [(-3,1.1,.64,.30),(2,-.91,1.0,.48)]:
        dx=worldx-X;dz=worldz-Z
        shade=np.exp(-((dx+.65*dz)/wx)**2-(dz/wz)**2)
        base=blend(base,[88,108,113],shade*.74)

    png(out/'salt.png',base + np.random.default_rng(103).normal(0,2.2,x.shape)[...,None])


def cyanotype(out):
    """Contact prints of four invented salt plants, drawn from stem and leaflet curves."""
    x,y=coords(1024,512)
    r=np.random.default_rng(874)
    outmap=np.zeros((512,1024,3))
    for col in range(4):
        sl=slice(256*col,256*(col+1))
        xx=x[:,sl]*4-col
        yy=y[:,sl]
        texture=fbm(xx*19,yy*31,col+71)
        base=blend([15,53,70],[53,111,125],texture)
        light=np.zeros_like(xx)
        def stroke(ax,ay,bx,by,width,opacity):
            nonlocal light
            vx,vy=bx-ax,by-ay
            t=np.clip(((xx-ax)*vx+(yy-ay)*vy*2.6)/(vx*vx+vy*vy*2.6+1.e-10),0,1)
            dist=(xx-ax-t*vx)**2+((yy-ay-t*vy)*1.61)**2
            light=np.maximum(light,np.clip(1.4-np.sqrt(dist)/width,0,1)*opacity)
        for twig in range(3):
            ax=.51+(twig-1)*.07;ay=.91
            bx=.17+.32*twig+r.uniform(-.08,.08);by=r.uniform(.12,.34)
            bend=r.uniform(-.15,.15)
            def stem(t):
                return (ax+(bx-ax)*t+math.sin(t*math.pi)*bend,ay+(by-ay)*t)
            for i in range(21):
                a,b=stem(i/21),stem((i+1)/21)
                stroke(*a,*b,.007*(1-i/36),.88)
            for k in range(7,31):
                t=k/32
                a,b=stem(t)
                sign=(-1)**k
                size=(math.sin(t*math.pi)**.66)*(.115 if col%2 else .15)
                ex=a+size*sign;ey=b-r.uniform(.035,.065)
                stroke(a,b,ex,ey,.005,.77)
                for h in range(1,8):
                    u=h/8
                    lx=a+(ex-a)*u;ly=b+(ey-b)*u
                    for s in (-1,1):
                        stroke(lx,ly,lx+sign*size*.15,ly+s*.022*math.sin(u*math.pi),.003,.71)
                if col%2:
                    stroke(ex,ey,ex+sign*.015,ey-.004,.011,.83)
        base=blend(base,[218,224,199],light*(.72+texture*.24))
        margin=np.minimum.reduce([xx,1-xx,yy*1.6,(1-yy)*1.6])
        base=blend(base,[189,175,143],np.clip((.031+texture*.013-margin)*140,0,1))
        for a in (.065,.935):
            base=blend(base,[162,183,165],(np.abs(xx-a)<.002)*.6)
        for a in (.052,.948):
            base=blend(base,[162,183,165],(np.abs(yy-a)<.0018)*.65)
        outmap[:,sl]=base
    png(out/'plates.png',outmap)


def metal(out):
    x,y=coords(512,512)
    n=fbm(x*8,y*5,314)
    p=fbm(x*27,y*19,280)
    base=blend([59,78,76],[98,130,124],(n-.15)*1.36)
    weather=np.clip((n+p*.21-.62)*8,0,1)
    base=blend(base,blend([113,78,59],[192,137,86],p),weather*.85)
    png(out/'copper.png',base + np.random.default_rng(14).normal(0,3,x.shape)[...,None])


def glass(out):
    x,y=coords(512,512)
    soft=fbm(x*4,y*7,919)
    striae=fbm(x*97+soft*.55,y*1.8,431)
    ripple=np.sin((x-y*.26+soft*.054)*math.pi*91)
    lit=np.exp(-((x-y*.67-.29-soft*.13)/.094)**2)
    color=blend([35,81,83],[97,154,141],soft*.65+striae*.25+(ripple+.52)*.046)
    color=blend(color,[164,189,157],lit*.63+.23*np.exp(-((x-y*.67-.53-soft*.13)/.019)**2))
    png(out/'glass.png',color)


def bake(directory):
    for make in [sky,floor,cyanotype,metal,glass]:
        make(Path(directory))
