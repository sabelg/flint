"""Bake the fan setts and banded limestone pavement at the scale of the two rooms."""
from pathlib import Path
from math import pi
import numpy as np
from PIL import Image

folder = Path(__file__).parent
size = 1024
rng = np.random.default_rng(17)
def field(n):
    raw = Image.fromarray(rng.integers(0,256,(n,n),dtype=np.uint8))
    return np.asarray(raw.resize((size,size),Image.Resampling.BICUBIC)).astype('float32')/255
v,u = np.mgrid[:size,:size].astype('float32')/size
grain=(field(510)-.5)*18+(field(100)-.5)*18+(field(23)-.5)*14
stone = np.asarray(Image.open(folder/'court-cobbles.jpg').convert('L').resize((size,size)),dtype='float32')
grain += (stone-stone.mean())*.32
def bake(stem, rgb, relief, wet, occluded, reflected, roughness):
    # The UVs cover the entire court once, so runoff and shop lighting line up
    # with their individual fixtures while the walking camera is in motion.
    stone_luma = (stone - stone.mean()) / max(stone.std(), 1)
    variation = 1 + .084*stone_luma + .08*(field(8)-.5)
    rgba = rgb * variation[:,:,None] + grain[:,:,None]*.73
    rgba *= (1 - .34*occluded - .23*wet)[:,:,None]
    rgba += reflected
    Image.fromarray(np.uint8(np.clip(rgba,0,255))).save(folder/(stem+'.jpg'),quality=88)
    dy,dx=np.gradient((relief+.014*grain+.037*stone_luma).astype('float32'))
    n=np.stack((-dx*1.48,dy*1.48,np.ones_like(dx)),axis=2)
    n/=np.maximum(.001,np.linalg.norm(n,axis=2,keepdims=True))
    Image.fromarray(np.uint8(np.clip((n*.5+.5)*255,0,255))).save(folder/(stem+'-normal.jpg'),quality=84)
    ao=np.clip(.80+.20*relief-.16*occluded,0,1)
    rough=np.clip(roughness+.08*field(130)-.49*wet+.10*(1-relief),.19,1)
    orm=np.stack((ao,rough,np.zeros_like(ao)),axis=2)
    Image.fromarray(np.uint8(orm*255)).save(folder/(stem+'-orm.jpg'),quality=83)

def pool(x,z,cx,cz,rx,rz):
    return np.exp(-((x-cx)/rx)**2-((z-cz)/rz)**2)

def shop_light(x,z,cx,cz,rx,rz,level,colour):
    return pool(x,z,cx,cz,rx,rz)[:,:,None]*np.array(colour)*level

# Concentric sweeps of warm basalt setts around an offset exchange court.
x=(u-.47)*19; z=(v-.52)*20
r=np.hypot(x,z); angle=np.arctan2(z,x)+pi
course=np.floor(r/.29).astype(int)
circum=np.maximum(5,np.floor((course+.5)*.29*2*pi/.55)).astype(int)
joint=(angle/(2*pi)*circum+.5*(course%2))
tile=np.floor(joint).astype(int)
distance=np.minimum(np.minimum(joint%1,1-joint%1)*.55,np.minimum((r/.29)%1,1-(r/.29)%1)*.29)
edge=np.clip((distance-.007)*50,0,1)
seed=np.sin(course*77.5+tile*39.47)*8738.77
shade=(seed%1-.5)*29+7*np.cos(angle*1.42)
tint=np.stack([104+shade,94+shade*.89,86+shade*.76],axis=2)
rgb=tint*(.43+.57*edge[:,:,None])+np.exp(-((distance-.026)/.012)**2)[:,:,None]*6
xm=(u-.5)*19; zm=(v-.5)*20
occluded=np.zeros_like(xm)
reflected=np.zeros_like(rgb)
for side in (-1,1):
    for j in (-1,0,1):
        z0=j*6.34
        occluded+=pool(xm,zm,side*6.02,z0,1.82,2.47)
        reflected+=shop_light(xm,zm,side*4.76,z0+1.65,1.20,1.7,.84,(36,17,4))
        reflected+=shop_light(xm,zm,side*4.5,z0-1.12,.84,1.11,.48,(29,14,5))
wet=np.clip((field(8)*.63+field(39)*.36-.39)*3.9,0,1)
wet*=np.clip(.20+abs(xm)*.10,.14,.75)
bake('bazaar-setts',rgb*.88,edge,wet,np.clip(occluded,0,1),reflected,.86)
# Broken chalk-white checks along the polished flanks of the theatre square.
x=u*19-.24; z=v*20+.07; col=np.floor(x/.85).astype(int); row=np.floor(z/.85).astype(int)
edge=np.clip((.5-np.maximum(abs((x/.85)%1-.5),abs((z/.85)%1-.5))-.006)*30,0,1)
shade=(np.sin(col*73.77+row*39.3)*1345.14%1-.5)*23
border=((col==5)|(col==16)) & (row%2==0) | ((row==2)|(row==20)) & (col%2==0) & (col>=5)&(col<=16)
bright=border*np.clip((field(200)+field(24)-.68)*2.7,0,1)
rgb=np.stack([78+shade+bright*74,84+shade+bright*69,87+shade+bright*59],axis=2)*(.50+.50*edge[:,:,None])
# Larger wet areas around the swan lamp, a leaking downpipe and the two ticket booths.
film=field(13)*.53+field(56)*.29+field(350)*.18
wet=np.clip((film-.44)*5,0,1)*(.36+.58*pool(xm,zm,5,-4,4.4,5)+.37*pool(xm,zm,-3.4,3.4,3.8,3.9))
pits=np.clip((field(350)-.56)*4,0,1)
worn=np.clip((.88*field(65)+.12*field(590)-.42)*3.3,0,1)
rgb=rgb*(.77+.23*worn[:,:,None])
reflected=shop_light(xm,zm,5.16,-6.04,2.35,2.29,.65,(23,61,59))
reflected+=shop_light(xm,zm,5.97,.24,1.72,1.88,.91,(64,38,15))
reflected+=shop_light(xm,zm,-5.82,-3.50,1.37,1.96,.81,(47,32,16))
reflected+=shop_light(xm,zm,1.44,-8.56,1.61,2.87,.71,(35,24,17))
smears=(1-.38*pits)*(.46+.54*wet)
occluded=.6*pool(xm,zm,6.51,-6.02,1.5,2.0)+.5*pool(xm,zm,-7.04,-3.5,1.9,2.35)
bake('arcade-flags',rgb*.89,edge,wet,np.clip(occluded,0,1),reflected*smears[:,:,None],.76)

# Glazed sea-green faience for the ticket hall. Each tile has a darker foot,
# mineral speckling and an offset highlight on the rounded lip.
gx=u*14
gy=v*10
mx=np.floor(gx).astype(int)
my=np.floor(gy).astype(int)
tile_value=(np.sin(mx*84.739+my*32.789)*21341.3%1-.5)*24
gap=np.minimum(np.minimum(gx%1,1-gx%1),np.minimum(gy%1,1-gy%1))
fac=np.clip((gap-.014)*30,0,1)
pigment=np.stack([70+tile_value*.5,113+tile_value,100+tile_value*.75],axis=2)
lip=(np.exp(-((gx%1-.045)/.030)**2)*5+np.exp(-((gy%1-.045)/.034)**2)*10)
tile=pigment*fac[:,:,None]+np.array([52,56,53])*(1-fac[:,:,None])+(lip+grain*.50)[:,:,None]
Image.fromarray(np.uint8(np.clip(tile,0,255))).save(folder/'arcade-faience.jpg',quality=85)
from PIL import ImageDraw,ImageFont
sign=Image.new('RGB',(768,160),(46,59,54));ink=ImageDraw.Draw(sign)
for inset,color,width in [(2,'#78644e',8),(9,'#b59b70',2),(16,'#796e54',2)]:
    ink.rectangle((inset,inset,767-inset,159-inset),outline=color,width=width)
for sx in [-1,1]:
    cx=384+sx*293
    ink.arc((cx-32,44,cx+32,115),30,330,fill='#c5b18a',width=2)
    ink.line((cx-21,80,cx+21,80),fill='#c5b18a',width=2)
font=ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSerif.ttf',59)
ink.text((384,76),'LE CYGNE',font=font,anchor='mm',fill='#e6cea1')
sign.save(folder/'swan-marquee.jpg',quality=90)
# Unbleached woven canvas shared by the dyed and striped awnings.
# Fibres pick up a little more light over the tension lines at the rail.
height,width=320,512
fy,fx=np.mgrid[:height,:width].astype('float32') / np.array([height,width])[:,None,None]
fibres=rng.normal(0,4,(height,width))+1.8*np.sin(fy*height*2.8)+3.8*np.sin(fx*width*2.92)
tension=np.abs(np.sin(fx*pi*3+1.5*np.sin(fy*3)))*6
stain=np.asarray(Image.fromarray(rng.integers(0,256,(14,37),dtype=np.uint8)).resize((width,height),Image.Resampling.BICUBIC)).astype(float)/255
weave=188+28*stain+fibres+tension-16*(1-np.minimum(1,np.minimum(fy,1-fy)*18))
seam=np.minimum(abs(fx-.237),abs(fx-.742)) < .003
weave=np.where(seam,weave-31,weave)
rope=abs(np.sin(pi*fx*3))*(np.sin(pi*fy)**.72)
weave-=21*rope + 30*np.clip((.16-np.minimum(fx,1-fx))*6,0,1)*np.exp(-fy*1.7)
# Tiny uneven mildew freckles cluster on the rain edge.
weave-=rng.uniform(0,33,(height,width))*((stain>.56)&(fy>.69)&(rng.random((height,width))<.23))
fabric=Image.fromarray(np.uint8(np.clip(np.stack((weave,weave*.987,weave*.96),axis=2),0,255)))
fabric.save(folder/'market-twill.jpg',quality=88)
