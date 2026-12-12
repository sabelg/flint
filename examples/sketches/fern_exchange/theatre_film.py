"""Draw the twelve original silent-film cels projected at the Lantern Arcade."""
from math import sin, cos, tau
from pathlib import Path
from PIL import Image, ImageDraw

W,H=176,104
strip=Image.new('RGB',(4*W,3*H))
for k in range(12):
    im=Image.new('RGB',(W,H));d=ImageDraw.Draw(im);phase=tau*k/12
    for y in range(H):
        for x in range(W):
            vig=1-.30*((x-W/2)/(W/2))**2-.19*((y-H/2)/(H/2))**2
            amt=(6 if y>72 else 0)+3*cos(y/8)+1.5*sin(x*.6+y*.3)
            im.putpixel((x,y),tuple(int((c+amt)*vig) for c in (129,146,133)))
    # Painted canal skyline and reflections, then the moving mechanical swan.
    d.rectangle((0,71,W,73), fill=(65,80,77))
    for x in range(-4,W,16):
        d.polygon([(x,70),(x,62),(x+6,60),(x+9,60),(x+9,57),(x+12,57),(x+12,70)],fill=(83,96,87))
    cx=83+int(3*sin(phase));cy=66+int(1.2*cos(phase));feather=(241,222,169)
    for x in range(7,171,12):
        y=79+((7*x)%17)
        d.line((x+2*sin(phase+x),y,x+8+sin(phase+x),y),fill=(166,177,156))
    d.ellipse((cx-28,cy-7,cx+21,cy+8),fill=(46,57,55))
    d.ellipse((cx-26,cy-9,cx+21,cy+5),fill=feather)
    d.polygon([(cx-19,cy-2),(cx-37,cy-16),(cx-32,cy-3),(cx-22,cy+2)],fill=feather)
    lift=sin(phase)
    for j in range(5):
        x0=cx+4-j*4;tip=(x0-12-j,cy-15-(15-j)*lift)
        d.polygon([(x0+7,cy-4),(x0-5,cy+1),tip],fill=(223-j*4,209-j*3,169-j*2))
        d.line((x0-2,cy-3,*tip),fill=(153,149,124))
    neck=[(cx+12,cy),(cx+20,cy-5),(cx+27,cy-14),(cx+27,cy-23),(cx+22,cy-32),(cx+22,cy-36),(cx+27,cy-38),(cx+32,cy-36)]
    d.line(neck,fill=(70,76,67),width=6,joint='curve');d.line(neck,fill=feather,width=4,joint='curve')
    d.ellipse((cx+26,cy-40,cx+35,cy-34),fill=feather)
    d.polygon([(cx+33,cy-38),(cx+40,cy-33),(cx+33,cy-34)],fill=(127,84,48))
    d.point((cx+32,cy-38), fill=(40,42,39))
    d.arc((cx-34,cy+3,cx+37,cy+12),9,177,fill=(211,212,177),width=1)
    d.rectangle((2,2,W-3,H-3),outline=(81,88,74))
    strip.paste(im,((k%4)*W,(k//4)*H))
strip.save(Path(__file__).with_name('swan-film.png'),optimize=True)
