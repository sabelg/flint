"""Bake the nursery keeper's painted enamel plate, capillary tube, and pressure gauge."""
import math
from pathlib import Path
from random import Random

from PIL import Image, ImageDraw, ImageFont

rnd = Random(418)
scale = 2
width, height = 512, 512
im = Image.new("RGB", (width * scale, height * scale), "#28312c")
ink = ImageDraw.Draw(im)
def box(coords):
    return tuple(round(n * scale) for n in coords)
def rect(coords, color):
    ink.rectangle(box(coords), fill=color)
def ellipse(coords, color):
    ink.ellipse(box(coords), fill=color)
def line(coords, color, weight=1):
    ink.line(box(coords), fill=color, width=max(1,round(weight*scale)))
def text(x, y, word, size, color, bold=False):
    path = "/usr/share/fonts/truetype/dejavu/DejaVuSansMono" + ("-Bold.ttf" if bold else ".ttf")
    ink.text((x*scale,y*scale),word,fill=color,font=ImageFont.truetype(path,round(size*scale)))
def screw(x, y):
    ellipse((x-5,y-5,x+5,y+5), "#424039")
    ellipse((x-4,y-4,x+4,y+4), "#c8b88d")
    line((x-2.6,y+1.4,x+2.6,y-1.4), "#383933", 1.4)

# Brass rolled edge and dark painted legend, in a 4:1 field.
rect((0,0,511,128), "#605545")
rect((3,3,508,125), "#b2a27a")
rect((6,6,505,122), "#243d39")
rect((11,11,500,117), "#3e5850")
rect((13,13,498,115), "#273c35")
for x in (19,493):
    for y in (20,108): screw(x,y)
text(40,12,"FERN EXCHANGE",15,"#b9bb9a", True)
text(37,32,"NURSERY",55,"#ebdec0", True)
text(40,97,"BOTANICAL WORKS  /  HYDRAULIC SERVICE",9,"#b9b599")
line((337,21,337,105),"#a0966d",1)
text(354,17,"UNIT",14,"#b7b498", True)
text(349,40,"07",53,"#e4d4a8", True)
# Recessed pressure instrument with cream dial, dirty rim, micro graduation and needle.
cx,cy,r = 128,260,120
rect((0,132,256,387),"#343a32")
for margin,color in [(0,"#665942"),(3,"#cbbb92"),(6,"#866e50"),(11,"#282e2a"),(15,"#8c7f60"),(18,"#cec4a4")]:
    ellipse((cx-r+margin,cy-r+margin,cx+r-margin,cy+r-margin),color)
for k in range(51):
    angle=math.radians(140+260*k/50)
    tick=14 if k%5==0 else 6
    x,y=math.cos(angle),math.sin(angle)
    line((cx+x*(r-24),cy+y*(r-24),cx+x*(r-24-tick),cy+y*(r-24-tick)), "#803a2a" if k>40 else "#3e453b",2 if k%5==0 else 1)
for k in range(6):
    angle=math.radians(140+52*k)
    text(cx+math.cos(angle)*70-4,cy+math.sin(angle)*70-7,str(k),13,"#424437",True)
text(cx-19,cy+31,"BAR",16,"#526453",True)
line((cx+11,cy+12,cx-43,cy-57),"#6f4030",4)
ellipse((cx-6,cy-6,cx+6,cy+6),"#464a3b")
# Sight-glass legend along the side of the specimen reservoir.
rect((264,136,507,388), "#3a4438")
for k in range(10):
    y=157+k*21
    line((287,y,305+(13 if k%2==0 else 0),y),"#c8b989",2)
    if k%2==0:text(322,y-7,str(10-k),13,"#d6c9aa")
text(367,149,"H2O",28,"#dbd2b6",True)
text(367,188,"LITRES",12,"#adb19b")
rect((374,227,486,361),"#697563")
rect((379,232,481,356),"#9eac91")
rect((379,275,481,356),"#597c70")
line((381,274,479,274),"#d3d9b7",3)
# Riveted front service panel above the caster frame.
rect((0,393,511,508), "#596056")
rect((4,397,507,504), "#373e39")
for x in (13,499):
    for y in (405,497): screw(x,y)
for y in range(414,490,12):
    rect((31,y,233,y+5), "#151d1b")
    line((32,y+5,232,y+5),"#788079",1)
line((251,407,251,489), "#787d70",2)
text(266,409,"HYDRAULIC DRIVE",10,"#c4c1a9",True)
text(262,423,"GX-07",39,"#cdc7a9",True)
text(266,475,"RETURN  /  350 KPA",9,"#aaaa93",True)
# Small irregular pinholes and hairline scratches under the laminated finish.
for _ in range(4600):
    x,y=rnd.randrange(512),rnd.randrange(508)
    px=im.getpixel((x*scale,y*scale))
    delta=rnd.choice((-37,-21,-9,9,14,22))
    color=tuple(max(0,min(255,c+delta)) for c in px)
    line((x,y,x+rnd.choice((0,.4,.8,1.4)),y+.3),color,.5)
im.resize((width,height),Image.Resampling.LANCZOS).save(Path(__file__).with_name("keeper-instruments.png"),optimize=True)
