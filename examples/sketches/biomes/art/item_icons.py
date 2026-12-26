"""Project the imported face textures onto the inventory's isometric cubes."""
import re
from pathlib import Path
from PIL import Image


def build():
    directory=Path(__file__).parent
    atlas=Image.open(directory/'atlas.png').convert('RGBA')
    source=(directory/'atlas.mojo').read_text()
    def tiles(name):
        return list(map(int,re.search(rf'_{name}: Array\[UInt16, 194\] = \[([^\]]+)\]',source,re.S)[1].replace('\n','').strip(' ,').split(',')))
    def pixel(tile,u,v):
        return atlas.getpixel((tile%16*32+4+min(23,int(24*u)),tile//16*32+4+min(23,int(24*v))))
    east,top,south=map(tiles,['EAST','TOP','SOUTH'])
    output=Image.new('RGBA',(512,448))
    for b in range(1,193):
        for y in range(32):
            for x in range(32):
                dx=(x+.5-16)/14
                dy=(y+.5-2)/7
                if abs(dx)>1: continue
                if abs(dx)<=dy<=2-abs(dx):
                    color=pixel(top[b],(dy+dx)/2,(dy-dx)/2);light=1
                elif 2-abs(dx)<dy<4-abs(dx):
                    color=pixel(east[b] if dx>0 else south[b],abs(dx),1-(dy-2+abs(dx))/2);light=.86 if dx>0 else .72
                else: continue
                output.putpixel((b%16*32+x,b//16*32+y),tuple(round(c*light) for c in color[:3])+(color[3],))
    for item,material in [(220,146),(221,146)]:
        tile=top[material]
        left=tile%16*32+4
        upper=tile//16*32+4
        sprig=atlas.crop((left,upper,left+24,upper+24)).resize((18,18) if item==220 else (29,29),Image.Resampling.NEAREST)
        output.alpha_composite(sprig,(item%16*32+(32-sprig.width)//2,item//16*32+32-sprig.height))
    output.save(directory/'items.png',optimize=True)


if __name__=='__main__':
    build()
