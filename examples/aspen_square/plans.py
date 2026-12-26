"""Export furnished schematics from the *shipped* Mojo collision geometry.

Compute uniqueness from the built partitions alone. Entry faces left in every
drawing, irrespective of wing, storey and gallery camera. A reversed version
is also compared to every suite of the same size.
"""
from pathlib import Path
from itertools import combinations
import struct
import json
import sys
from math import floor, ceil

def footprints(binary):
    data = memoryview(binary)
    assert struct.unpack_from('<III', data) == (0x4153504e, 6, len(data)-12)
    pos = 24
    pairs = []
    for _ in range(2):
        count, = struct.unpack_from('<I', data, pos)
        pos += 4
        pairs.append(list(struct.iter_unpack('<6f', data[pos:pos+24*count])))
        pos += 24*count
    obstacles, rooms = pairs
    for x, y, z, n, signed, width in rooms:
        axis = 1 if signed > 0 else -1
        depth = abs(signed)
        local = []
        for u, v, w, sx, height, sz in obstacles:
            if abs(v-y) > .02 or abs(u-x) > width/2-.003:
                continue
            t = (w-z)*axis
            if -.01 <= t < depth-.12:
                local.append(tuple(round(p, 3) for p in (t, u-x+width/2, sz, sx, height)))
        yield int(n), round(depth, 3), round(width, 3), local

def walls(rows, length, width, reflect=False):
    # Mark the cells crossed by a full-height wall, fixed screen, fitted
    # wardrobe or chimney. Ignore furniture, walking positions and decoration.
    nx, ny = round(length*10), round(width*10)
    bits = 0
    for x,y,w,h,rise in rows:
        if rise < 2.4 or x < .12 or y < .12 or y > width-.12:
            continue
        if reflect:
            y = width-y
        left, right = max(0, floor((x-w/2)*10)), min(nx, ceil((x+w/2)*10))
        for j in range(max(0, floor((y-h/2)*10)), min(ny, ceil((y+h/2)*10))):
            bits |= ((1 << (right-left))-1) << (j*nx+left)
    return bits

def draw(number, length, width, rows):
    # Keep the same metric scale on both axes. Pantry and bed footprints
    # are independent of wall colour. The arrow points in from the hall.
    scale = min(534/(length+1.88), 337/width)
    cx, cy = (624-(length+1.58)*scale)/2, (390-width*scale)/2
    paper, oak, ink, blue = '#efeadd','#b48454','#233d37','#779491'
    lines = ['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 624 390" width="624" height="390">',
             f'<title>Suite {number} · entrance on the left, balconies on the right</title>',
             f'<rect width="624" height="390" fill="{paper}"/>',
             f'<g transform="translate({cx:.2f} {cy:.2f}) scale({scale:.3f})">']
    def rect(x,y,w,d,fill,stroke='none',r=0):
        lines.append(f'<rect x="{x-w/2:.3f}" y="{y-d/2:.3f}" width="{w:.3f}" height="{d:.3f}" rx="{r}" fill="{fill}" stroke="{stroke}" stroke-width=".025"/>')
    rect(length/2,width/2,length,width,'#fffcf4')
    for i in range(2 if width>9 else 1):
        span = width/(2 if width>9 else 1)
        top = (i+.5)*span
        rect(length+.812,top,1.64,span*.677,'#e7dbc6',oak)
        for j in range(1,9):
            rect(length+j*.187,top,.011,span*.668,'#c6b298')
        rect(length,top,.084,span,ink)
        rect(length,top,.096,span*.647,'#a9c4c2')
        rect(length,top,.131,span*.311,'#fffcf4')
    for x,y,w,h,rise in sorted(rows,key=lambda b:b[-1]):
        if rise>=2.4:
            rect(x,y,w,h,ink if w<.31 or h<.31 else '#536963')
        elif abs(w-2.91)<.005 and abs(h-.72)<.005:
            rect(x,y,w,h,oak,ink)
            rect(x+.826,y,.504,.405,'#e0dccf',ink,.064)
            for i in [-1,1]:
                for j in [-1,1]:
                    rect(x-.55+i*.13,y+j*.13,.192,.192,ink,r=.095)
        elif abs(rise-.39)<.005 and max(w,h)>2:
            rect(x,y,w,h,'#d2dfdb',ink,.064)
            if w>h:
                for side in [-1,1]:
                    rect(x-.735,y+.449*side,.426,.809,'white',blue,.08)
                rect(x+.688,y,.273,h*.99,blue)
            else:
                sign=1 if y>width*.5 else -1
                for side in [-1,1]:
                    rect(x+.449*side,y+.735*sign,.809,.426,'white',blue,.08)
                rect(x,y-.688*sign,w*.99,.273,blue)
        elif min(w,h)>.21:
            tone=blue if rise==0 and min(w,h)>.65 else '#d4ba94'
            rect(x,y,w,h,tone,'#947853',min(w,h)*.126)
    lines.append(f'<path transform="translate(-.67 {width/2})" d="M-.42 0H.47 M.17 -.27L.47 0 .17 .27" fill="none" stroke="{oak}" stroke-width=".075" stroke-linecap="round" stroke-linejoin="round"/>')
    lines.append('</g></svg>')
    return ''.join(lines)

def export(out):
    dest = out/'plans'
    dest.mkdir(exist_ok=True)
    index = {}
    for room, length, width, rows in footprints((out/'aspen.bin').read_bytes()):
        assert room not in index
        # Check fitted and movable furniture boxes against partitions and each
        # other. Omit construction joints between assembled full-height walls.
        for (x,y,w,h,rise),(u,v,r,t,height) in combinations(rows,2):
            if min(rise,height)>=2.4:
                continue
            overlap=min(min(x+w/2,u+r/2)-max(x-w/2,u-r/2),
                        min(y+h/2,v+t/2)-max(y-h/2,v-t/2))
            if overlap>.029:
                raise ValueError(f'Suite {room}, overlapping footprints at {(x,y)} and {(u,v)} by {overlap:.3f} m')
        signature = walls(rows,length,width)
        assert signature and len(rows)>10
        index[room] = (length,width,signature,walls(rows,length,width,True))
        (dest/f'{room}.svg').write_text(draw(room,length,width,rows))
    assert len(index)==100
    comparisons = []
    for a,b in combinations(sorted(index),2):
        l,w,p,_ = index[a]
        u,v,q,reverse = index[b]
        diff = None if (l,w)!=(u,v) else min((p^q).bit_count(),(p^reverse).bit_count())
        comparisons.append(dict(a=a,b=b,changed_cells=diff))
    matched = sorted((r for r in comparisons if r['changed_cells'] is not None),key=lambda r:r['changed_cells'])
    duplicates = [r for r in matched if not r['changed_cells']]
    report = dict(suites=len(index),pairs=len(comparisons),same_size=len(matched),duplicates=duplicates,
                  closest=matched[:12],grid_cm=10,entrance='left',mirrors_checked=True,
                  includes='Walls, fixed screens, full-height cupboards and chimneys. Excludes movable furnishings, lights, colours and suite IDs.')
    (out/'plans.json').write_text(json.dumps(report,indent=2))
    print('Architectural layouts',len(index),'pairs',len(comparisons),'closest',matched[:3],'duplicates',duplicates[:8])
    assert len(comparisons)==4950 and not duplicates

if __name__=='__main__':
    export(Path(sys.argv[1]).resolve())
