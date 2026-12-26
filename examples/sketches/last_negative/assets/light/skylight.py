"""Bake the salt conservatory's original sky, warm slit light and blue fill into RGBE."""
from math import cos,sin,pi,exp,frexp
from pathlib import Path
w,h=128,64
def rgbe(rgb):
    m,e=frexp(max(rgb))
    return bytes([int(min(255,ch*m/max(rgb)*256)) for ch in rgb]+[e+128])
with Path(__file__).with_name('skylight.hdr').open('wb') as f:
    f.write(f'#?RADIANCE\nFORMAT=32-bit_rle_rgbe\n\n-Y {h} +X {w}\n'.encode())
    for y in range(h):
        lat=pi*(.5-(y+.5)/h)
        row=[]
        for x in range(w):
            a=(x+.5)/w*2*pi
            normal=(cos(lat)*cos(a),sin(lat),cos(lat)*sin(a))
            sky=max(0,normal[1]);slit=exp(10*(.53*normal[0]+.63*normal[1]+.565*normal[2]-1))
            reflected=exp(5*(-.69*normal[0]+.27*normal[1]+.669*normal[2]-1))
            row.append(rgbe([(.44,.48,.50)[i]+sky*(.30,.51,.78)[i]+slit*(4.8,3.45,1.96)[i]+reflected*(.72,1.04,1.25)[i] for i in range(3)]))
        f.write(bytes([2,2,0,w]))
        for i in range(4):f.write(bytes([w])+bytes(v[i] for v in row))
