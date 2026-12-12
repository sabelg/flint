"""Bake an editable world's surrounding volumetric landscape into a static Flint draw."""
import itertools
import json
from pathlib import Path
import sys

import numpy as np

from import_region import cube, ORIGIN, WIDTH, DEPTH

START, END = -128, 192
BOTTOM, TOP = -32, 160
LEAVES = (129,130,131,155)
LOGS = (3,12,14,78,84)


def horizon(records):
    # Dense y/z/x volume during the offline bake only. Adjacent shard faces
    # need each other's occupancy, especially around suspended roofs and trees.
    side = END-START
    volume = np.zeros((TOP-BOTTOM,side,side),dtype=np.uint8)
    for x,y,z,seed,diff,water,*_ in records:
        if not BOTTOM <= y < TOP: continue
        xx,zz=x-ORIGIN[0]-START,z-ORIGIN[2]-START
        if xx+32<=0 or zz+32<=0 or xx>=side or zz>=side: continue
        b=np.frombuffer(cube(seed,diff,water),np.uint8).reshape(32,32,32).transpose(1,0,2)
        x0,x1=max(0,xx),min(side,xx+32)
        z0,z1=max(0,zz),min(side,zz+32)
        volume[y-BOTTOM:y-BOTTOM+32,z0:z1,x0:x1]=b[:,z0-zz:z1-zz,x0-xx:x1-xx]
    # Flora sprites at long range are below the terrain sample size.
    cards=(volume>=129) & (volume<191) & ~np.isin(volume, LEAVES)
    volume[cards]=0

    # Suppress enclosed subterranean cave meshes, keeping the visible hillside
    # and a four-meter cut beneath its lowest neighboring ground surface.
    natural=np.isin(volume,(1,2,4,7,8,9,13,17,36,37,40,77,80))
    grade=(volume.shape[0]-1)-np.argmax(natural[::-1],axis=0)
    grade[~np.any(natural,axis=0)]=0
    padded=np.pad(grade,12, mode='edge')
    bottom=np.minimum.reduce([padded[dz:dz+side,dx:dx+side] for dx in range(0,25,4) for dz in range(0,25,4)])-4
    volume[np.arange(TOP-BOTTOM)[:,None,None] < bottom[None,:,:]]=4

    # Retain exact nearby voxels. Beyond them, reduce columns horizontally
    # while preserving each vertical interval, including narrow airborne gaps.
    # Choose real columns near the median ground level; avoid averaging a
    # treetop together with a roof or erasing the air beneath a canopy.
    result=volume.copy()
    for z in range(START,END):
        for x in range(START,END):
            distance=max(-x-1,x-WIDTH,-z-1,z-DEPTH)
            step=1 if distance<8 else (2 if distance<32 else (4 if distance<72 else 8))
            if step==1 or x%step or z%step:continue
            xx,zz=x-START,z-START
            g=grade[zz:zz+step,xx:xx+step]
            median=np.median(g)
            dz,dx=min(itertools.product(range(step),repeat=2),
                      key=lambda p:(abs(int(g[p])-median),abs(2*p[0]-step+1)+abs(2*p[1]-step+1)))
            col=volume[:,zz+dz,xx+dx].copy()
            # Retain leaf masses when sparse foliage occupies at least half a
            # coarse sample. Trunks use their physical one-meter footprint.
            patch=volume[:,zz:zz+step,xx:xx+step]
            canopy=np.isin(patch, LEAVES)
            majority=(2*canopy.sum(axis=(1,2))>=step*step)
            empty=(col==0)&majority
            if empty.any():
                for i in np.nonzero(empty)[0]:
                    col[i]=np.bincount(patch[i][canopy[i]]).argmax()
            result[:,zz:zz+step,xx:xx+step]=col[:,None,None]
            # Coarse silhouettes must not turn a one-block trunk or pillar
            # into a several-meter-wide solid column.
            logs=np.isin(patch,LOGS)
            local=result[:,zz:zz+step,xx:xx+step]
            local[np.isin(local,LOGS)&~logs]=0
            local[logs]=patch[logs]
    return result


def panels(volume):
    # Iterate material surfaces by plane. Greedy coplanar rectangles span
    # the same material only. Where an exterior face borders a cavity it is
    # classified independently, so treetop undersides and arches stay open.
    y_size,z_size,x_size=volume.shape
    owner=np.ones((1,z_size,x_size),dtype=np.bool_)
    owner[:,-START:DEPTH-START,-START:WIDTH-START]=False
    rectangles=[]
    for side in range(6):
        axis=(2,2,0,0,1,1)[side]
        neighbor=np.roll(volume, -1 if side%2==0 else 1, axis=axis)
        visible=(volume!=0)&(neighbor==0)&owner
        end=[slice(None)]*3
        end[axis]=-1 if side%2==0 else 0
        visible[tuple(end)]=False
        # Enclosed liquid touching solid terrain has no exposed face. Adjacent
        # empty shoreline/filled land transitions emerge from the same rule.
        data=np.where(visible,volume,0).swapaxes(0,axis)
        for layer,field in enumerate(data):
            # All play cameras stay inside the editable x/z envelope. The far
            # side of an opaque face outside that envelope can never be seen.
            coord = layer+(side%2==0)+(BOTTOM if axis==0 else START)
            if ((side==0 and coord>WIDTH) or (side==1 and coord<0) or
                (side==4 and coord>DEPTH) or (side==5 and coord<0)):
                continue
            if not np.any(field):continue
            occupied=list(zip(*np.nonzero(field)))
            for a,b in occupied:
                mat=int(field[a,b])
                if not mat:continue
                w=h=1
                limit=4 if mat in LEAVES or (mat==1 and side!=2) else 24
                while w<limit and b+w<field.shape[1] and field[a,b+w]==mat:w+=1
                while h<limit and a+h<field.shape[0] and np.all(field[a+h,b:b+w]==mat):h+=1
                field[a:a+h,b:b+w]=0
                pos=layer+(side%2==0)
                if axis==0:  # layer y, field z/x
                    lo,hi=(b+START,pos+BOTTOM,a+START),(b+w+START,pos+BOTTOM,a+h+START)
                elif axis==1:  # layer z, field y/x
                    lo,hi=(b+START,a+BOTTOM,pos+START),(b+w+START,a+h+BOTTOM,pos+START)
                else:  # layer x, field z/y
                    lo,hi=(pos+START,b+BOTTOM,a+START),(pos+START,b+w+BOTTOM,a+h+START)
                rectangles.append((side,mat,*lo,*hi))
    return rectangles


def source(rects):
    # Two printable base-64 digits per coordinate keep the native and browser
    # builders independent of an external loader.
    def encode(n):
        if not 0 <= n < 4096: raise ValueError(n)
        return chr(63+(n >> 6))+chr(63+(n & 63))
    stream=[]
    for face,m,x,y,z,X,Y,Z in rects:
        stream.extend(encode(n) for n in (face,m,x+128,y+256,z+128,X+128,Y+256,Z+128))
    encoded=''.join(stream).replace('\\','\\\\')
    return f'''"""Volumetric mesh of the neighboring Biomes shards, with their block materials."""
from flint.assets.mesh_builder import MeshBuilder
from flint.core.math import Vec3
from flint.procedural.textures import mat_pbr
from flint.sketch import Stage3D
from art.atlas import tile

comptime _RECTS: StaticString = "{encoded}"

@always_inline
def _number(index: Int) -> Int:
    var a = _RECTS.as_bytes()
    return (Int(a[index*2])-63)*64 + Int(a[index*2+1])-63

def add_backdrop(mut stage: Stage3D):
    var mesh = MeshBuilder()
    for i in range({len(rects)}):
        var base = i*8
        var face = _number(base)
        var material = _number(base+1)
        var low = Vec3(Float32(_number(base+2)-128),Float32(_number(base+3)-274),Float32(_number(base+4)-128))
        var high = Vec3(Float32(_number(base+5)-128),Float32(_number(base+6)-274),Float32(_number(base+7)-128))
        var n = Vec3(0,Float32(1 if face==2 else -1),0)
        if face < 2: n = Vec3(Float32(1 if face==0 else -1),0,0)
        elif face > 3: n = Vec3(0,0,Float32(1 if face==4 else -1))
        var index = tile(material,face)
        var start = mesh.mesh.vertex_count()
        for k in range(4):
            var u=k==1 or k==2
            var v=k>=2
            var p=Vec3(high.x if u else low.x,low.y,high.z if v else low.z)
            if face < 2: p=Vec3(low.x,high.y if v else low.y,high.z if u else low.z)
            elif face > 3: p=Vec3(high.x if u else low.x,high.y if v else low.y,low.z)
            if material==192 and face==2: p.y-=.13
            var tu=(Float32(index%16*32)+4.5+23*Float32(Int(u)))/512
            var tv=(Float32(index//16*32)+4.5+23*Float32(Int(v)))/1024
            _=mesh.add_vertex(p,n,tu,tv)
        mesh.add_quad(start,start+1,start+2,start+3)
    var atlas=stage.load_texture("examples/sketches/biomes/art/atlas.png")
    var mat=mat_pbr(Vec3(1,1,1),roughness=1,albedo_tex=atlas)
    mat.asset.alpha_cutoff=.42
    _=stage.add(mesh^.finish(),mat,name="River valley horizon")
'''


if __name__ == '__main__':
    with open(sys.argv[1]) as f:
        terrain=horizon(map(json.loads,f))
    rects=panels(terrain)
    Path(sys.argv[2]).write_text(source(rects))
    print(len(rects), 'surface rectangles')
