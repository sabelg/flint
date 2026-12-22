"""Physical details for the natural-light take of the descent."""
from std.math import abs, exp, max, min, sin
from flint.assets.model import NativeMesh
from flint.core.math import Vec3
from flint.platform.os import write_bytes
from flint.procedural import fbm
from flint.procedural.geology import generate_fracture_network, evaluate_fracture_influence, grow_moss_colonies, MossConfig

def spruce_bench(x: Float32, t: Float32) -> Float32:
    # A wooded end moraine crosses the basin below the distant saddle.
    var crest=.41+.0016*x+.035*sin(x*.075)
    var section=(t-crest)/.138
    return exp(-section*section)*exp(-x*x/1550)

def natural_summit(u: Float32, along: Float32) -> Float32:
    # Two weathered summits separated by a low cirque. The east face catches the sun.
    var knots: Array[Float32,19]=[-1.28,-.80,-.71,-.59,-.515,-.47,-.428,-.29,-.19,-.08,.06,.19,.34,.49,.535,.63,.708,.82,1.28]
    var rises: Array[Float32,19]=[.068,.131,.092,.119,.161,.139,.157,.072,.052,.029,.023,.048,.093,.144,.173,.115,.129,.091,.06]
    var spine=u+.032*(along-.55)+.009*sin(11*u+5*along)
    var crest=rises[18]
    for k in range(1,19):
        if spine<knots[k]:
            var w=min(Float32(1),max(Float32(0),(spine-knots[k-1])/(knots[k]-knots[k-1])))
            w=w*(.55+.45*w*(3-2*w))
            crest=rises[k-1]+(rises[k]-rises[k-1])*w
            break
    var rough=fbm(u*19+along*2.8,along*10,octaves=3)
    var flank=1-min(Float32(1),abs(along-.55)*2)
    var rib=abs(sin(30*u+2.3*along+1.8*fbm(u*8,along*3)))
    return -.18+flank*(.18+crest+.010*rough)-(1-flank)*flank*.075*rib

def weather_outcrop(mut mesh: NativeMesh, years: Float32 = 12, seed: UInt32 = 184, mask_path: String = "") raises:
    var joints=generate_fracture_network(.91,184,1.05,4,4,3)
    var count=mesh.vertex_count()
    if len(mesh.colors)!=count*4: mesh.colors=List[UInt8](length=count*4,fill=255)
    var cracks=List[Float32](capacity=count)
    for i in range(count):
        var k=3*i
        var n=Vec3(mesh.normals[k],mesh.normals[k+1],mesh.normals[k+2])
        var p=Vec3(mesh.positions[k],mesh.positions[k+1],mesh.positions[k+2])
        var seam=evaluate_fracture_influence(p-Vec3(-.11,.43,-.03),joints,184)
        var groove=seam[0]*.17
        cracks.append(seam[1])
        mesh.positions[k]-=n.x*groove
        mesh.positions[k+1]-=n.y*groove
        mesh.positions[k+2]-=n.z*groove
        var damp=.85-.45*seam[1]+.15*seam[2]
        for ch in range(3):
            mesh.colors[4*i+ch]=UInt8(min(Float32(255),Float32(mesh.colors[4*i+ch])*damp))
    if years==0:
        if mask_path.byte_length():
            var bare=List[UInt8](length=count,fill=0)
            if not write_bytes(mask_path,bare): raise Error("Cannot write bare moss mask")
        print("Outcrop moss coverage",Float32(0),"overhang coverage",Float32(0))
        return
    var colonies=grow_moss_colonies(mesh,MossConfig(spore_count=22,elapsed_years=years,max_cushion_thickness=.0025,
                                     sun_dir=Vec3(-.62,.64,.45),seed=seed),cracks)
    print("Outcrop moss coverage",colonies.covered_fraction,"overhang coverage",colonies.overhang_moss_fraction)
    if mask_path.byte_length():
        var mask=List[UInt8](capacity=count)
        for value in colonies.moss_mask: mask.append(UInt8(255*value))
        if not write_bytes(mask_path,mask): raise Error("Cannot write outcrop moss mask")
    mesh=colonies.mesh.copy()
