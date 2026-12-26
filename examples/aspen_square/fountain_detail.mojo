"""Original procedural surface detail for the masonry, wet spill edge and moving water."""
from std.math import sqrt
from flint.core.math import Vec3
from flint.render.gaussian_layer import GaussianLayer
from kit import rnd
from fountain_recipe import SILL, HEAD, stone_tints


def fountain_layer(path: String) raises:
    var layer=GaussianLayer()
    var tints=stone_tints()
    for i in range(540):
        var u=rnd(i*37+51)
        var v=rnd(i*193+102)
        var z=4.122+(0.5-u)*5.405
        var y=0.383+v*(SILL-0.41)
        if abs(z-4.122)<1.32:
            continue
        var color=tints[Int((1.696-y)*8/1.36)*12+Int(u*12)]
        var c=Vec3(Float32(color>>16),Float32((color>>8)&255),Float32(color&255))*Float32(1.0/255.0)
        var radius=0.002+0.013*rnd(i+7)
        layer.add(Vec3(-18.658,y,z),Vec3(0,0,radius*2),Vec3(0,radius,0),c*(0.24+0.27*rnd(i+174)),0.22)
    for i in range(1696):
        var u=rnd(i*17+906)
        var radius=0.0013+0.0029*rnd(i*5+219)
        var fall=HEAD-0.205
        var z=4.122+(u-0.5)*2.653
        var phase=rnd(i*67+46)
        var bright=0.49+0.82*rnd(i*13+877)
        var color=Vec3(0.74,0.87,0.96)*bright
        layer.add(Vec3(-18.558,HEAD,z),Vec3(0,0,radius),Vec3(0,radius*3.9,0),
                  color,0.23+0.45*rnd(i*139+23),Vec3(0.064+0.074*rnd(i+41),-fall,0),
                  sqrt(4.905/fall),phase)
        if i%4==0:
            layer.add(Vec3(-18.431+0.119*rnd(i+99),0.207+0.023*rnd(i+72),z),
                      Vec3(0,0,0.023),Vec3(0.027,0.012,0),color,0.54)
    layer.save(path)
