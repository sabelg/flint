"""Glade-local Wasm storage for a fixed stacking base and loose scan debris."""
from flint.core.math import Vec3
from flint.sketch.browser import find_draw, set_position
from flint.sketch.browser_props import load_prop, store_prop
from flint.sketch.prop_physics import PropBody
from debris import BURIED

comptime SCAN_CHIPS = 4

def empty_base() -> PropBody:
    return PropBody(Vec3(0,BURIED,0),Vec3(.01,.01,.01))

def update_scan_chips(body: PropBody, just_broke: Bool, dt: Float32):
    if not body.broken: return
    for i in range(SCAN_CHIPS):
        var chip=load_prop(2+i,empty_base())
        if just_broke:
            var dir=Vec3(Float32(1 if i%2 else -1),0,Float32(1 if i//2 else -1))
            chip=PropBody(body.center+dir*.12,Vec3(.095,.072,.095),.2,.3)
            chip.velocity=dir*(1+.36*Float32(i))+Vec3(0,1.8+.35*Float32(i),0)+body.velocity*.18
        if body.broken and chip.center.y>BURIED:
            var step=min(Float32(.06),max(Float32(0),dt))
            chip.advance(step,Vec3(0,-18,0))
            if chip.plane(Vec3(),Vec3(0,1,0),0):
                var drag=max(Float32(0),1-8*step)
                chip.velocity.x*=drag
                chip.velocity.z*=drag
            store_prop(2+i,chip)
            set_position(find_draw("Scan chips",i),chip.center.x,chip.center.y,chip.center.z)

def hide_scan_chips():
    for i in range(SCAN_CHIPS):
        set_position(find_draw("Scan chips",i),0,BURIED,0)
