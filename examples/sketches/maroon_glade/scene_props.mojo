"""Extra scene bodies and bounded save-game fields for the browser guest."""
from flint.core.math import Vec3
from flint.sketch.browser import state_get, state_set
from flint.sketch.browser_props import load_prop, store_prop
from flint.sketch.prop_physics import PropBody
from debris import BURIED
from motion import Walker
from props import advance_glade_prop, target_prop, surface_distance_squared
from rocks import RockField

comptime SHELF_FIRST = 6
comptime SHELF_COUNT = 8

def absent_prop() -> PropBody:
    return PropBody(Vec3(0,BURIED,0), Vec3(.01,.01,.01))

def view_word(key: Int) -> Float32:
    var offset=key-1000
    return load_prop(offset//16,absent_prop()).words()[offset%16]

def edit_word(key: Int, value: Float32):
    var offset=key-1000
    var p=load_prop(offset//16,absent_prop()).words()
    p[offset%16]=value
    store_prop(offset//16,PropBody.restore(p))

def checkpoint_slot(i: Int) -> Bool:
    return (i>=0 and i<=5) or (i>=23 and i<=24) or i==30 or i==31 or (i>=54 and i<=245) or i==252

def nearest_placed(field: RockField, active: PropBody, walk: Walker) -> Int:
    if active.carried or field.held()>=0: return -1
    var hand=Vec3(walk.x,walk.y+.8,walk.z)
    var best=surface_distance_squared(active,hand) if target_prop(field,active,walk) else Float32(2.8)
    var chosen = -1
    for slot in range(SHELF_FIRST,SHELF_FIRST+SHELF_COUNT):
        var p=load_prop(slot,absent_prop())
        if p.center.y<=BURIED or not target_prop(field,p,walk): continue
        var distance=surface_distance_squared(p,hand)
        if distance<best:
            best=distance
            chosen=slot
    return chosen

def move_scene_props(field: RockField, mut active: PropBody, walk: Walker, previous: Vec3, dt: Float32):
    for slot in range(SHELF_FIRST,SHELF_FIRST+SHELF_COUNT):
        var p=load_prop(slot,absent_prop())
        if p.center.y<=BURIED or p.broken: continue
        advance_glade_prop(field,p,walk,previous,dt,Vec3(0,BURIED,0),Vec3())
        store_prop(slot,p)
    # Integrate all bodies to the same instant before resolving each pair once.
    for slot in range(SHELF_FIRST,SHELF_FIRST+SHELF_COUNT):
        var p=load_prop(slot,absent_prop())
        if p.center.y<=BURIED or p.broken: continue
        _=active.collide(p,100,100+slot)
        for other in range(slot+1,SHELF_FIRST+SHELF_COUNT):
            var q=load_prop(other,absent_prop())
            if q.center.y>BURIED and p.collide(q,100+slot,100+other):
                store_prop(other,q)
        store_prop(slot,p)
