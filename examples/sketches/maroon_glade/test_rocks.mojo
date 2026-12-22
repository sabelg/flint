from std.testing import assert_equal, assert_true
from flint.core.math import Vec3
from flint.sketch.prop_physics import BALL, BREAKABLE_ROCK, PropBody
from motion import Walker
from forest import blocks_view, tree_base, trunk_radius
from props import parcel, update_glade, target_prop
from rocks import RockField, BOULDERS, BROKEN, CARRIED, FLYING, GROUND, radius, top, PLAYER_RADIUS

def test_throw_parcel_at_trunk() raises:
    var field = RockField()
    var hero = Walker(0, 0, 0, 0, 0, 0)
    var crate = parcel()
    var dt = Float32(1) / 60
    var direction = Vec3(crate.center.x, 0, crate.center.z).normalized()
    for _ in range(36):
        update_glade(field, crate, hero, dt, direction.x, direction.z, False, False, False)
    update_glade(field, crate, hero, dt, 0, 0, False, True, False)
    assert_true(crate.carried)
    var tree_id = 16
    var tree = tree_base(tree_id)
    for _ in range(180):
        var delta = Vec3(tree.x - hero.x, 0, tree.z - hero.z)
        if delta.length() < 3.3:
            break
        direction = delta.normalized()
        update_glade(field, crate, hero, dt, direction.x, direction.z, False, False, False)
        assert_true(crate.carried)
    assert_true((Vec3(tree.x - hero.x, 0, tree.z - hero.z)).length() < 3.3)
    assert_true(crate.center.y > 2.45)
    update_glade(field, crate, hero, dt, 0, 0, False, True, False)
    assert_true(not crate.carried and crate.velocity.dot(direction) > 6)
    var hit_tree = False
    for _ in range(60):
        update_glade(field, crate, hero, dt, 0, 0, False, False, False)
        if crate.contact == 1 + BOULDERS + tree_id:
            assert_true(crate.impact > 1 and crate.center.y > 1)
            assert_true(crate.velocity.dot(direction) < 0)
            hit_tree = True
            break
    assert_true(hit_tree)


def test_push_parcel() raises:
    # On clear ground, walking into a parcel should transfer forward momentum.
    var field = RockField()
    var crate = parcel()
    var hero = Walker(crate.center.x - 1.2, 0, crate.center.z, 0, 90, 0)
    var dt = Float32(1) / 60
    var touched = False
    for _ in range(23):
        update_glade(field, crate, hero, dt, 1, 0, False, False, False)
        if crate.velocity.x > 1:
            touched = True
            break
    assert_true(touched)
    var on_release = crate.center.x
    for _ in range(6):
        update_glade(field, crate, hero, dt, 0, 0, False, False, False)
    assert_true(crate.center.x > on_release + .08)
    assert_true(abs(crate.center.y - crate.half.y) < .001)


def test_scan_presets() raises:
    var dt=Float32(1)/60
    var field=RockField()
    var hero=Walker(0,0,0,0,180,0)
    var base=Vec3(-6,.4,1)
    var half=Vec3(.45,.4,.35)
    var crate=PropBody(base+Vec3(0,1.5,0),half,2)
    for _ in range(160):
        update_glade(field,crate,hero,dt,0,0,False,False,False,base,half)
    assert_true(abs(crate.center.y-1.2)<.001)
    assert_true(abs(crate.velocity.y)<.01)

    var ball=PropBody(Vec3(-7,.4,1),Vec3(.4,.15,.3),2)
    ball.preset=BALL
    ball.velocity.x=2
    for _ in range(30):
        update_glade(field,ball,hero,dt,0,0,False,False,False)
    assert_true(ball.center.x > -6.25 and abs(ball.center.y-.4)<.001)
    assert_true(ball.velocity.x>1)
    # Two spheres at a diagonal miss despite their rectangular bounds overlapping.
    assert_true(not ball.sphere(ball.center+Vec3(.75,.5,0),.4,55))

    var rock=PropBody(Vec3(-6,3,1),half,2)
    rock.preset=BREAKABLE_ROCK
    for _ in range(100):
        update_glade(field,rock,hero,dt,0,0,False,False,False)
    assert_true(rock.broken)
    var restored=PropBody.restore(rock.words())
    assert_true(restored.broken and restored.preset==BREAKABLE_ROCK)
    # The same impulse gives the heavier scan less throw velocity.
    var light=parcel()
    var heavy=parcel()
    heavy.mass=8
    light.attach(Vec3())
    heavy.attach(Vec3())
    update_glade(field,light,hero,dt,0,0,False,True,False)
    field.action_left=0
    update_glade(field,heavy,hero,dt,0,0,False,True,False)
    assert_true(abs(light.velocity.z)>abs(heavy.velocity.z)*3.8)


def main() raises:
    # A wide, thin phone scan begins overlapping the hero on import.
    var thin = PropBody(Vec3(-.82,.65,-.70),Vec3(1,.025,1))
    var standing = Walker(0,0,0,0,180,0)
    var clearing = RockField()
    for _ in range(60):
        update_glade(clearing,thin,standing,.016,0,0,False,False,False)
        assert_true(thin.center.y>=.0249)
    assert_true(abs(thin.center.y-.025)<.001)
    update_glade(clearing,thin,standing,.016,0,0,False,True,False)
    assert_true(thin.carried)
    # With a stone and two reachable props, the hand-distance winner accepts the lift.
    var lantern=PropBody(Vec3(-.55,.45,0),Vec3(.18,.30,.16),.5)
    var timber=PropBody(Vec3(-1.65,.45,0),Vec3(.36,.36,.36),12)
    var light_field=RockField()
    var heavy_field=RockField()
    assert_true(target_prop(light_field,lantern,standing))
    assert_true(not target_prop(heavy_field,timber,standing))
    timber.center=lantern.center
    update_glade(light_field,lantern,standing,.016,0,0,False,True,False)
    update_glade(heavy_field,timber,standing,.016,0,0,False,True,False)
    for _ in range(13):
        update_glade(light_field,lantern,standing,.016,0,0,False,False,False)
        update_glade(heavy_field,timber,standing,.016,0,0,False,False,False)
    assert_true(lantern.carried and lantern.center.y>2.4 and light_field.action_left==0)
    assert_true(timber.carried and timber.center.y<2 and heavy_field.action_left>.2)
    for _ in range(35): update_glade(heavy_field,timber,standing,.016,0,0,False,False,False)
    assert_true(timber.center.y>2.6 and heavy_field.action_left==0)
    test_scan_presets()
    test_push_parcel()
    test_throw_parcel_at_trunk()
    var field = RockField()
    var hero = Walker(0,0,0,0,0,0)
    assert_equal(field.nearest(hero),0)
    # Empty hands cannot lift a rock from across the meadow.
    hero.x = 7
    field.update(hero,.016,0,0,False,True,False)
    assert_equal(field.held(),-1)
    # Walking directly through a resting rock stops at its solid perimeter.
    hero.x = field.bodies[0].position.x
    hero.z = field.bodies[0].position.z
    field.update(hero,.016,0,0,False,False,False)
    assert_true((field.bodies[0].position-Vec3(hero.x,0,hero.z)).length() >= radius(0)+.319)
    hero.x = 0
    hero.z = 0
    field.update(hero,.016,0,0,False,True,False)
    assert_equal(field.bodies[0].mode,CARRIED)
    hero.x = 2.7
    hero.y = .25
    field.update(hero,.016,0,0,False,False,False)
    assert_equal(field.bodies[0].position.x,hero.x)
    assert_true(field.bodies[0].position.y>2.6)
    # Place a second rock at the descending end of this throw.
    field.bodies[1].position = Vec3(2.7,0,5.23)
    field.update(hero,.016,0,0,False,True,False)
    assert_equal(field.bodies[0].mode,FLYING)
    assert_true(field.bodies[0].velocity.z>0)
    var peak = field.bodies[0].position.y
    for _ in range(180):
        field.update(hero,.016,0,0,False,False,False)
        peak = max(peak,field.bodies[0].position.y)
    assert_true(peak>3)
    assert_equal(field.bodies[0].mode,BROKEN)
    assert_equal(field.bodies[1].mode,BROKEN)
    for i in range(4):
        var p = field.chips[i].pos
        assert_true(p.y>=0 and p.y<.001)
        assert_true((p-field.bodies[0].position).length()>.1)
    field = RockField()
    for i in range(BOULDERS):
        assert_equal(field.bodies[i].mode,GROUND)
    hero.x = 0
    field.update(hero,.016,0,0,False,False,True)
    assert_equal(field.bodies[0].mode,BROKEN)
    assert_equal(hero.clip,5)
    # Land on the top from above, stay supported, jump again, then walk off.
    field = RockField()
    hero = Walker(1.15,1.01,-.25,-2,0,2)
    for _ in range(60): field.update(hero,.016,0,0,False,False,False)
    assert_equal(hero.y,top(0))
    assert_equal(hero.clip,0)
    field.update(hero,.016,0,0,True,False,False)
    assert_true(hero.speed_y>0 and hero.y>top(0))
    for _ in range(75): field.update(hero,.016,0,0,False,False,False)
    for _ in range(30): field.update(hero,.016,1,0,False,False,False)
    assert_equal(hero.y,Float32(0))
    # Use the rendered trunk's world coordinates for walking and throwing.
    var tree = tree_base(21)
    hero = Walker(tree.x-2,0,tree.z,0,90,0)
    for _ in range(60): field.update(hero,.016,1,0,False,False,False)
    assert_true(abs(tree.x-hero.x-trunk_radius(21)-PLAYER_RADIUS)<.002)
    assert_equal(hero.clip,0)
    assert_true(blocks_view(21,tree.x,tree.z+3))
    assert_true(not blocks_view(21,tree.x+7,tree.z+3))
    field.bodies[0].position = Vec3(tree.x-3,1,tree.z)
    field.bodies[0].velocity = Vec3(8,1,0)
    field.bodies[0].mode = FLYING
    for _ in range(25): field.update(hero,.016,0,0,False,False,False)
    assert_equal(field.bodies[0].mode,BROKEN)
    assert_true(field.bodies[0].position.y>.1)
    # A grounded fragment sleeps, then gains momentum when Maroon walks into it.
    field = RockField()
    field.fracture(0)
    hero = Walker(-4,0,0,0,90,0)
    for _ in range(200): field.update(hero,.016,0,0,False,False,False)
    var resting = field.chips[0].pos
    assert_equal(field.chips[0].velocity.length_squared(),Float32(0))
    hero.x = resting.x-.75
    hero.z = resting.z
    for _ in range(22): field.update(hero,.016,1,0,False,False,False)
    assert_true(field.chips[0].pos.x>resting.x+.65)
    field.chips[0].pos = Vec3(-3,0,3)
    field.chips[1].pos = Vec3(-2.75,0,3)
    field.chips[0].velocity = Vec3(4,0,0)
    field.chips[1].velocity = Vec3()
    field.update(hero,.016,0,0,False,False,False)
    assert_true(field.chips[1].velocity.x>0)
    field = RockField()
    assert_true(field.chips[0].pos.y < -1)
    print("Passed rock, platform, trunk, camera and kickable rubble checks.")
