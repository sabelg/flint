"""Bell Crossing puzzle, shared by the native sketch and browser guest."""
from flint.core.math import Vec3
from flint.sketch.prop_physics import PropBody
from motion import Walker
from flint.sketch.mechanisms import BellTrigger, Hinge, PressurePlate, step_gate
from rocks import RockField, GROUND, FLYING, BOULDERS

comptime PAD_X = Float32(-2)
comptime PAD_Z = Float32(7)
comptime NEAR_BANK = Float32(7.95)
comptime FAR_BANK = Float32(12.05)
comptime WALK_WIDTH = Float32(.82)

def on_pad(walk: Walker) -> Bool:
    return (walk.x-PAD_X)**2 + (walk.z-PAD_Z)**2 < Float32(3.24) and walk.y < 1.1

def at_bell(walk: Walker, x: Float32, z: Float32) -> Bool:
    return BellTrigger(Vec3(x,0,z),1.8,1.1).in_reach(Vec3(walk.x,walk.y,walk.z))

def use_crossing(mut progress: Float32, mut field: RockField, mut body: PropBody,
                 walk: Walker, bell_x: Float32, bell_z: Float32, model_only: Bool = False) -> Bool:
    if progress == 1 and at_bell(walk,bell_x,bell_z):
        progress = 2
        return True
    if progress != 0 or not on_pad(walk): return False
    var held = field.held()
    if held >= 0 and not model_only:
        field.bodies[held].mode = GROUND
        field.bodies[held].position = Vec3(PAD_X,.145,PAD_Z)
        field.bodies[held].velocity = Vec3()
    elif body.carried:
        body.release(Vec3())
        body.center = Vec3(PAD_X,body.support_height()+.145,PAD_Z)
    else: return False
    progress = .001
    return True

def weigh_pad(mut progress: Float32, mut field: RockField, body: PropBody, model_only: Bool):
    if progress != 0: return
    if PressurePlate(Vec3(PAD_X,.145,PAD_Z),.68,.68).pressed(body):
        progress = .001
    if model_only: return
    for i in range(BOULDERS):
        ref rock = field.bodies[i]
        if rock.mode != FLYING or rock.velocity.y >= 0: continue
        if abs(rock.position.x-PAD_X)<.70 and abs(rock.position.z-PAD_Z)<.70 and rock.position.y<.75:
            rock.mode=GROUND
            rock.position=Vec3(PAD_X,.145,PAD_Z)
            rock.velocity=Vec3()
            progress=.001
            return

def step_crossing(mut walk: Walker, previous: Vec3, mut progress: Float32, dt: Float32):
    if progress > 0 and progress < 1:
        progress = step_gate(progress,1/.7,dt)
    if walk.z > NEAR_BANK and walk.z < FAR_BANK:
        if progress >= 1 and abs(walk.x) <= WALK_WIDTH: return
        if previous.z <= NEAR_BANK: walk.z = NEAR_BANK
        elif previous.z >= FAR_BANK: walk.z = FAR_BANK
        else: walk.x = max(-WALK_WIDTH,min(WALK_WIDTH,walk.x))

def deck_angle(progress: Float32) -> Float32:
    return Hinge(-72,0).angle(progress)
