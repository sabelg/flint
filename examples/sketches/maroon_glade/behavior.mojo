from flint.sketch.browser import (
    set_scale, crossfade_clip, set_clip_rate, find_draw, key_down, set_position, set_rotation, state_get,
    state_set, state_get_int, state_set_int,
)
from flint.sketch.browser_lights import set_sun_shadow
from crossing import deck_angle, step_crossing, use_crossing, weigh_pad
from motion import Walker, slope_direction, pivot_height, playback_rate
from mill import MILL_X, mill_ball, step_mill, near_release, cable_vertex, hit_water
from flint.sketch.browser_geometry import set_vertex
from flint.core.math import Vec3
from flint.sketch.browser_props import load_prop, store_prop
from props import grip_pose, parcel, update_glade, target_prop
from scene_props import edit_word, view_word, checkpoint_slot, move_scene_props, nearest_placed
from scan_bodies import empty_base, update_scan_chips, hide_scan_chips
from debris import Chip
from forest import TREES, view_mask
from rocks import RockField, Rock, BOULDERS, CHIPS, FLYING, BROKEN

# Slots 32..47 cache hero meshes. Rock and fragment state fit in the 256-slot guest.
comptime ROCK_DRAWS = 48
comptime ROCK_STATE = ROCK_DRAWS+BOULDERS
comptime CHIP_STATE = ROCK_STATE+8*BOULDERS

@export("flint_control")
def input(key: Int32, value: Float32) abi("C"):
    if key>=1000 and key<1512: edit_word(Int(key),value)
    elif key>=2000 and key<2256 and checkpoint_slot(Int(key)-2000):
        state_set(Int(key)-2000,value)
        if key==2252:
            set_rotation(find_draw("Crossing deck"),deck_angle(value)-deck_angle(0),0,0)
    elif key==15: state_set(246,max(Float32(0),min(Float32(2),value)))
    elif key==16: state_set(253,max(Float32(-4),min(Float32(4),value)))
    elif key==17: state_set(254,max(Float32(-1),min(Float32(3),value-15)))
    elif key==18 and value>0:
        state_set(252,0)
        state_set(255,1)
        state_set(19,1)
    elif key>=0 and key<3:
        state_set(10+Int(key),value)
        if key==2 and value>0: state_set(13,1)
    elif key>=3 and key<=5 and value>0:
        state_set(17+Int(key)-3,1)
    elif key>=6 and key<=13:
        var body=load_prop(0,parcel())
        if key==6:
            if body.broken: hide_scan_chips()
            body=parcel()
            store_prop(1,empty_base())
            if value>0: body.center=Vec3(state_get(0)-.82,.65,state_get(2)-.70)
        elif key==7: body.half.x=max(Float32(.025),value)
        elif key==8: body.half.y=max(Float32(.025),value)
        elif key==9: body.half.z=max(Float32(.025),value)
        elif key==10: body.preset=min(2,max(0,Int(value)))
        elif key==11: body.mass=min(Float32(20),max(Float32(.25),value))
        elif key==12 and not body.carried and not body.broken and body.preset==0:
            store_prop(1,body)
            body.center.y+=2*body.half.y+.04
            body.velocity=Vec3()
        elif key==13: store_prop(1,empty_base())
        store_prop(0,body)

    if key==16 or key==17:
        var i=0
        while True:
            var draw=find_draw("Crossing bell",i)
            if draw<0: break
            set_position(draw,state_get(253),0,15+state_get(254))
            i+=1

@export("flint_read")
def read(key: Int32) abi("C") -> Float32:
    if key>=1000 and key<1512: return view_word(Int(key))
    if key>=350 and key<=353:
        var ball=load_prop(28,mill_ball())
        if key==350: return ball.center.x
        if key==351: return ball.center.y
        if key==352: return ball.center.z
        return state_get(30)
    if key>=330 and key<348:
        var offset=Int(key)-330
        var component=offset%3
        var fields: Array[Int,3] = [0,2,7]
        return state_get(ROCK_STATE+(offset//3)*8+fields[component])
    if key>=300 and key<316:
        var body=load_prop(0,parcel())
        return body.words()[Int(key)-300]
    return state_get(Int(key))

@export("flint_frame")
def frame(dt: Float32, time: Float32) abi("C"):
    var first = state_get(8)==0
    if first:
        var count=0
        while count<16:
            var draw=find_draw("Maroon",count)
            if draw<0: break
            state_set_int(32+count,draw)
            count+=1
        state_set_int(16,count)
        for i in range(BOULDERS):
            state_set_int(ROCK_DRAWS+i,find_draw("Trail boulders",i))
        _ = set_sun_shadow(0,3,6,23,.65)
        state_set(4,180)
        state_set(5,-1)
        state_set_int(9,find_draw("Creek wheel"))
        state_set(8,1)
    set_rotation(state_get_int(9),0,0,time*25)
    var walk=Walker(state_get(0),state_get(1),state_get(2),state_get(3),state_get(4),0)
    var restart = state_get(255)>0
    if restart:
        walk = Walker(0,0,0,0,180,0)
        state_set(255,0)
    var previous = Vec3(walk.x,walk.y,walk.z)
    var jump=key_down(32)
    var field = RockField()
    var use = key_down(69)
    var smash = key_down(70)
    var reset = key_down(82)
    if not first and not (state_get(19)>0 or (reset and state_get(22)==0)):
        for i in range(BOULDERS):
            var values = Array[Float32,8](fill=0)
            for k in range(8):
                values[k] = state_get(ROCK_STATE+i*8+k)
            field.bodies[i] = Rock.restore(values)
            if field.bodies[i].mode==BROKEN:
                for j in range(CHIPS):
                    var n = i*CHIPS+j
                    var data = Array[Float32,6](fill=0)
                    for k in range(6): data[k] = state_get(CHIP_STATE+6*n+k)
                    field.chips[n] = Chip.restore(data)
        field.action = Int(state_get(23))
        field.action_left = state_get(24)
    var body=load_prop(0,parcel())
    if restart:
        body.center=Vec3(-.82,max(Float32(.65),body.support_height()),-.70)
        body.carried=False
        body.broken=False
        body.velocity=Vec3()
        store_prop(1,empty_base())
    var old_center=body.center
    var ball=load_prop(28,mill_ball())
    var mill=state_get(30)
    if restart:
        ball=mill_ball()
        mill=0
        state_set(31,0)
        set_position(find_draw("Stream ripple"),0,-15,0)
    var was_broken=body.broken
    var base=load_prop(1,empty_base())
    var grip=load_prop(22,empty_base())
    var progress = state_get(252)
    var interact = state_get(17)>0 or (use and state_get(20)==0)
    var bell_x = state_get(253)
    var bell_z = 15+state_get(254)
    var consumed = interact and (progress>=1 or state_get(246)!=2) and use_crossing(progress,field,body,walk,bell_x,bell_z,state_get(246)>0)
    var release=interact and not consumed and mill==0 and near_release(walk)
    if release: consumed=True
    update_glade(field,body,walk,dt,
               state_get(10)+Float32(Int(key_down(68) or key_down(262))-Int(key_down(65) or key_down(263))),
               state_get(11)+Float32(Int(key_down(87) or key_down(265))-Int(key_down(83) or key_down(264))),
               (jump and state_get(6)==0) or state_get(13)>0,interact and not consumed,
               state_get(18)>0 or (smash and state_get(21)==0),base.center,base.half,grip.center,grip.broken)
    move_scene_props(field,body,walk,previous,dt)
    update_scan_chips(body,body.broken and not was_broken,dt)
    if state_get(246)!=2: weigh_pad(progress,field,body,state_get(246)>0)
    step_crossing(walk,previous,progress,dt)
    var mill_before=mill
    step_mill(mill,ball,walk,previous,release,dt)
    if mill!=mill_before or mill==.5 or first or restart:
        set_position(find_draw("Mill ball"),ball.center.x,ball.center.y,ball.center.z)
        set_rotation(find_draw("Mill ball"),(ball.center.z-14.5)*190,0,0)
        set_position(find_draw("Mill gate"),MILL_X,max(Float32(0),mill-1)*2.2,19.15)
    store_prop(28,ball)
    state_set(30,mill)
    var ripple=state_get(31)
    var mark=load_prop(29,empty_base())
    if hit_water(old_center,body.center,body.support_height()):
        ripple=.001
        mark.center=body.center
    for i in range(BOULDERS):
        if field.bodies[i].mode==4 and state_get(ROCK_STATE+i*8+7)!=4:
            ripple=.001
            mark.center=field.bodies[i].position
    if ripple>0:
        ripple+=min(Float32(.06),dt)
        if ripple>1.3: ripple=0
        var ring=find_draw("Stream ripple")
        set_position(ring,mark.center.x,Float32(.058) if ripple>0 else Float32(-15),mark.center.z)
        set_scale(ring,.12+ripple,1,.12+ripple)
        store_prop(29,mark)
    state_set(31,ripple)
    if first or restart or progress!=state_get(252):
        var t=min(Float32(1),progress)
        set_position(find_draw("Crossing plate"),-2,-t*.085,7)
        set_rotation(find_draw("Winch drum"),450*t,0,0)
        var cable=find_draw("Winch cable")
        for vertex in range(8):
            var point=cable_vertex(vertex,deck_angle(progress))
            _=set_vertex(cable,vertex,point.x,point.y,point.z)
        var i=0
        while True:
            var draw=find_draw("Crossing deck",i)
            if draw<0: break
            # Browser draw rotations are relative to the exported, raised deck.
            set_rotation(draw,deck_angle(progress)-deck_angle(0),0,0)
            i+=1
    state_set(252,progress)
    store_prop(0,body)
    state_set(29,Float32(Int(target_prop(field,body,walk))))
    state_set(14,Float32(nearest_placed(field,body,walk)))
    set_position(find_draw("Trail parcel"),body.center.x,body.center.y,body.center.z)
    state_set(13,0)
    state_set(6,Float32(Int(jump)))
    state_set(20,Float32(Int(use)))
    state_set(21,Float32(Int(smash)))
    state_set(22,Float32(Int(reset)))
    for k in range(17,20): state_set(k,0)
    state_set(23,Float32(field.action))
    state_set(24,field.action_left)
    state_set(25,Float32(field.held()))
    state_set(26,Float32(field.nearest(walk)))
    var broken = 0
    var flying = 0
    for i in range(BOULDERS):
        var rock = field.bodies[i]
        var values = rock.values()
        for k in range(8):
            state_set(ROCK_STATE+i*8+k,values[k])
        broken += Int(rock.mode==BROKEN)
        flying += Int(rock.mode==FLYING)
        var pos = rock.draw_position()
        var draw = state_get_int(ROCK_DRAWS+i)
        set_position(draw,pos.x,pos.y,pos.z)
        set_rotation(draw,0,rock.age*390 if rock.mode==FLYING else 0,0)
        for j in range(CHIPS):
            var n = i*CHIPS+j
            var fragment = field.chips[n]
            # Resting fragments keep their last draw transform until a contact wakes them.
            var base = CHIP_STATE+n*6
            if first or fragment.pos.x!=state_get(base) or fragment.pos.y!=state_get(base+1) or fragment.pos.z!=state_get(base+2):
                set_position(find_draw("Granite chips",n),fragment.pos.x,fragment.pos.y,fragment.pos.z)
            var data = fragment.values()
            for k in range(6): state_set(base+k,data[k])
    # Four small masks are exactly representable by the presentation float bridge.
    for group in range((TREES+15)//16):
        state_set(248+group,Float32(view_mask(group,walk.x,walk.z)))
    state_set(27,Float32(broken))
    state_set(28,Float32(flying))
    var hand_span=grip_pose(body) if body.carried else 1
    var pose_id=walk.clip+hand_span*8 if walk.clip==3 or walk.clip==6 else walk.clip
    var slope=slope_direction(walk.x,walk.z,walk.yaw) if walk.clip<=1 or walk.clip==7 else -1
    if slope>=0: pose_id=32+(4 if walk.clip==1 else 0)+slope
    if first or Int(state_get(247))!=pose_id:
        state_set(247,Float32(pose_id))
        var draw=state_get_int(32)
        var ok: Bool
        if slope>=0 and walk.clip==1:
            if slope==0: ok=crossfade_clip(draw,"Maroon_Slope_Walk_South",.07)
            elif slope==1: ok=crossfade_clip(draw,"Maroon_Slope_Walk_East",.07)
            elif slope==2: ok=crossfade_clip(draw,"Maroon_Slope_Walk_North",.07)
            else: ok=crossfade_clip(draw,"Maroon_Slope_Walk_West",.07)
        elif slope>=0:
            var blend=Float32(.02) if walk.clip==7 else Float32(.07)
            if slope==0: ok=crossfade_clip(draw,"Maroon_Slope_Idle_South",blend)
            elif slope==1: ok=crossfade_clip(draw,"Maroon_Slope_Idle_East",blend)
            elif slope==2: ok=crossfade_clip(draw,"Maroon_Slope_Idle_North",blend)
            else: ok=crossfade_clip(draw,"Maroon_Slope_Idle_West",blend)
        elif walk.clip==6:
            if hand_span==0: ok=crossfade_clip(draw,"Maroon_Carry_Walk_Narrow",.09)
            elif hand_span==2: ok=crossfade_clip(draw,"Maroon_Carry_Walk_Wide",.09)
            else: ok=crossfade_clip(draw,"Maroon_Carry_Walk_Medium",.09)
        elif walk.clip==5: ok=crossfade_clip(draw,"Maroon_Punch_1",.09,False)
        elif walk.clip==4: ok=crossfade_clip(draw,"Maroon_Throw",.09,False)
        elif walk.clip==3:
            if hand_span==0: ok=crossfade_clip(draw,"Maroon_Carry_Narrow",.09)
            elif hand_span==2: ok=crossfade_clip(draw,"Maroon_Carry_Wide",.09)
            else: ok=crossfade_clip(draw,"Maroon_Carry_Medium",.09)
        elif walk.clip==2: ok=crossfade_clip(draw,"Maroon_Jump",.12,False)
        elif walk.clip==1: ok=crossfade_clip(draw,"Maroon_Planted_Walk",.12)
        else: ok=crossfade_clip(draw,"Maroon_Idle",.12)
        state_set(7,Float32(Int(ok)))
    state_set(0,walk.x)
    state_set(1,walk.y)
    state_set(2,walk.z)
    state_set(3,walk.speed_y)
    state_set(4,walk.yaw)
    state_set(5,Float32(walk.clip))
    _ = set_clip_rate(state_get_int(32),playback_rate(walk,previous,dt))
    var visual_y=walk.y+(pivot_height(walk.yaw,slope) if walk.clip==7 else Float32(0))
    for i in range(state_get_int(16)):
        var draw=state_get_int(32+i)
        set_position(draw,walk.x,visual_y,walk.z)
        set_rotation(draw,0,walk.yaw-180,0)
