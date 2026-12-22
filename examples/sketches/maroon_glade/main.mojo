"""Maroon's Glade. One Blender rig and one movement controller for both targets."""
from std.math import cos, sin
from flint.assets.mesh_builder import MeshBuilder
from flint.core.math import Vec3
from flint.procedural.textures import mat_pbr
from flint.sketch import Stage3D
from forest import TREES, tree_base, tree_scale, view_mask
from crossing import deck_angle, step_crossing, use_crossing, weigh_pad
from motion import Walker, slope_direction, pivot_height, playback_rate
from mill import MILL_X, mill_ball, step_mill, near_release, hit_water
from mill_art import make_mill, move_winch
from debris import Chip
from props import parcel, update_glade, grip_pose
from rocks import RockField, Rock, BOULDERS, CHIPS, FLYING, BROKEN, radius, chip_radius

comptime SCENERY = "examples/art_gallery/deepsong-assets/"

def move(mut stage: Stage3D, dt: Float32):
    var wheel_angle=(stage.state_get("wheel_angle")+min(dt,Float32(.12))*25)%360
    stage.state_set("wheel_angle",wheel_angle)
    stage.set_rot(stage.find("Creek wheel"),Vec3(0,0,wheel_angle))
    var root = stage.find("Maroon")
    var at = stage.position(root)
    at.y-=stage.state_get("pivot_height")
    var walk = Walker(at.x, at.y, at.z, stage.state_get("lift"), stage.state_get("yaw",180), 0)
    var jump = stage.key_down(32)
    var field = RockField()
    var use = stage.key_down(69)
    var smash = stage.key_down(70)
    var reset = stage.key_down(82)
    if stage.state_get("rocks_ready") and not (reset and not stage.state_get("reset_down")):
        for i in range(BOULDERS):
            var prefix = "granite"+String(i)+"/"
            var values = Array[Float32,8](fill=0)
            for k in range(8):
                values[k] = stage.state_get(prefix+String(k))
            field.bodies[i] = Rock.restore(values)
            if field.bodies[i].mode==BROKEN:
                for j in range(CHIPS):
                    var key = prefix+"fragment"+String(j)+"/"
                    var data = Array[Float32,6](fill=0)
                    for k in range(6): data[k] = stage.state_get(key+String(k))
                    field.chips[i*CHIPS+j] = Chip.restore(data)
        field.action = Int(stage.state_get("rock_action"))
        field.action_left = stage.state_get("rock_timer")
    var body = stage.load_prop(0, parcel())
    var old_center=body.center
    var progress = stage.state_get("crossing")
    var old_progress=progress
    var mill=stage.state_get("mill")
    var ball=stage.load_prop(28,mill_ball())
    var interact = use and not stage.state_get("use_down")
    var consumed = interact and use_crossing(progress,field,body,walk,0,15)
    var release=interact and not consumed and mill==0 and near_release(walk)
    if release: consumed=True
    update_glade(field,body,walk,dt,Float32(Int(stage.key_down(68))-Int(stage.key_down(65))),
                 Float32(Int(stage.key_down(87))-Int(stage.key_down(83))),
                 jump and stage.state_get("held")==0,interact and not consumed,smash and not stage.state_get("smash_down"))
    weigh_pad(progress,field,body,False)
    step_crossing(walk,at,progress,dt)
    step_mill(mill,ball,walk,at,release,dt)
    stage.store_prop(28,ball)
    stage.state_set("mill",mill)
    stage.set_pos(stage.find("Mill ball"),ball.center)
    stage.set_rot(stage.find("Mill ball"),Vec3((ball.center.z-14.5)*190,0,0))
    stage.set_pos(stage.find("Mill gate"),Vec3(MILL_X,max(Float32(0),mill-1)*2.2,19.15))
    var ripple=stage.state_get("wake")
    if hit_water(old_center,body.center,body.support_height()):
        ripple=.001
        stage.state_set("wake_x",body.center.x)
        stage.state_set("wake_z",body.center.z)
    for i in range(BOULDERS):
        if field.bodies[i].mode==4 and stage.state_get("granite"+String(i)+"/7")!=4:
            ripple=.001
            stage.state_set("wake_x",field.bodies[i].position.x)
            stage.state_set("wake_z",field.bodies[i].position.z)
    if ripple>0:
        ripple+=min(Float32(.06),dt)
        if ripple>1.3: ripple=0
        var ring=stage.find("Stream ripple")
        stage.set_pos(ring,Vec3(stage.state_get("wake_x"),Float32(.058) if ripple>0 else Float32(-15),stage.state_get("wake_z")))
        stage.set_scale(ring,Vec3(.12+ripple,1,.12+ripple))
    stage.state_set("wake",ripple)
    if progress!=old_progress: move_winch(stage,progress)
    stage.state_set("crossing",progress)
    stage.set_rot(stage.find("Crossing deck"),Vec3(deck_angle(progress),0,0))
    stage.store_prop(0, body)
    stage.set_pos(stage.find("Trail parcel"),body.center)
    stage.state_set("rocks_ready",1)
    stage.state_set("rock_action",Float32(field.action))
    stage.state_set("rock_timer",field.action_left)
    stage.state_set("use_down",Float32(Int(use)))
    stage.state_set("smash_down",Float32(Int(smash)))
    stage.state_set("reset_down",Float32(Int(reset)))
    for i in range(BOULDERS):
        var rock = field.bodies[i]
        var prefix = "granite"+String(i)+"/"
        var values = rock.values()
        for k in range(8):
            stage.state_set(prefix+String(k),values[k])
        var model = Int(stage.state_get(prefix+"model"))
        stage.set_pos(model,rock.draw_position())
        stage.set_rot(model,Vec3(0,rock.age*390 if rock.mode==FLYING else 0,0))
        for j in range(CHIPS):
            var chip = Int(stage.state_get(prefix+"chip"+String(j)))
            var fragment = field.chips[i*CHIPS+j]
            stage.set_pos(chip,fragment.pos)
            if rock.mode==BROKEN:
                var key = prefix+"fragment"+String(j)+"/"
                var data = fragment.values()
                for k in range(6): stage.state_set(key+String(k),data[k])
    stage.state_set("held",Float32(Int(jump)))
    stage.state_set("lift",walk.speed_y)
    stage.state_set("yaw",walk.yaw)
    var previous = Int(stage.state_get("clip",-1))
    var grip=grip_pose(body) if body.carried else 1
    var pose_id=walk.clip+grip*8 if walk.clip==3 or walk.clip==6 else walk.clip
    var slope=slope_direction(walk.x,walk.z,walk.yaw) if walk.clip<=1 or walk.clip==7 else -1
    if slope>=0: pose_id=32+(4 if walk.clip==1 else 0)+slope
    if previous != pose_id:
        var name = "Maroon_Jump" if walk.clip==2 else ("Maroon_Planted_Walk" if walk.clip==1 else "Maroon_Idle")
        if walk.clip==3: name = "Maroon_Carry"
        if walk.clip==4: name = "Maroon_Throw"
        if walk.clip==6: name = "Maroon_Carry_Walk"
        if walk.clip==5: name = "Maroon_Punch_1"
        if slope>=0:
            name="Maroon_Slope_Walk_" if walk.clip==1 else "Maroon_Slope_Idle_"
            name += "South" if slope==0 else ("East" if slope==1 else ("North" if slope==2 else "West"))
        if walk.clip==3 or walk.clip==6:
            name += "_Narrow" if grip==0 else ("_Wide" if grip==2 else "_Medium")
        _ = stage.crossfade_clip(root,name,Float32(.02) if walk.clip==7 else Float32(.09),loop=walk.clip==7 or walk.clip==0 or walk.clip==1 or walk.clip==3 or walk.clip==6)
        stage.state_set("clip",Float32(pose_id))
    _ = stage.set_clip_rate(root,playback_rate(walk,at,dt))
    var ankle_adjust=pivot_height(walk.yaw,slope) if walk.clip==7 else Float32(0)
    stage.state_set("pivot_height",ankle_adjust)
    stage.set_pos(root,Vec3(walk.x,walk.y+ankle_adjust,walk.z))
    stage.set_rot(root,Vec3(0,walk.yaw,0))
    for group in range((TREES+15)//16):
        var key = "view_mask"+String(group)
        var mask = view_mask(group,walk.x,walk.z)
        var changed = mask ^ Int(stage.state_get(key))
        if changed:
            for bit in range(min(16,TREES-group*16)):
                if changed & (1<<bit):
                    var tree = stage.find("Glade tree "+String(group*16+bit))
                    _ = stage.set_visible(tree,(mask & (1<<bit))==0)
            stage.state_set(key,Float32(mask))
    var rise=walk.y*.62
    var offset=max(Float32(0),1-max(Float32(0),walk.z)/8)
    if walk.z>=12 and stage.key_down(86):
        var side=Float32(-2.7) if walk.x<0 else Float32(2.7)
        stage.set_camera(Vec3(side,3.15,23.6),Vec3(0,2.73,15),fov_deg=43)
    else:
        stage.set_camera(Vec3(walk.x-2.8*offset,2.20+rise+.45*offset,walk.z-6.5-1.20*offset),
                         Vec3(walk.x-1.6*offset,1.28+rise+.23*offset,walk.z+.5),fov_deg=43)

def glade(mut stage: Stage3D):
    var earth = MeshBuilder()
    var up=Vec3(0,1,0)
    for j in range(65):
        var z=Float32(j-12)
        for i in range(65):
            var x=Float32(i-32)
            var moss=.5+.22*sin(x*.63+z*.22)+.18*cos(z*.67-x*.35)
            var path=max(Float32(0),1-abs(x-1.7*sin(z*.22))/3.3)
            var r=UInt32(70+36*moss+59*path)
            var g=UInt32(101+48*moss+7*path)
            var b=UInt32(54+22*moss+15*path)
            _=earth.add_vertex(Vec3(x,0,z),up,0,0,0xff000000+r*65536+g*256+b)
    for j in range(64):
        for i in range(64):
            var k=j*65+i
            earth.add_quad(k,k+65,k+66,k+1)
    _=stage.add(earth^.finish(),mat_pbr(Vec3(1,1,1),roughness=1),name="Aspen meadow")
    # Layered ridgelines give the walkable clearing a distant horizon.
    for layer in range(3):
        var ridge=MeshBuilder()
        for i in range(45):
            var x=Float32(i-22)*3
            var h=6+3*sin(x*.13+Float32(layer))+2*cos(x*.25)+Float32(layer)*3
            var z=Float32(32+layer*9)+3*sin(x*.38)
            _=ridge.add_vertex(Vec3(x,-1,z),Vec3(0,.6,-.8),0,0)
            _=ridge.add_vertex(Vec3(x,h,z+4),Vec3(0,.6,-.8),0,1)
            if i>0:
                var k=i*2
                ridge.add_quad(k-2,k-1,k+1,k)
        var shade=Float32(layer)*.08
        _=stage.add(ridge^.finish(),mat_pbr(Vec3(.13+shade,.23+shade,.22+shade)),name="Ridge")
    for i in range(TREES):
        var tree="Aspen_Gold" if i%5<3 else "Fir_Subalpine"
        var root=stage.load_model(SCENERY+tree+".glb")
        _ = stage.set_name(root,"Glade tree "+String(i))
        var sz=tree_scale(i)
        stage.set_scale(root,Vec3(sz,sz,sz))
        stage.set_pos(root,tree_base(i))
        stage.set_rot(root,Vec3(0,Float32(i*53),0))
    for i in range(95):
        var z=Float32(i*31%263)*.12-4
        var x=Float32(i*79%221)*.14-15
        if abs(x-1.7*sin(z*.22))<2 or (z>7.7 and z<12.3): continue
        var prop=stage.load_model(SCENERY+"Grass_Tuft.glb")
        var s=.55+.1*Float32(i%5)
        stage.set_scale(prop,Vec3(s,s,s))
        stage.set_pos(prop,Vec3(x,-.02,z))
        stage.set_rot(prop,Vec3(0,Float32(i*43),0))

    var crate = MeshBuilder()
    for plank in range(4):
        crate.add_beveled_box(Vec3(0,-.279+Float32(plank)*.186,0),Vec3(.45,.09,.37),
                              bevel=.012,color=UInt32(0xff986039 if plank%2 else 0xffb47c48))
    for side in range(2):
        for band in range(2):
            crate.add_beveled_box(Vec3(Float32(side*2-1)*.36,0,Float32(band*2-1)*.38),
                                  Vec3(.054,.38,.02),bevel=.006,color=0xff624434)
    _=stage.add(crate^.finish(),mat_pbr(Vec3(1,1,1),roughness=.8),pos=parcel().center,name="Trail parcel")
    var scan_chips = stage.group("Scan chips")
    for i in range(4):
        var piece=stage.load_model(SCENERY+"Boulder_Granite.glb",parent=scan_chips)
        stage.set_scale(piece,Vec3(.12,.09,.13))
        stage.set_rot(piece,Vec3(0,Float32(i*71),0))
        stage.set_pos(piece,Vec3(0,-14,0))
    var boulders = stage.group("Trail boulders")
    var chips = stage.group("Granite chips")
    for i in range(BOULDERS):
        var prefix = "granite"+String(i)+"/"
        var model = stage.load_model(SCENERY+"Boulder_Granite.glb",parent=boulders)
        stage.state_set(prefix+"model",Float32(model))
        var r = radius(i)
        stage.set_scale(model,Vec3(r,r,r))
        for j in range(CHIPS):
            var chip = stage.load_model(SCENERY+"Boulder_Granite.glb",parent=chips)
            var size = chip_radius(i,j)
            stage.set_scale(chip,Vec3(size*1.17,size*.73,size))
            stage.set_rot(chip,Vec3(0,Float32(59*j+31*i),0))
            stage.state_set(prefix+"chip"+String(j),Float32(chip))

def main() raises:
    var stage = Stage3D("Maroon’s Glade",mood="golden_hour")
    stage.set_background(Vec3(.55,.74,.77))
    stage.set_exposure(2.3)
    stage.set_environment_intensity(3.0)
    stage.sun(azimuth_deg=-145,elevation_deg=42,color=Vec3(1,.94,.84),intensity=3.4)
    glade(stage)
    make_mill(stage)
    comptime CROSSING = "examples/sketches/maroon_glade/crossing/"
    var stream = stage.load_model(CROSSING+"stream.glb")
    var winch = stage.load_model(CROSSING+"winch.glb")
    var deck = stage.load_model(CROSSING+"deck.glb")
    var bell = stage.load_model(CROSSING+"route-belfry.glb")
    if min(min(stream,winch),min(deck,bell)) < 0: raise Error("Bell Crossing scenery is required")
    _ = stage.set_name(deck,"Crossing deck")
    _ = stage.set_name(bell,"Crossing bell")
    stage.set_pos(stream,Vec3(0,0,10))
    stage.set_pos(winch,Vec3(-2,0,7))
    stage.set_pos(deck,Vec3(0,0,8))
    # Capture the rest pose so the browser can rotate around the authored hinge.
    stage.set_pos(bell,Vec3(0,0,15))
    var hero=stage.load_model(CROSSING+"maroon-contacts.glb")
    if hero<0 or not stage.play_clip(hero,"Maroon_Idle"):
        raise Error("Maroon's rig and idle clip are required")
    _=stage.set_name(hero,"Maroon")
    stage.set_scale(hero,Vec3(.68,.68,.68))
    stage.set_camera_controls(False)
    stage.on_frame(move)
    stage.run()
