"""Three Rivers, a Flint village-building sketch. Every mesh is authored in Mojo."""
from flint.assets.mesh_builder import MeshBuilder
from flint.core.math import Vec3
from flint.procedural.textures import mat_pbr
from flint.render.material_graph import MAT_FLAG_ALPHA_MASKED, MAT_FLAG_DOUBLE_SIDED, MAT_FLAG_ALPHA_BLEND
from flint.sketch import Stage3D
from scenery import MATERIALS, evening_sky, highlands
from craft import CREAM, GOLD, RED, STONE, TIMBER, beam, block, weathered, house, palisade, pebble, roof
from workers import add_workers
from valley import boar, commons, landscape, woodland, valley_floor, planting

def main() raises:
    var stage=Stage3D("Three Rivers",width=1280,height=800,mood="overcast_studio")
    stage.set_background(Vec3(.68,.78,.72))
    evening_sky(stage)
    highlands(stage)
    if not stage.set_environment_map(MATERIALS+"river-light.hdr"):
        raise Error("Unable to load river sky lighting")
    stage.set_environment_intensity(.73)
    stage.set_exposure(1.1)
    stage.sun(azimuth_deg=-62,elevation_deg=28,color=Vec3(1,.86,.70),intensity=2.5)
    stage.water_plane(y=-.255,absorption=Vec3(1.45,.65,.54),wave_scale=.87,foam=.035,
                      bounds_min_xz=(Float32(-25.9),Float32(.1)),bounds_max_xz=(Float32(25.9),Float32(13.1)))
    var paint=mat_pbr(Vec3(1,1,1),roughness=.92)
    var finish=mat_pbr(Vec3(1,1,1),roughness=.82,albedo_tex=stage.load_texture(MATERIALS+"joinery.jpg"),normal_tex=stage.load_texture(MATERIALS+"joinery-normal.jpg"))
    for kind in range(3):
        var ground=MeshBuilder()
        valley_floor(ground,kind)
        var soil=mat_pbr(Vec3(1,1,1),roughness=.94,albedo_tex=stage.load_texture(String(MATERIALS)+"ground-"+String(kind)+".jpg"))
        _=stage.add(ground^.finish(),soil,pos=Vec3(0,-130*Float32(kind),0),name="Valley floor")
        var trees=MeshBuilder(alpha_mode=1,double_sided=True)
        woodland(trees,kind)
        var leaves=mat_pbr(Vec3(1,1,1),roughness=.95,albedo_tex=stage.load_texture(String(MATERIALS)+"woods-"+String(kind)+".png"))
        leaves.asset.alpha_cutoff=.29
        leaves.asset.flags |= MAT_FLAG_ALPHA_MASKED | MAT_FLAG_DOUBLE_SIDED
        _=stage.add(trees^.finish(),leaves,pos=Vec3(0,-130*Float32(kind),0),cast_shadows=False,name="Woodland")
        var land=MeshBuilder()
        landscape(land,kind)
        _=stage.add(weathered(land),finish,pos=Vec3(0,-130*Float32(kind),0),name="Valley")
        var village=MeshBuilder()
        house(village,-1.5,-4.22,kind,True)
        house(village,-5.25,-3.18,kind)
        house(village,2.34,-3.51,kind)
        _=stage.add(weathered(village),finish,pos=Vec3(0,-130*Float32(kind),0),name="Village")
        var cottage=MeshBuilder()
        house(cottage,0,0,kind)
        var home=weathered(cottage)
        var store=MeshBuilder()
        block(store,0,.5,0,1.8,.95,1.25,TIMBER)
        roof(store,0,1.1,0,1.25,.94,.59,kind)
        for i in range(3):
            block(store,Float32(i)*.45-.5,.23,.83,.42,.45,.42,GOLD)
        var barn=weathered(store)
        for _ in range(4):
            _=stage.add(home,finish,pos=Vec3(0,-130,0),name="Cottage")
            _=stage.add(barn,finish,pos=Vec3(0,-130,0),name="Granary")
    var square=MeshBuilder()
    commons(square)
    _=stage.add(weathered(square),finish,name="Village commons")
    var wall=MeshBuilder()
    palisade(wall)
    _=stage.add(weathered(wall),finish,pos=Vec3(0,-130,0),name="Town wall")
    for i in range(3):
        var plant=MeshBuilder()
        planting(plant,i)
        _=stage.add(plant^.finish(),paint,pos=Vec3(Float32(i)*1.4-.75,.24,1.65),name="Field")
    var animal=MeshBuilder()
    boar(animal)
    _=stage.add(animal^.finish(),paint,pos=Vec3(8.9,0,.4),name="Boar")
    var resident_x=Float32(-3.2)
    for resident in ["cook","carpenter","gardener"]:
        var human=stage.load_model(String("examples/sketches/three_rivers/people/")+resident+".glb")
        if human<0 or not stage.play_clip(human,"Idle"):
            raise Error("Unable to load animated village resident: "+resident)
        _=stage.set_name(human,"Villager")
        stage.set_pos(human,Vec3(resident_x,.04,-1.1))
        resident_x+=3.2
    add_workers(stage)
    var flame=MeshBuilder()
    for i in range(3):
        flame.add_cylinder(Vec3(Float32(i)*.13-.12,0,0),Vec3(Float32(i)*.1-.14,.40+Float32(i%2)*.18,.06),.135,.01,segments=6,color=GOLD if i==1 else 0xffee703e)
    _=stage.add(flame^.finish(),paint,pos=Vec3(-5.7,.25,1.71),name="Fire")
    var bobber=MeshBuilder()
    pebble(bobber,Vec3(0,.08,0),Vec3(.10,.13,.10),RED)
    _=stage.add(bobber^.finish(),paint,pos=Vec3(0,-130,0),name="Fishing float")
    var smoke=MeshBuilder(alpha_mode=2,double_sided=True)
    var n=Vec3(0,0,1)
    var k=smoke.add_vertex(Vec3(-.5,0,0),n,0,1)
    _=smoke.add_vertex(Vec3(.5,0,0),n,1,1)
    _=smoke.add_vertex(Vec3(.5,1,0),n,1,0)
    _=smoke.add_vertex(Vec3(-.5,1,0),n,0,0)
    smoke.add_quad(k,k+1,k+2,k+3)
    var vapor=mat_pbr(Vec3(.92,.92,.89),roughness=1,albedo_tex=stage.load_texture(MATERIALS+"woodsmoke.png"),opacity=.25)
    vapor.asset.alpha_cutoff=0
    vapor.asset.flags |= MAT_FLAG_ALPHA_BLEND | MAT_FLAG_DOUBLE_SIDED
    var puff=smoke^.finish()
    for _ in range(6):
        _=stage.add(puff,vapor,pos=Vec3(0,-130,0),cast_shadows=False,name="Woodsmoke")
    var survey=MeshBuilder()
    for side in range(2):
        for j in range(2):
            var x=Float32(2*side-1)*1.28
            var z=Float32(2*j-1)*1.12
            block(survey,x,.083,z,.11,.17,.11,CREAM)
            beam(survey,Vec3(x,.14,z),Vec3(x*.72,.14,z),.034,GOLD)
            beam(survey,Vec3(x,.14,z),Vec3(x,.14,z*.7),.034,GOLD)
    _=stage.add(survey^.finish(),paint,pos=Vec3(0,-130,0),name="Survey stakes")
    stage.set_camera(Vec3(6.3,8.05,19.7),Vec3(0,1.05,-1.1),fov_deg=39)
    stage.run()
