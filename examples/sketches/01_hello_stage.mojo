"""Phase 1 Exit Example: 50-line lit, atmospheric 3D courtyard via `flint.sketch`."""
from flint.core.math import Vec3
from flint.procedural.shapes import box, cylinder, sphere
from flint.sketch import Stage3D, StageMaterial


def _on_frame(mut stage: Stage3D, _dt: Float32):
    if stage.tweak_changed("look.mood"):
        stage.mood(stage.tweak_option("look.mood"))
        _ = stage.tweak_set("sun.azimuth", stage.sun_azimuth())
        _ = stage.tweak_set("sun.elevation", stage.sun_elevation())
        _ = stage.tweak_changed("sun.azimuth")
        _ = stage.tweak_changed("sun.elevation")
        return
    if stage.tweak_changed("sun.azimuth") or stage.tweak_changed("sun.elevation"):
        stage.sun_direction(stage.tweak_get("sun.azimuth"), stage.tweak_get("sun.elevation"))


def main():
    var stage = Stage3D("Flint Sketch 01 - Golden Courtyard", mood="golden_hour")
    var stone = StageMaterial.pbr(Vec3(0.55, 0.50, 0.44), roughness=0.78, metallic=0.0)
    var bronze = StageMaterial.pbr(Vec3(0.84, 0.62, 0.30), roughness=0.26, metallic=0.88)
    var glass = StageMaterial.glass(Vec3(0.75, 0.94, 1.0), roughness=0.04, ior=1.5, opacity=0.10)
    var glow = StageMaterial.emissive(Vec3(1.0, 0.55, 0.18), intensity=6.0)
    var root = stage.group("courtyard")
    _ = stage.add(box(9.0, 0.36, 9.0, bevel=0.05), stone, pos=Vec3(0.0, -0.35, 0.0), parent=root)
    _ = stage.add(box(2.8, 0.70, 2.8, bevel=0.06), stone, pos=Vec3(0.0, 0.18, 0.0), parent=root)
    _ = stage.add(cylinder(0.52, 0.65, 0.9, segs=24), bronze, pos=Vec3(0.0, 0.98, 0.0), parent=root)
    _ = stage.add(sphere(0.72, segs=32), glass, pos=Vec3(0.0, 2.15, 0.0), parent=root)
    _ = stage.add(sphere(0.24, segs=24), glow, pos=Vec3(0.0, 2.15, 0.0), parent=root)
    var coords: List[Float32] = [-3.0, 3.0]
    for sx in coords:
        for sz in coords:
            _ = stage.add(cylinder(0.20, 0.26, 2.6, segs=24), stone, pos=Vec3(sx, 1.13, sz), parent=root)
    stage.water_plane(y=-0.12, wave_scale=0.35)
    stage.sun(azimuth_deg=38.0, elevation_deg=22.0)
    _ = stage.point_light(Vec3(0.0, 2.4, 0.0), Vec3(1.0, 0.55, 0.20), intensity=14.0, radius=10.0)
    _ = stage.spot_light(Vec3(-4.2, 4.8, 4.0), Vec3(0.0, 1.5, 0.0), Vec3(0.45, 0.68, 1.0), intensity=18.0, radius=16.0)
    _ = stage.particles("sparks", pos=Vec3(0.0, 2.15, 0.0), rate=24.0)
    _ = stage.tweak_choice("look.mood", ["golden_hour", "overcast_studio", "neon_rain", "moonlit_fog", "stylized_meadow", "void_gallery"], 0)
    _ = stage.tweak_number("sun.azimuth", 38.0, 0.0, 360.0, 1.0)
    _ = stage.tweak_number("sun.elevation", 22.0, 2.0, 85.0, 0.5)
    stage.on_frame(_on_frame)
    stage.frame_all()
    stage.run()
