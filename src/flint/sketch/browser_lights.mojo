"""Point lights for freestanding browser sketches. Positions and radii use world units.

Light handles follow capture order in the initial scene. Adding a light appends
a stable handle in this separate light index space. Existing spot lights keep
their native cone and cannot be edited with the point-light setter.
"""
from std.ffi import external_call


def set_sun_shadow(x: Float32, y: Float32, z: Float32, half_extent: Float32, strength: Float32 = 1) -> Bool:
    """Fit a directional shadow map around a world-space center. Zero strength disables it."""
    return external_call["flint_set_sun_shadow", Int32](x, y, z, half_extent, strength) != 0


def set_spot_radiance(light: Int, r: Float32, g: Float32, b: Float32, intensity: Float32) -> Bool:
    """Set the linear color and power of a captured spotlight. Zero power switches it off."""
    return external_call["flint_set_spot_radiance", Int32](Int32(light), r, g, b, intensity) != 0


def set_spot_pose(light: Int, x: Float32, y: Float32, z: Float32,
                  target_x: Float32, target_y: Float32, target_z: Float32) -> Bool:
    """Move and aim a captured spotlight, preserving its color, cone and range."""
    return external_call["flint_set_spot_pose",Int32](Int32(light),x,y,z,target_x,target_y,target_z) != 0


def set_spot_shadow(light: Int, strength: Float32 = 1) -> Bool:
    """Select one captured spot light for perspective shadows. Zero disables the map."""
    return external_call["flint_set_spot_shadow",Int32](Int32(light),strength) != 0


def add_point_light(
    x: Float32, y: Float32, z: Float32,
    r: Float32, g: Float32, b: Float32,
    intensity: Float32 = 10, radius: Float32 = 8,
) -> Int:
    """Return a new light handle, or -1 for invalid inputs or exhausted capacity."""
    return Int(external_call["flint_add_point_light", Int32](x, y, z, r, g, b, intensity, radius))


def set_point_light(
    light: Int,
    x: Float32, y: Float32, z: Float32,
    r: Float32, g: Float32, b: Float32,
    intensity: Float32 = 10, radius: Float32 = 8,
) -> Bool:
    """Replace position, linear RGB, intensity and radius. Zero intensity extinguishes a light."""
    return external_call["flint_set_point_light", Int32](Int32(light), x, y, z, r, g, b, intensity, radius) != 0


def remove_point_light(light: Int) -> Bool:
    """Release a runtime-created light. Other lights retain their handles."""
    return external_call["flint_remove_point_light", Int32](Int32(light)) != 0
