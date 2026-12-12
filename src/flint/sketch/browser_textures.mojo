"""Editable RGBA8 albedo maps for an offline browser sketch.

Colors use native TexCanvas's 0xAARRGGBB convention. RGB uses sRGB and alpha
is linear. Texel (0, 0) is at UV (0, 0). Changes appear at the end of the
frame. A region must fit entirely within the texture.
"""
from std.ffi import external_call


def create_texture(width: Int, height: Int, argb: UInt32 = 0xFFFFFFFF) -> Int:
    """Create a solid albedo texture. Returns a positive handle or -1."""
    return Int(external_call["flint_create_texture", Int32](Int32(width), Int32(height), argb))


def clone_albedo_texture(draw: Int) -> Int:
    """Copy and attach the draw's current albedo. Other draws retain their original."""
    return Int(external_call["flint_clone_albedo_texture", Int32](Int32(draw)))


def set_albedo_texture(draw: Int, texture: Int) -> Bool:
    """Bind a paintable texture, or pass zero for the default white map."""
    return external_call["flint_set_albedo_texture", Int32](Int32(draw), Int32(texture)) != 0


def texture_width(texture: Int) -> Int:
    """Return the width in texels, or zero for a missing texture."""
    return Int(external_call["flint_texture_extent", Int32](Int32(texture), Int32(0)))


def texture_height(texture: Int) -> Int:
    """Return the height in texels, or zero for a missing texture."""
    return Int(external_call["flint_texture_extent", Int32](Int32(texture), Int32(1)))


def fill_texture_rect(texture: Int, x: Int, y: Int, width: Int, height: Int, argb: UInt32) -> Bool:
    """Set a solid rectangle. Invalid coordinates and stale handles return False."""
    return external_call["flint_fill_texture_rect", Int32](
        Int32(texture), Int32(x), Int32(y), Int32(width), Int32(height), argb
    ) != 0


def set_texture_pixel(texture: Int, x: Int, y: Int, argb: UInt32) -> Bool:
    """Replace one texel."""
    return fill_texture_rect(texture, x, y, 1, 1, argb)


def write_texture_region(
    texture: Int, x: Int, y: Int, width: Int, height: Int, pixels: Span[UInt32, _],
) -> Bool:
    """Copy a row-major patch of exactly width * height packed ARGB pixels."""
    return external_call["flint_write_texture_region", Int32](
        Int32(texture), Int32(x), Int32(y), Int32(width), Int32(height),
        pixels.unsafe_ptr(), Int32(len(pixels)),
    ) != 0


def remove_texture(texture: Int) -> Bool:
    """Release a paintable texture and restore white on draws bound to it."""
    return external_call["flint_remove_texture", Int32](Int32(texture)) != 0
