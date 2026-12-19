"""Fold a kinetic corolla from indexed sheets and move a light between them."""
from std.math import cos, max, min, sin, sqrt
from flint.core.detmath import det_pow
from flint.core.math import Vec3
from flint.sketch.browser import (
    key_down, pointer_down, set_color, set_controls, set_surface,
    state_get, state_get_int, state_set, state_set_int,
)
from flint.sketch.browser_camera import pointer_ray
from flint.sketch.browser_geometry import create_mesh, set_positions, set_triangle, set_uvs
from flint.sketch.browser_lights import add_point_light, set_point_light, set_sun_shadow
from flint.sketch.browser_pick import pick_pointer
from flint.sketch.browser_textures import create_texture, fill_texture_rect, set_albedo_texture

comptime TAU: Float32 = 6.28318530718
comptime ROWS = 7
comptime LIGHT_SLOT = 40
comptime OPEN_SLOT = 41
comptime INLAY_SLOT = 42
comptime LIGHT_X_SLOT = 43
comptime LIGHT_Z_SLOT = 44
comptime PETAL_HEIGHT: Float32 = 1.58
comptime BLOOM_RADIUS: Float32 = 2.50
comptime PETALS = 33
comptime INLAY_ROWS = ROWS-2
comptime PAINT_SLOT = 64
comptime TEXELS = 64


def cut_petal() -> Int:
    # Two strips meet along separate copies of the spine, forming a crisp fold.
    var draw = create_mesh(4*ROWS, 4*(ROWS-1))
    if draw < 0:
        return -1
    var uv = Array[Float32, 8*ROWS](fill=0)
    for half in range(2):
        for row in range(ROWS):
            for side in range(2):
                var j = 2*(half*2*ROWS + row*2 + side)
                uv[j] = Float32(half+side)*0.5
                uv[j+1] = Float32(row)/Float32(ROWS-1)
        for row in range(ROWS-1):
            var a = half*2*ROWS + row*2
            var triangle = (half*(ROWS-1)+row)*2
            _ = set_triangle(draw, triangle, a, a+1, a+2)
            _ = set_triangle(draw, triangle+1, a+1, a+3, a+2)
    _ = set_uvs(draw, 0, Span(uv))
    return draw


def cut_inlay() -> Int:
    # One indexed mesh carries a narrow brass strip along each petal's fold.
    var draw = create_mesh(PETALS*2*INLAY_ROWS, PETALS*2*(INLAY_ROWS-1))
    if draw >= 0:
        for petal in range(PETALS):
            for row in range(INLAY_ROWS-1):
                var a = (petal*INLAY_ROWS+row)*2
                var face = (petal*(INLAY_ROWS-1)+row)*2
                _ = set_triangle(draw, face, a, a+1, a+2)
                _ = set_triangle(draw, face+1, a+1, a+3, a+2)
        set_color(draw, 0.94, 0.51, 0.21)
        set_surface(draw, 0.34, 0.46)
    return draw


def fold(draw: Int, inlay: Int, petal: Int, ring: Int, theta: Float32, openness: Float32, time: Float32):
    var layer = Float32(ring)
    var spread = (2.04 - 0.45*layer)*(0.69 + 0.42*openness)
    var rise = (0.78 + 0.10*layer)*(1.11 - 0.80*openness)
    var breadth = (0.54 - 0.073*layer)*(0.89 + 0.15*openness)
    var flutter = sin(theta*3 + time*1.26)*0.045
    var positions = Array[Float32, 12*ROWS](fill=0)
    var ridge = Array[Float32, 6*INLAY_ROWS](fill=0)
    for row in range(ROWS):
        var u = Float32(row)/Float32(ROWS-1)
        var mid = sin(0.5*TAU*u)
        var width = breadth*(0.025 + mid*(0.41 + 1.55*u))
        var r = 0.23 + spread*u
        var y = 1.19 + 0.115*layer + rise*u + 0.24*mid + flutter*u*u
        var angle = theta + 0.30*u*u + 0.08*(1-openness)*u
        var cs = cos(angle)
        var sn = sin(angle)
        for half in range(2):
            for side in range(2):
                var across = Float32(half + side-1)
                var dx = across*width
                var lift = (1-abs(across))*mid*0.175 + across*0.081*mid
                var index = 3*(half*2*ROWS + row*2 + side)
                positions[index] = r*cs-dx*sn
                positions[index+1] = y+lift
                positions[index+2] = r*sn+dx*cs
        if inlay >= 0 and 0 < row < ROWS-1:
            var radius = 0.013*(1.28-u)
            var h = y + mid*0.175 + 0.004
            var index = (row-1)*6
            ridge[index] = r*cs+radius*sn
            ridge[index+1] = h
            ridge[index+2] = r*sn-radius*cs
            ridge[index+3] = r*cs-radius*sn
            ridge[index+4] = h
            ridge[index+5] = r*sn+radius*cs
    _ = set_positions(draw, 0, Span(positions))
    if inlay >= 0:
        _ = set_positions(inlay, petal*INLAY_ROWS*2, Span(ridge))


def enamel(ring: Int, i: Int) -> Vec3:
    var t = Float32(ring)*0.5
    var shade = 0.80 + 0.17*sin(4.4*Float32(i))
    return Vec3((0.61+0.37*t)*shade, (0.025+0.35*t*t)*shade, (0.14-0.11*t)*shade)


def srgb_byte(linear: Float32) -> UInt32:
    var encoded = det_pow(linear, Float32(1.0/2.4))
    return UInt32((1.055 * encoded - 0.055) * 255 + 0.5)


def gild():
    var hit = pick_pointer()
    if not hit or not hit.value().has_uv:
        return
    var surface = hit.value()
    var petal = 0
    for ring in range(3):
        for i in range(14-ring*3):
            if state_get_int(1+petal) == surface.draw:
                var texture = state_get_int(PAINT_SLOT+petal)
                if texture == 0:
                    var rgb = enamel(ring, i)
                    var base = UInt32(0xFF000000) | (srgb_byte(rgb.x)<<16) | (srgb_byte(rgb.y)<<8) | srgb_byte(rgb.z)
                    texture = create_texture(TEXELS, TEXELS, base)
                    if texture < 0:
                        return
                    _ = set_albedo_texture(surface.draw, texture)
                    set_color(surface.draw, 1, 1, 1)
                    state_set_int(PAINT_SLOT+petal, texture)
                var x = max(0, min(TEXELS-1, Int(surface.uv.x*TEXELS)))
                var y = max(0, min(TEXELS-1, Int(surface.uv.y*TEXELS)))
                for row in range(-2, 3):
                    var yy = y+row
                    if 0 <= yy < TEXELS:
                        var radius = 3-abs(row)
                        var left = max(0, x-radius)
                        _ = fill_texture_rect(texture, left, yy, min(TEXELS-1, x+radius)-left+1, 1, 0xFFFFD168)
                return
            petal += 1


@export("flint_frame")
def frame(dt: Float32, time: Float32) abi("C"):
    var initial = state_get(0) == 0
    var held = pointer_down()
    var wanted = Float32(0.35) + 0.13*sin(time*0.84)
    if held:
        wanted = 1
    var openness = wanted if initial else state_get(OPEN_SLOT)
    openness += (wanted-openness)*min(Float32(1), dt*4.0)
    state_set(OPEN_SLOT, openness)
    var inlay = state_get_int(INLAY_SLOT)
    if initial:
        _ = set_sun_shadow(0, 1, 0, 4.5, 0.52)
        set_controls("Hold to open the flower. Shift-drag to gild a petal")
        inlay = cut_inlay()
        state_set_int(INLAY_SLOT, inlay)
    var petal = 0
    for ring in range(3):
        var count = 14-ring*3
        for i in range(count):
            var angle = TAU*Float32(i)/Float32(count) + Float32(ring)*0.28
            var slot = 1+petal
            var draw = state_get_int(slot)
            if initial:
                draw = cut_petal()
                state_set_int(slot, draw)
                if draw >= 0:
                    var t = Float32(ring)*0.5
                    var rgb = enamel(ring, i)
                    set_color(draw, rgb.x, rgb.y, rgb.z)
                    set_surface(draw, 0.36 + t*0.09, 0.18)
            if draw >= 0:
                var breath = openness + 0.055*sin(time+angle*2)
                fold(draw, inlay, petal, ring, angle, breath, time)
            petal += 1
    if held and (key_down(340) or key_down(344)):
        gild()
    var x = 1.30*cos(time*0.68)
    var z = 1.30*sin(time*0.68)
    if held:
        # Keep the lamp still when the pointer leaves the canvas or points into the sky.
        x = state_get(LIGHT_X_SLOT)
        z = state_get(LIGHT_Z_SLOT)
        var ray = pointer_ray()
        if ray:
            var hit = ray.value().intersect_y(PETAL_HEIGHT)
            if hit:
                var point = hit.value()
                x = point.x
                z = point.z
                var r2 = x*x + z*z
                if r2 > BLOOM_RADIUS*BLOOM_RADIUS:
                    var clamp_to_rim = BLOOM_RADIUS/sqrt(r2)
                    x *= clamp_to_rim
                    z *= clamp_to_rim
    state_set(LIGHT_X_SLOT, x)
    state_set(LIGHT_Z_SLOT, z)
    var power = Float32(16) if held else Float32(4.8)
    var lamp = state_get_int(LIGHT_SLOT)
    if initial:
        lamp = add_point_light(x, 2.47, z, 1, 0.53, 0.23, power, 4)
        state_set_int(LIGHT_SLOT, lamp)
    elif lamp >= 0:
        _ = set_point_light(lamp, x, 2.47, z, 1, 0.53, 0.23, power, 4)
    state_set(0, 1)
