"""Shared native and freestanding WebAssembly locomotion, in metres and seconds."""
from std.math import sqrt
from flint.core.detmath import det_atan2 as atan2, det_sin, det_cos
from flint.core.math import Vec3

# Raised timber path to the mill overlook. The planks climb 0.16 m per metre.
def on_platform(x: Float32, z: Float32) -> Bool:
    return abs(x-6.4)<=1.36 and z>=14 and z<=22.57

def platform_normal(x: Float32, z: Float32) -> Vec3:
    if on_platform(x,z) and z<20:
        return Vec3(0,1,-.16).normalized()
    return Vec3(0,1,0)

def platform_height(x: Float32, z: Float32) -> Float32:
    if not on_platform(x,z): return 0
    return min(Float32(6),z-14)*.16

def slope_direction(x: Float32, z: Float32, yaw: Float32) -> Int:
    if not on_platform(x,z) or z<=14 or z>=20: return -1
    # Hero-local downhill grade for cardinal headings. Select the closest sampled pose.
    return (Int((yaw+405)/90))%4

def planted_offset(yaw: Float32) -> Vec3:
    # The baked left ankle is at (+.51, .265, -.19) in the rig's 0.68-scale frame.
    var theta=(yaw-180)*.01745329252
    var c=det_cos(theta)
    var s=det_sin(theta)
    return Vec3((.51*c-.19*s)*.68,0,(-.51*s-.19*c)*.68)

def pivot_height(yaw: Float32, slope: Int) -> Float32:
    if slope<0: return 0
    # Cardinal foot poses contain the surveyed plank grade. Correct their
    # height between samples so the pivot ankle stays on that same board.
    return .16*(planted_offset(yaw).z-planted_offset(Float32(slope*90)).z)

@fieldwise_init
struct Walker(Copyable, Movable):
    var x: Float32
    var y: Float32
    var z: Float32
    var speed_y: Float32
    var yaw: Float32
    var clip: Int

    def step(mut self, dt: Float32, dx: Float32, dz: Float32, jump: Bool, supported: Bool = False):
        var t = min(Float32(.06), max(Float32(0), dt))
        var floor=platform_height(self.x,self.z)
        var old_x=self.x
        var old_z=self.z
        self.y-=floor
        var length = sqrt(dx*dx + dz*dz)
        var pivot=False
        if length > .10:
            var speed = 4.8*t/max(Float32(1),length)
            self.x = max(Float32(-17),min(Float32(17),self.x+dx*speed))
            self.z = max(Float32(-3),min(Float32(22),self.z+dz*speed))
            var desired = atan2(dx,dz)*Float32(57.29578)
            var turn = desired-self.yaw
            if turn>180: turn-=360
            if turn < -180: turn+=360
            if abs(turn)>4 and slope_direction(old_x,old_z,self.yaw)>=0 and abs(self.y)<.002 and not jump:
                var foot=planted_offset(self.yaw)
                var step=max(-720*t,min(720*t,turn))
                var heading=self.yaw+step
                if heading>180: heading-=360
                if heading < -180: heading+=360
                var offset=foot-planted_offset(heading)
                if slope_direction(old_x+offset.x,old_z+offset.z,heading)>=0:
                    self.x=old_x+offset.x
                    self.z=old_z+offset.z
                    desired=heading
                    pivot=True
            self.yaw = desired
        var next_floor=platform_height(self.x,self.z)
        if next_floor-floor>self.y+.16:
            self.x=old_x
            self.z=old_z
            next_floor=floor
        if floor-next_floor>.16: self.y+=floor-next_floor
        if (self.y <= .001 or supported) and jump:
            self.speed_y = 6.2
        self.y += self.speed_y*t - 9*t*t
        self.speed_y -= 18*t
        if self.y <= 0:
            self.y = 0
            self.speed_y = 0
        self.clip = 2 if self.y > .001 else (1 if length > .10 else 0)
        if pivot: self.clip=7
        self.y+=next_floor

def playback_rate(walk: Walker, previous: Vec3, dt: Float32) -> Float32:
    # Every walking take is planted for 4.8 metres/second. Use displacement
    # after collision and barrier resolution, including partial stick input.
    if walk.clip!=1 and walk.clip!=6: return 1
    if dt<=0: return 0
    return min(Float32(1),Vec3(walk.x-previous.x,0,walk.z-previous.z).length()/(4.8*dt))
