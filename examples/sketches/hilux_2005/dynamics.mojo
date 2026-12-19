"""Longitudinal road-load and steering kinematics in SI units, in vehicle coordinates."""
from std.math import abs, cos, max, min, sin, sqrt
from flint.core.detmath import det_atan2

comptime PI: Float32 = 3.14159265359
comptime RAD: Float32 = PI/180
comptime WHEEL_R: Float32 = 0.369
comptime TRACK: Float32 = 1.540
comptime BASE: Float32 = 3.085
comptime FINAL_DRIVE: Float32 = 3.909


def ratio(gear: Int) -> Float32:
    var gears: Array[Float32,7] = [-4.220,0,4.313,2.330,1.436,1.000,0.838]
    return gears[max(0,min(6,gear+1))]


def diesel_torque(rpm: Float32) -> Float32:
    # Anchor the interpolated curve at the documented torque plateau and rated power.
    if rpm <= 1600:
        return 120 + 140*max(Float32(0),rpm-750)/850
    if rpm <= 2400:
        return 260
    if rpm <= 3600:
        return 260 - (rpm-2400)*0.05
    return max(Float32(0),200*(1-(rpm-3600)/750))


def turning_curvature(steer_deg: Float32) -> Float32:
    var a = steer_deg*RAD
    return sin(a)/(cos(a)*BASE)


def wheel_steer(steer_deg: Float32, x: Float32) -> Float32:
    var k = turning_curvature(steer_deg)
    # Positive input turns towards the driver's right (-X).
    return -det_atan2(BASE*k,1+x*k)/RAD


@fieldwise_init
struct RoadState(Copyable, Movable):
    var speed: Float32
    var rpm: Float32
    var distance: Float32
    var shaft: Float32
    var wheel: Float32

    def step(mut self, dt: Float32, ignition: Bool, throttle: Float32, brake: Float32,
             gear: Int, transfer: Int, payload: Float32, loose: Bool, torque_scale: Float32 = 1):
        var mass = 1865+payload
        var reduction = ratio(gear)*FINAL_DRIVE*(Float32(2.57) if transfer==2 else Float32(1))
        var wheel_rpm = self.speed*60/(2*PI*WHEEL_R)
        var coupled = max(Float32(0),wheel_rpm*reduction)
        var clutch = min(Float32(1),abs(self.speed)*0.55+throttle)
        var target: Float32 = 0
        if ignition:
            if gear == 0:
                target = 780+throttle*3420
            else:
                target = max(780+throttle*650*(1-min(Float32(1),coupled/1500)),coupled)
        self.rpm += (target-self.rpm)*min(Float32(1),dt*6)
        if not ignition and self.rpm < 1:
            self.rpm = 0
        var traction = (Float32(0.38) if loose else Float32(0.84))*mass*9.81
        var driven_load = Float32(0.47) + 0.15*payload/1085 if transfer == 0 else Float32(1)
        var drive = diesel_torque(self.rpm)*torque_scale*throttle*reduction*0.85*clutch/WHEEL_R if ignition else Float32(0)
        drive = max(-traction*driven_load,min(traction*driven_load,drive))
        var drag = 0.5*1.225*0.39*2.65*self.speed*abs(self.speed)
        var rolling = (Float32(0.028) if loose else Float32(0.016))*mass*9.81
        var engine_brake = Float32(0)
        if ignition and gear != 0 and coupled > 850:
            engine_brake = 19*abs(reduction)*(1-throttle)/WHEEL_R
        # Limit opposing forces at rest and through zero, including a standing brake.
        var prior = self.speed
        var unbraked = self.speed+(drive-drag)*dt/mass
        var loss = (rolling + brake*traction + engine_brake)*dt/mass
        self.speed = max(Float32(0),abs(unbraked)-loss)*(Float32(-1) if unbraked<0 else Float32(1))
        var travel = (prior+self.speed)*0.5*dt
        self.distance += abs(travel)
        self.wheel += travel/WHEEL_R/RAD
        self.shaft += self.rpm*6*dt
        from std.math import floor
        self.wheel -= 360*floor(self.wheel/360)
        self.shaft -= 720*floor(self.shaft/720)


def wrist(angle: Float32) -> Float32:
    var x = 0.0469*sin(angle*RAD)
    return 0.765+0.0469*cos(angle*RAD)+sqrt(Float32(0.151*0.151)-x*x)
