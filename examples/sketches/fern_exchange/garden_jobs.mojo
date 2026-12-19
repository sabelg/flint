"""Garden irrigation sweep and the test sequence on the junction's three winding taps."""
from std.math import floor, max, min, sqrt
from flint.core.detmath import det_atan2, det_cos, det_sin
from flint.sketch.browser import find_draw, set_emission, set_position, set_rotation, set_scale, state_get_int, state_set_int

comptime NOZZLE=115
comptime WATER=116
comptime OPTICS=117
comptime CRANK=118
comptime CARRIAGE=119
comptime PROBE=120
comptime NEEDLE=121
comptime PILOT=122

comptime LOOKOUT=123
comptime LIDS=124
comptime ROD=125
comptime PISTON=126
comptime PRESSURE=127
comptime BEADS=128
comptime SPLASH=129
comptime READER=130
comptime GUARD=131
comptime SPRING=132
comptime BALANCE=133
comptime SHEAVE=134
comptime BEACON=135
comptime LIFT_CABLE=136
comptime BALANCE_CABLE=137

def bind_garden_jobs():
    state_set_int(NOZZLE,find_draw("Irrigator spray turret"))
    state_set_int(WATER,find_draw("Irrigator water fan"))
    state_set_int(OPTICS,find_draw("Irrigator rangefinder"))
    state_set_int(CRANK,find_draw("Irrigator pump flywheel"))
    state_set_int(CARRIAGE,find_draw("Tester indexing carriage"))
    state_set_int(PROBE,find_draw("Tester contact probe"))
    state_set_int(NEEDLE,find_draw("Tester galvanometer needle"))
    state_set_int(PILOT,find_draw("Tester contact pilot"))
    state_set_int(LOOKOUT,find_draw("Irrigator lookout"))
    state_set_int(LIDS,find_draw("Irrigator shade lids"))
    state_set_int(ROD,find_draw("Irrigator connecting rod"))
    state_set_int(PISTON,find_draw("Irrigator crosshead"))
    state_set_int(PRESSURE,find_draw("Irrigator pressure needle"))
    state_set_int(BEADS,find_draw("Irrigator spray beads"))
    state_set_int(SPLASH,find_draw("Irrigator bed splash"))
    state_set_int(READER,find_draw("Tester reading optics"))
    state_set_int(GUARD,find_draw("Tester porcelain guard"))
    state_set_int(SPRING,find_draw("Tester return spring"))
    state_set_int(BALANCE,find_draw("Tester counterweight"))
    state_set_int(SHEAVE,find_draw("Tester crown sheave"))
    state_set_int(BEACON,find_draw("Tester index beacon"))
    state_set_int(LIFT_CABLE,find_draw("Tester lift cable"))
    state_set_int(BALANCE_CABLE,find_draw("Tester balance cable"))

def fract(x:Float32)->Float32:
    return x-floor(x)

def eased(a:Float32)->Float32:
    var t=min(Float32(1),max(Float32(0),a))
    return t*t*(3-2*t)

def run_garden_job(room:Int,cz:Float32,time:Float32):
    if room==4:
        # A geared sweep pauses at each end while the bearings take up load.
        var wave=det_sin(time*.84)
        var yaw=14*wave*(1.48-.48*wave*wave)
        var crank_angle=time*132-4.5*det_sin(time*2.30383)
        var radians=crank_angle*.01745329
        var sn=det_sin(radians)
        var cs=det_cos(radians)
        var head_yaw=-18-26*det_sin(time*.84+.48)
        var aim=head_yaw*.01745329
        var blink=fract(time*.29)
        var lid=.131-.095*eased((blink-.87)/.05)*(1-eased((blink-.925)/.067))
        var tx:Float32=-4.62
        var tz=cz-3.22
        set_rotation(state_get_int(NOZZLE),0,yaw,0)
        set_rotation(state_get_int(OPTICS),0,yaw,0)
        set_rotation(state_get_int(WATER),0,yaw,0)
        set_rotation(state_get_int(CRANK),crank_angle,0,0)
        set_rotation(state_get_int(LOOKOUT),0,head_yaw,0)
        set_rotation(state_get_int(LIDS),0,head_yaw,0)
        set_position(state_get_int(LIDS),tx+.186*det_sin(aim),1.39+lid,tz+.51+.186*det_cos(aim))
        var advance=sqrt(.27*.27-.09*.09*cs*cs)
        set_position(state_get_int(ROD),tx-.609,.77+.09*cs,tz+.18+.09*sn)
        set_rotation(state_get_int(ROD),det_atan2(.09*cs,advance)*57.29578,0,0)
        set_position(state_get_int(PISTON),tx-.609,.77,tz+.18+.09*sn+advance)
        set_rotation(state_get_int(PRESSURE),0,0,62+21*cs+2*det_sin(radians*2))
        var theta=(18+yaw)*.01745329
        var packet=fract(time*1.55)
        var z=-.827-3.13*packet
        set_position(state_get_int(BEADS),tx+z*det_sin(theta),1.733+1.39*packet-2.74*packet*packet,tz-.13+z*det_cos(theta))
        set_rotation(state_get_int(BEADS),0,18+yaw,0)
        set_scale(state_get_int(BEADS),.3+1.5*packet,1,1)
        # The white crown spreads and collapses as the bead train strikes the soil.
        var impact=fract(time*1.55+.012)
        var fan_z:Float32=-3.957
        set_position(state_get_int(SPLASH),tx+fan_z*det_sin(theta),.365,tz-.13+fan_z*det_cos(theta))
        set_scale(state_get_int(SPLASH),.58+impact*1.08,.16+1.32*(1-impact)*(1-impact),.58+impact*1.08)
        set_emission(state_get_int(WATER),.18+.08*cs,.27+.11*cs,.24+.10*cs)
    elif room==6:
        # Four strokes climb the bank and return via the middle tap. Index only
        # after the probe has cleared the previous contact and its porcelain skirt.
        var t=time*.40
        var tick=floor(t)
        var h=t-tick
        var slot=Int(tick)%4
        var level=min(slot,4-slot)
        var next=(slot+1)%4
        var rise=Float32(level)+Float32(min(next,4-next)-level)*eased((h-.72)/.28)
        var y=.38+1.03+.36*rise
        # Fast traverse changes to a slow pressure stroke at the guard stop.
        var approach=.78*eased(h/.13)+.22*eased((h-.13)/.13)
        var seat=approach*(1-eased((h-.56)/.16))
        var test=eased((h-.26)/.12)*(1-eased((h-.53)/.08))
        var lift_z=cz+1.77-.34
        set_position(state_get_int(CARRIAGE),4.94,y,lift_z)
        set_position(state_get_int(PROBE),4.94,y,lift_z-.317-.341*seat)
        var squeeze=eased((seat-.78)/.22)
        var guard_z=lift_z-.629-.341*min(seat,Float32(.78))
        set_position(state_get_int(GUARD),4.94,y,guard_z)
        set_position(state_get_int(SPRING),4.94,y,guard_z+.020)
        set_scale(state_get_int(SPRING),1,1,1-.51*squeeze)
        var damp=eased((h-.27)/.06)*(1-eased((h-.34)/.13))*det_sin((h-.27)*49)
        set_rotation(state_get_int(NEEDLE),0,0,-test*(108+Float32(level)*11)-11*damp)
        set_position(state_get_int(BALANCE),4.47,.38+1.775-.36*rise,cz+1.77-.224)
        set_rotation(state_get_int(SHEAVE),177.824*rise,0,0)
        set_scale(state_get_int(LIFT_CABLE),1,(.988-.36*rise)/.988,1)
        set_scale(state_get_int(BALANCE_CABLE),1,(.153+.36*rise)/.153,1)
        # During contact the lenses turn from the bus onto the local meter.
        set_rotation(state_get_int(READER),3+8*rise+12*test,-32-32*test,4*damp)
        var indexing=eased((h-.66)/.06)*(1-eased((h-.96)/.04))
        set_emission(state_get_int(BEACON),.23+2*indexing,.10+.9*indexing,.03+.12*indexing)
        set_position(state_get_int(PILOT),4.68,.38+1.03+.36*Float32(level),cz+1.77-1.406)
        set_emission(state_get_int(PILOT),.10+.48*test,.18+2*test,.11+.68*test)
