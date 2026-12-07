"""The sampler's wet-lab sequence and the bypass tender's reversible drive cycle."""
from std.math import atan2, cos, max, min, sin, sqrt
from flint.sketch.browser import find_draw, set_emission, set_position, set_rotation, set_scale, state_get_int, state_set_int
from hydro_job_layout import SAMPLE_X,WATER_Z,SOCKET_Z,RAIL_Y,BOTTLE_Y,VALVE_X,VALVE_Y,VALVE_Z,DRIVER_Z,DIAL_X,DIAL_Y,DIAL_Z

comptime CARRIAGE=90
comptime CABLE=91
comptime BOTTLE=92
comptime RING=93
comptime ASSAY=94
comptime SAMPLER_HEAD=95
comptime TOOL=96
comptime SCREW=97
comptime WHEEL=98
comptime NEEDLE=99
comptime TENDER_HEAD=100
comptime STATUS=101

comptime DRUM=102
comptime LEVEL=103
comptime DROPLETS=104
comptime WAKE=105
comptime PLUNGER=106
comptime S_GLASSES=107
comptime COLLET=108
comptime FAN=109
comptime STEM=110
comptime JET=111
comptime PLUME=112
comptime V_GLASSES=113
comptime REACTION=114

comptime GLASS=140
comptime JAW_L=141
comptime JAW_R=142
comptime SHOULDER=143
comptime FOREARM=144
comptime LOWER_GRIP=145
comptime UPPER_GRIP=146

def bind_hydro_jobs():
    state_set_int(CARRIAGE,find_draw("Sampler bridge carriage"))
    state_set_int(CABLE,find_draw("Sampler hoist line"))
    state_set_int(BOTTLE,find_draw("Sampler dipping bottle"))
    state_set_int(RING,find_draw("Sampler surface ripple"))
    state_set_int(ASSAY,find_draw("Sampler assay window"))
    state_set_int(SAMPLER_HEAD,find_draw("Sampler survey lens"))
    state_set_int(TOOL,find_draw("Bypass drive socket"))
    state_set_int(SCREW,find_draw("Bypass telescopic quill"))
    state_set_int(WHEEL,find_draw("Bypass handwheel"))
    state_set_int(NEEDLE,find_draw("Bypass pressure needle"))
    state_set_int(TENDER_HEAD,find_draw("Bypass inspection head"))
    state_set_int(STATUS,find_draw("Bypass torque indicator"))

    state_set_int(DRUM,find_draw("Sampler winding drum"))
    state_set_int(LEVEL,find_draw("Sampler liquid column"))
    state_set_int(DROPLETS,find_draw("Sampler drain droplets"))
    state_set_int(WAKE,find_draw("Sampler withdrawal wake"))
    state_set_int(PLUNGER,find_draw("Sampler assay plunger"))
    state_set_int(S_GLASSES,find_draw("Sampler stereo glass"))
    state_set_int(COLLET,find_draw("Bypass locking collar"))
    state_set_int(FAN,find_draw("Bypass motor impeller"))
    state_set_int(STEM,find_draw("Bypass rising valve stem"))
    state_set_int(JET,find_draw("Bypass discharge stream"))
    state_set_int(PLUME,find_draw("Bypass discharge splash"))
    state_set_int(V_GLASSES,find_draw("Bypass sight glass"))
    state_set_int(REACTION,find_draw("Bypass reaction linkage"))

    state_set_int(GLASS,find_draw("Sampler glass sleeve"))
    state_set_int(JAW_L,find_draw("Sampler port clamp"))
    state_set_int(JAW_R,find_draw("Sampler starboard clamp"))
    state_set_int(SHOULDER,find_draw("Bypass reaction shoulder"))
    state_set_int(FOREARM,find_draw("Bypass reaction forearm"))
    state_set_int(LOWER_GRIP,find_draw("Bypass lower grip"))
    state_set_int(UPPER_GRIP,find_draw("Bypass upper grip"))

def ramp(t:Float32,a:Float32,b:Float32)->Float32:
    var u=max(Float32(0),min(Float32(1),(t-a)/(b-a)))
    return u*u*(3-2*u)

def run_hydro_job(room:Int,cz:Float32,time:Float32):
    if room==2:
        var t=time-11*Float32(Int(time/11))
        # The bottle clears the tank lip before the crosshead traverses the beam.
        var dock=ramp(t,3.90,5.45)-ramp(t,9.35,10.90)
        var wet=ramp(t,.20,1.55)-ramp(t,2.40,3.76)
        var assay=ramp(t,5.49,6.95)-ramp(t,7.93,9.28)
        var z=cz+WATER_Z+(SOCKET_Z-WATER_Z)*dock
        var height=BOTTLE_Y-1.18*wet-1.62*assay
        # A short suspended load trails the trolley on pickup, then swings
        # through centre as the brake bites. Both cable endpoints stay pinned.
        var forward=ramp(t,3.90,4.37)-ramp(t,4.37,4.87)
        var brake=ramp(t,4.87,5.36)-ramp(t,5.36,5.66)
        var returning=ramp(t,9.35,9.83)-ramp(t,9.83,10.33)
        var stopping=ramp(t,10.33,10.78)-ramp(t,10.78,11)
        var tilt=.13*(forward-brake-returning+stopping)
        var length=RAIL_Y-height-.31
        var hook_z=z-length*sin(tilt)
        var hook_y=RAIL_Y-length*cos(tilt)
        var bottle_z=hook_z-.31*sin(tilt)
        var bottle_y=hook_y-.31*cos(tilt)
        set_position(state_get_int(DRUM),SAMPLE_X,RAIL_Y-.09,z-.097)
        set_rotation(state_get_int(DRUM),-(BOTTLE_Y-height)*573,0,0)
        set_position(state_get_int(CARRIAGE),SAMPLE_X,RAIL_Y,z)
        set_position(state_get_int(BOTTLE),SAMPLE_X,bottle_y,bottle_z)
        set_rotation(state_get_int(BOTTLE),tilt*57.2958,0,0)
        set_position(state_get_int(GLASS),SAMPLE_X,bottle_y,bottle_z)
        set_rotation(state_get_int(GLASS),tilt*57.2958,0,0)
        set_position(state_get_int(CABLE),SAMPLE_X,hook_y,hook_z)
        set_rotation(state_get_int(CABLE),tilt*57.2958,0,0)
        set_scale(state_get_int(CABLE),1,(RAIL_Y-height-.31)/(RAIL_Y-BOTTLE_Y-.31),1)
        # Each expanding ring starts under the dipping flask and sinks below
        # the opaque water surface before the next phase begins.
        var ring=ramp(t,1.10,2.66)
        var visible=ramp(t,1.05,1.22)-ramp(t,2.30,2.66)
        set_position(state_get_int(RING),SAMPLE_X,1.932+.033*visible,cz+WATER_Z)
        var radius=(.14+.66*ring)/.14
        set_scale(state_get_int(RING),radius,1,radius)
        var fill=ramp(t,1.42,2.27)-ramp(t,6.96,7.74)
        set_position(state_get_int(LEVEL),SAMPLE_X,bottle_y-.139*cos(tilt),bottle_z-.139*sin(tilt))
        set_rotation(state_get_int(LEVEL),tilt*57.2958,0,0)
        set_scale(state_get_int(LEVEL),1,.04+.96*fill,1)
        var spill=ramp(t,2.93,3.18)-ramp(t,3.70,3.89)
        var phase=(t-2.93)*3.8
        var fall=max(Float32(0),phase-Float32(Int(phase)))
        set_position(state_get_int(DROPLETS),SAMPLE_X,bottle_y-.252-(bottle_y-2.20)*fall*fall,bottle_z)
        var drop_size=.002+.998*spill
        set_scale(state_get_int(DROPLETS),drop_size,drop_size,drop_size)
        var wake=ramp(t,2.77,4.04)
        var crest=ramp(t,2.77,2.96)-ramp(t,3.76,4.04)
        set_position(state_get_int(WAKE),SAMPLE_X,1.928+.037*crest,cz+WATER_Z)
        set_scale(state_get_int(WAKE),.16+.69*wake,1,.16+.69*wake)
        var push=ramp(t,6.64,6.96)-ramp(t,7.88,8.29)
        set_position(state_get_int(PLUNGER),SAMPLE_X,1.106-.125*push,cz+SOCKET_Z)
        var grip=ramp(t,6.88,7.07)-ramp(t,7.77,7.94)
        set_rotation(state_get_int(JAW_L),0,0,20-24*grip)
        set_rotation(state_get_int(JAW_R),0,0,-20+24*grip)
        var reading=ramp(t,6.73,6.97)-ramp(t,8.06,8.31)
        set_emission(state_get_int(ASSAY),.12+.32*reading,.26+2.15*reading,.17+.50*reading)
        # Solve the head aim from the actual cartridge trajectory. On standby
        # the unit scans the aisle; during assay it follows the water line down.
        var watch=ramp(t,.0,.86)-ramp(t,9.67,10.99)
        var head_dz=bottle_z-(cz+SOCKET_Z-.21)
        var target_yaw=57.2958*atan2(Float32(.48),head_dz)
        var target_pitch=57.2958*atan2(1.78-bottle_y,sqrt(.48*.48+head_dz*head_dz))
        var pitch=-3+watch*(max(Float32(-37),min(Float32(35),target_pitch))+3)
        var yaw=322+(target_yaw-322)*watch
        set_rotation(state_get_int(SAMPLER_HEAD),pitch,yaw,0)
        set_rotation(state_get_int(S_GLASSES),pitch,yaw,0)
    elif room==3:
        var t=time-14*Float32(Int(time/14))
        var closing=t>=7
        var phase=t-7 if closing else t
        var seated=ramp(phase,.2,1.60)-ramp(phase,5.1,6.46)
        var drive=ramp(phase,1.72,4.92)
        var open=1-drive if closing else drive
        var z=cz+DRIVER_Z+(VALVE_Z+.104-DRIVER_Z)*seated
        set_position(state_get_int(TOOL),VALVE_X,VALVE_Y,z)
        set_rotation(state_get_int(TOOL),0,0,open*246)
        set_position(state_get_int(SCREW),VALVE_X,VALVE_Y,z+.10)
        set_scale(state_get_int(SCREW),1,1,(cz+.20-z)/(.20-DRIVER_Z))
        set_rotation(state_get_int(WHEEL),0,0,246*open)
        # Closed-form elbow position keeps the second hand braced on a fixed
        # casting throughout both wheel turns, even during a variable frame step.
        var reach=ramp(phase,.36,1.42)-ramp(phase,5.20,6.29)
        var wrist_y=1.193+.102*reach
        var wrist_z=-.017-.408*reach
        var dy=wrist_y-1.33
        var back=.42-wrist_z
        var distance=sqrt(dy*dy+back*back)
        var along=(.530*.530-.580*.580+distance*distance)/(2*distance)
        var normal=sqrt(max(Float32(0),.530*.530-along*along))
        var elbow_y=1.33+(along*dy+normal*back)/distance
        var elbow_z=.42-(along*back-normal*dy)/distance
        set_rotation(state_get_int(SHOULDER),57.2958*atan2(elbow_y-1.33,.42-elbow_z),0,0)
        set_position(state_get_int(FOREARM),VALVE_X-.325,elbow_y,cz+elbow_z)
        set_rotation(state_get_int(FOREARM),57.2958*atan2(wrist_y-elbow_y,elbow_z-wrist_z),0,0)
        set_position(state_get_int(LOWER_GRIP),VALVE_X-.325,wrist_y,cz+wrist_z)
        set_position(state_get_int(UPPER_GRIP),VALVE_X-.325,wrist_y,cz+wrist_z)
        var pinch=ramp(phase,1.39,1.67)-ramp(phase,4.98,5.21)
        set_rotation(state_get_int(LOWER_GRIP),-20+20*pinch,0,0)
        set_rotation(state_get_int(UPPER_GRIP),20-20*pinch,0,0)
        var lock=ramp(phase,1.40,1.70)-ramp(phase,4.94,5.18)
        set_position(state_get_int(COLLET),VALVE_X,VALVE_Y,z+.14-.094*lock)
        set_rotation(state_get_int(COLLET),0,0,246*open)
        var direction=Float32(-1 if closing else 1)
        var torque=ramp(phase,1.68,2.03)-ramp(phase,4.72,5.07)
        set_rotation(state_get_int(REACTION),0,0,direction*torque*8.2)
        set_rotation(state_get_int(FAN),0,0,open*246*7)
        set_position(state_get_int(STEM),VALVE_X,VALVE_Y+.165+.208*open,cz+VALVE_Z-.31)
        # The needle responds to line pressure after the valve moves. The
        # take-off's brief overshoot decays as the fluid column settles.
        var delayed=ramp(phase,1.97,5.21)
        var pressure=1-delayed if closing else delayed
        var settle=ramp(phase,4.73,5.22)-ramp(phase,5.22,5.76)
        set_rotation(state_get_int(NEEDLE),0,0,55-107*pressure-direction*4.5*settle)
        var busy=ramp(phase,.10,.93)-ramp(phase,5.56,6.64)
        var inspect=ramp(phase,2.49,3.29)
        var dx=.428+(DIAL_X-VALVE_X)*inspect
        var dz=VALVE_Z-.83+(DIAL_Z-VALVE_Z)*inspect
        var pitch=busy*57.2958*atan2(1.74-(VALVE_Y+(DIAL_Y-VALVE_Y)*inspect),sqrt(dx*dx+dz*dz))
        var yaw=320+(57.2958*atan2(dx,dz)-320)*busy
        set_rotation(state_get_int(TENDER_HEAD),pitch,yaw,0)
        set_rotation(state_get_int(V_GLASSES),pitch,yaw,0)
        # A falling water front takes time to reach the pool on startup.
        var width=.001+.999*pressure
        var length=.001+.999*ramp(pressure,.005,.18)
        set_scale(state_get_int(JET),width,length,width)
        var foam=ramp(pressure,.12,.64)
        var spread=foam*(1+.061*sin(t*7.4))
        set_scale(state_get_int(PLUME),.002+spread,.002+foam*(.87+.13*cos(t*9)),.002+spread)
        set_position(state_get_int(PLUME),VALVE_X+1.52,-1.665+.047*foam,cz+VALVE_Z-.31)
        set_emission(state_get_int(STATUS),.30+.38*lock+1.60*torque,.12+.46*lock+.24*torque,.038)
