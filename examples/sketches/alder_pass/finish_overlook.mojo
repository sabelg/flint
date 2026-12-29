"""Depth-tested mist, chimney plumes and display grade for the Alder Pass overlook."""
from std.math import abs, cos, exp, floor, max, min, sin, sqrt, tan
from std.sys import argv
from build_scene import rgb
from flint.assets.json import parse_json
from flint.assets.glb_native import load_native_glb
from flint.assets.image import decode_png, write_png
from flint.assets.model import NativeModel
from flint.core.math import Vec3
from flint.render.unrender_fit import fit_aerial_extinction
from flint.procedural import fbm
from flint.platform.os import read_bytes
from flint.studio.timeline_panel import TimelinePanelState

@fieldwise_init
struct Camera(Copyable, Movable):
    var eye: Vec3
    var forward: Vec3
    var right: Vec3
    var up: Vec3
    var focal: Float32
    var width: Int
    var height: Int

    def project(self, p: Vec3) -> Vec3:
        var d=p-self.eye
        var z=d.dot(self.forward)
        var k=self.focal/max(Float32(.01),z)
        return Vec3(Float32(self.width)*.5+k*d.dot(self.right),Float32(self.height)*.5-k*d.dot(self.up),z)

def sat(v: Float32) -> Float32:
    return max(Float32(0),min(Float32(1),v))

def visibility_pass(model: NativeModel, cam: Camera, solo: String, moss: List[UInt8],
                    mut mask: List[Float32]) -> List[Float32]:
    var depth=List[Float32](length=cam.width*cam.height,fill=600)
    for node in model.nodes:
        if node.mesh<0 or node.name.startswith("Broken morning") or node.name.startswith("Smoke "): continue
        ref m=model.meshes[node.mesh]
        var show=(solo=="ridge" and node.name=="McDonald valley ridges and glacial cirques") or (
            solo=="canopy" and node.name=="Montane spruce belt")
        var outcrop=solo=="moss" and node.name.startswith("Trailhead left") and len(moss)==m.vertex_count()
        var points=List[Vec3](capacity=m.vertex_count())
        for v in range(m.vertex_count()):
            var p=Vec3(m.positions[v*3]*node.scale.x,m.positions[v*3+1]*node.scale.y,m.positions[v*3+2]*node.scale.z)
            points.append(cam.project(node.translation+node.rotation.rotate(p)))
        var masked=m.alpha_mode==1 and m.texture>=0 and len(m.texcoords)>=m.vertex_count()*2
        for it in range(0,len(m.indices)-2,3):
            var ia=m.indices[it]
            var ib=m.indices[it+1]
            var ic=m.indices[it+2]
            var a=points[ia]
            var b=points[ib]
            var c=points[ic]
            if min(a.z,min(b.z,c.z))<.25: continue
            var det=(b.y-c.y)*(a.x-c.x)+(c.x-b.x)*(a.y-c.y)
            if abs(det)<.00001: continue
            var left=max(0,Int(floor(min(a.x,min(b.x,c.x)))))
            var right=min(cam.width-1,Int(max(a.x,max(b.x,c.x))))
            var top=max(0,Int(floor(min(a.y,min(b.y,c.y)))))
            var bottom=min(cam.height-1,Int(max(a.y,max(b.y,c.y))))
            for y in range(top,bottom+1):
                var row=y*cam.width
                for x in range(left,right+1):
                    var dx=Float32(x)+.5-c.x
                    var dy=Float32(y)+.5-c.y
                    var u=((b.y-c.y)*dx+(c.x-b.x)*dy)/det
                    var v=((c.y-a.y)*dx+(a.x-c.x)*dy)/det
                    var w=1-u-v
                    if min(u,min(v,w))<0: continue
                    var z=1/(u/a.z+v/b.z+w/c.z)
                    if depth[row+x]<=z: continue
                    if masked:
                        ref tex=model.textures[m.texture]
                        var tu=z*(u*m.texcoords[ia*2]/a.z+v*m.texcoords[ib*2]/b.z+w*m.texcoords[ic*2]/c.z)
                        var tv=z*(u*m.texcoords[ia*2+1]/a.z+v*m.texcoords[ib*2+1]/b.z+w*m.texcoords[ic*2+1]/c.z)
                        var xx=Int(sat(tu)*Float32(tex.width-1))
                        var yy=Int(sat(tv)*Float32(tex.height-1))
                        if (tex.pixels[yy*tex.width+xx]>>24)<100: continue
                    depth[row+x]=z
                    if len(mask)>0:
                        if outcrop:
                            mask[row+x]=z*(u*Float32(moss[ia])/a.z+v*Float32(moss[ib])/b.z+w*Float32(moss[ic])/c.z)/255
                        else:
                            mask[row+x]=1 if show else Float32(0)
    return depth^

def depth_pass(model: NativeModel,cam: Camera) -> List[Float32]:
    var unused=List[Float32]()
    return visibility_pass(model,cam,"",List[UInt8](),unused)

def puff(cam: Camera, depth: List[Float32],mut density: List[Float32], center: Vec3, size: Vec3, strength: Float32, phase: Float32):
    var p=cam.project(center)
    if p.z<=.5: return
    var scale=cam.focal/p.z
    var rx=max(Float32(.65),scale*size.x)
    var ry=max(Float32(.70),scale*size.y)
    var left=max(0,Int(p.x-rx*2.3))
    var right=min(cam.width-1,Int(p.x+rx*2.3))
    var top=max(0,Int(p.y-ry*2.3))
    var bottom=min(cam.height-1,Int(p.y+ry*2.3))
    for y in range(top,bottom+1):
        for x in range(left,right+1):
            var idx=y*cam.width+x
            var front=sat(.5+.35*(depth[idx]-p.z)/size.z)
            if front<=0: continue
            var nx=(Float32(x)+.5-p.x)/rx
            var ny=(Float32(y)+.5-p.y)/ry
            var soft=exp(-1.4*(nx*nx+ny*ny))
            var curl=.78+.14*sin(4.7*nx+2.7*ny+phase)+.08*sin(7*ny-3*nx-phase)
            density[idx]+=strength*soft*curl*front

def drift_bank(cam: Camera, depth: List[Float32], mut density: List[Float32],
              anchor: Vec3, extent: Vec3, time: Float32, seed: Int, strength: Float32, pooled: Bool = False):
    # Integrate only the segment inside the pocket, stopping at the nearest opaque surface.
    var phase=Float32(seed)*2.41
    var wind=.53+.17*sin(phase)
    var center=anchor+Vec3(wind*(time-4.5),1.15+.85*cos(phase),.18*time)
    var size=Vec3(extent.x*(1.18+.20*cos(phase)),extent.y*(1.78+.40*sin(phase)),extent.z*1.75)
    var p=cam.project(center)
    if p.z<=size.z: return
    var scale=cam.focal/(p.z-size.z)
    var rx=scale*(size.x+size.z)
    var ry=scale*(size.y+size.z)
    var origin=Vec3((cam.eye.x-center.x)/size.x,(cam.eye.y-center.y)/size.y,(cam.eye.z-center.z)/size.z)
    var c=origin.dot(origin)-1
    for y in range(max(0,Int(p.y-ry)),min(cam.height,Int(p.y+ry)+1)):
        var v=(Float32(cam.height)*.5-Float32(y)-.5)/cam.focal
        for x in range(max(0,Int(p.x-rx)),min(cam.width,Int(p.x+rx)+1)):
            var u=(Float32(x)+.5-Float32(cam.width)*.5)/cam.focal
            var ray=cam.forward+cam.right*u+cam.up*v
            var d=Vec3(ray.x/size.x,ray.y/size.y,ray.z/size.z)
            var a=d.dot(d)
            var b=d.dot(origin)
            var disc=b*b-a*c
            if disc<=0: continue
            var root=sqrt(disc)
            var begin=max(Float32(0),(-b-root)/a)
            var end=min(depth[y*cam.width+x],(-b+root)/a)
            if end<=begin: continue
            var step=(end-begin)/8
            var integral=Float32(0)
            for j in range(8):
                var dist=begin+(Float32(j)+.5)*step
                var local=origin+d*dist
                var point=cam.eye+ray*dist
                var tick=time*(wind+.13*local.y)
                var nx=(point.x-tick)*.19
                var ny=point.y*.27
                var nz=(point.z-time*.15)*.17
                var eddy=fbm(nx*.54,nz*.64,octaves=2,seed=seed)
                var vapor=fbm(nx+.82*eddy,ny+.55*eddy,nz,octaves=3,seed=seed+41)
                var lobe=sat(.40+1.02*vapor+.58*eddy-.18*local.y)
                var edge=sat(1-local.dot(local))
                if pooled:
                    # A continuous layer of cool air with wisps moving through its upper edge.
                    integral+=(.32+.68*lobe)*edge*(.86-.14*local.y)
                else:
                    integral+=lobe*(.42+.58*lobe)*edge*edge
            density[y*cam.width+x]+=integral*step*strength

def air(model: NativeModel,cam: Camera,depth: List[Float32],time: Float32,cinematic: Bool,sunbreak: Bool,morning: Bool,natural: Bool, mist_delta: Float32 = 0, inversion_only: Bool = False) -> List[Float32]:
    var opacity=List[Float32](length=cam.width*cam.height,fill=0)
    for i in range(len(model.nodes)):
        ref node=model.nodes[i]
        if node.name.startswith("Valley inversion "):
            drift_bank(cam,depth,opacity,node.translation+Vec3(0,mist_delta,0),node.scale,time,i,.039,True)
        elif inversion_only: continue
        elif node.name.startswith("Mist pocket "):
            if sunbreak:
                var center=node.translation
                # The high scree face holds little moisture. The spruce floor retains it.
                var canopy=sat((center.x+27)/18)
                var strength=.044+.139*canopy
                if morning:
                    var hollow=Vec3(center.x,center.y+.3,center.z-2.4)
                    if natural:
                        var low_bank=sat((-center.z-60)/27)*sat((33-abs(center.x))/20)
                        hollow.y-=2.5*low_bank
                    var size=Vec3(node.scale.x*.73,node.scale.y*1.18,node.scale.z)
                    var near_roofs=center.z> -76 and center.x<8
                    drift_bank(cam,depth,opacity,hollow,size,time,i,strength*Float32(.52 if near_roofs else .79))
                else:
                    drift_bank(cam,depth,opacity,center,node.scale,time,i,strength)
                if center.z> -60 and center.x>10:
                    var lee=center+Vec3(-2.5,3.2,18.0)
                    if morning:
                        # Wisps rise at two different depths behind the front line of trunks.
                        drift_bank(cam,depth,opacity,lee+Vec3(-1,.9,-6.2),Vec3(3.8,3.8,4.0),time,i+127,.17)
                        drift_bank(cam,depth,opacity,lee+Vec3(5.8,-.8,-12.4),Vec3(4.7,2.5,5.1),time,i+93,.19)
                    else:
                        drift_bank(cam,depth,opacity,lee,Vec3(node.scale.x*.92,3.7,5.8),time,i+127,.235)
                if center.z< -90:
                    var slope=center+Vec3(2.5,8.6,-5.8)
                    if natural: slope.y-=3.8*sat((31-abs(slope.x))/18)
                    drift_bank(cam,depth,opacity,slope,Vec3(node.scale.x*1.17,3.5,5.8),time,i+201,.15)
                continue
            var phase=Float32(i)*.91
            for wisp in range(3):
                var drift=sin(time*.16+phase)+Float32(wisp-1)*node.scale.x*.66
                var center=node.translation+Vec3(drift,.42*cos(phase+drift*.25),Float32(wisp)*.42)
                puff(cam,depth,opacity,center,node.scale,.16,phase+time*.17+Float32(wisp))
        elif node.name.startswith("Smoke "):
            # Each puff rises from the same chimney mouth, spreads and fades before wraparound.
            for j in range(24):
                var cycle=Float32(j)/24+time*.146+Float32(i)*.041
                var t=cycle-floor(cycle)
                var bend=.32*sin(12*t-time*.77+Float32(i))+.11*sin(19*t+time)
                var p=node.translation+Vec3((2.8*t+bend)*t,5.9*t,.31*t*sin(time*.41+t*7))
                if cinematic:
                    p=p+Vec3(.95*t*t,.35*t,.2*t*sin(3*t+time*.37))
                var radius=.070+1.05*t
                var alpha=.31*sat(t*20+.08)*(1-t)*(1-t*.68)
                if cinematic: alpha*=.61
                puff(cam,depth,opacity,p,Vec3(radius,radius*1.3,radius),alpha,Float32(i)+time*.4+t*7)
    if inversion_only:
        for i in range(len(opacity)): opacity[i]=1-exp(-opacity[i])
        return opacity^
    var beta=Float32(.089)
    if natural:
        # 12th-to-88th percentile linear-luminance contrast, median of three matched frames.
        # The two ranges are estimates in the original survey, before set-depth compression.
        beta=1000*fit_aerial_extinction(2200,.11572933,8000,.08335259).extinction_beta
    for i in range(len(opacity)):
        var d=depth[i]
        var haze=Float32(.25 if cinematic else .33)*sat((d-54)/121)
        if cinematic and d<550:
            # Reconstruct the viewing distance of the compressed survey in the open pass.
            var p=world_point(cam,i%cam.width,i//cam.width,d)
            var survey_depth=17.6-p.z
            var bearing=p.x/max(Float32(1),survey_depth)
            var pass_window=exp(-bearing*bearing/.096)
            var kilometers=1.05*exp(3.627*sat((survey_depth-91)/65))
            var extinction=(1-exp(-kilometers*beta))*pass_window
            if natural:
                # Treetops project above the ground inversion, where extinction falls with height.
                var belt=exp(-((survey_depth-117)*(survey_depth-117))/196-bearing*bearing/.135)
                var high=sat((p.y-8)/11)
                haze*=1-.57*belt*high
                extinction*=1-.48*belt*high
            haze=1-(1-haze)*(1-.82*extinction)
        if d>550: haze=.22
        opacity[i]=1-(1-haze)*exp(-opacity[i])
    return opacity^

def world_point(cam: Camera,x: Int,y: Int,z: Float32) -> Vec3:
    var u=(Float32(x)+.5-Float32(cam.width)*.5)/cam.focal
    var v=(Float32(cam.height)*.5-Float32(y)-.5)/cam.focal
    return cam.eye+(cam.forward+cam.right*u+cam.up*v)*z

def sunlight(cam: Camera,depth: List[Float32],light: Camera,shadow: List[Float32], cinematic: Bool, time: Float32, sunbreak: Bool, woodland: Bool, morning: Bool, natural: Bool) -> List[Float32]:
    var values=List[Float32](capacity=len(depth))
    for y in range(cam.height):
        for x in range(cam.width):
            var idx=y*cam.width+x
            var z=depth[idx]
            if z>550:
                values.append(1.09)
                continue
            var p=world_point(cam,x,y,z)
            var q=light.project(p)
            var lit=Float32(1)
            var sx=Int(q.x)
            var sy=Int(q.y)
            if sx>3 and sy>3 and sx<light.width-4 and sy<light.height-4:
                var hits=Float32(0)
                for j in range(-1,2):
                    for i in range(-1,2):
                        if q.z<shadow[(sy+j*2)*light.width+sx+i*2]+.47: hits+=1
                lit=hits/9
            if woodland and sx>8 and sy>8 and sx<light.width-9 and sy<light.height-9:
                # The finite sun disc gives close twigs a shorter penumbra than high boughs.
                var blockers=Float32(0)
                var separation=Float32(0)
                for j in range(-1,2):
                    for i in range(-1,2):
                        var gap=q.z-shadow[(sy+j*2)*light.width+sx+i*2]
                        if gap>.33:
                            blockers+=1
                            separation+=gap
                if blockers>0:
                    var radius=min(4,max(1,Int(.6+.31*separation/blockers)))
                    var transmitted=Float32(0)
                    for j in range(-2,3):
                        for i in range(-2,3):
                            if q.z<shadow[(sy+j*radius)*light.width+sx+i*radius]+.33: transmitted+=1
                    lit=transmitted/25
            var facing=Float32(.58)
            if x+1<cam.width and y+1<cam.height:
                var zx=depth[idx+1]
                var zy=depth[idx+cam.width]
                if abs(z-zx)<z*.075 and abs(z-zy)<z*.075:
                    var normal=(world_point(cam,x+1,y,zx)-p).cross(world_point(cam,x,y+1,zy)-p).normalized()
                    if normal.dot(cam.eye-p)<0: normal= -normal
                    facing=sat(normal.dot(-light.forward))
            var gain=(.63+.57*lit)*(.88+.34*facing)
            if cinematic:
                # Slow cloud banks cross the ground in world space, with a sunbreak over the village.
                var cloud=fbm(p.x*.057+time*.008,p.z*.045,octaves=3)
                var village_light=exp(-((p.x+7)*(p.x+7)/310+(p.z+59)*(p.z+59)/260))
                var light_patch=sat(.48+1.75*cloud+.79*village_light)
                var local=sat((100-z)/25)
                gain*=1+local*((.72+.44*light_patch)-1)
                if sunbreak:
                    # A break in the cloud deck cuts diagonally across the bend and uphill bank.
                    var trail_grade=.29*max(Float32(0),p.z+47)+.13*max(Float32(0),p.z+17)
                    var above_ground=max(Float32(0),p.y-trail_grade)
                    var crosswind=p.z+6.2-.79*p.x+.14*time-1.9*above_ground
                    var feather=2.2*cloud+.65*sin(p.x*1.1+p.z*.28)
                    var band=(crosswind+feather)/7.7
                    var bank=(p.x+1.60*above_ground-2.3)/13.6
                    var opening=exp(-band*band-bank*bank)
                    var second=(p.z+34-.42*p.x)/5.5
                    opening+=.40*exp(-second*second-p.x*p.x/90)
                    if woodland:
                        # Overlapping breaks leave a broad window at the bend and smaller pools below.
                        var seam=(p.z+7.4-.28*p.x+feather*.55)/2.3
                        opening*=1-.32*exp(-seam*seam)
                    if morning:
                        var path_band=(p.z+6-.99*p.x+feather*.7)/6.9
                        var window=(p.x-3.8)/15
                        var lead=(p.z+29-.62*p.x)/8.5
                        opening=.51*opening+.73*exp(-path_band*path_band-window*window)+.36*exp(-lead*lead-p.x*p.x/92)
                    var terrain=sat((p.z+48)/9)*sat((16-p.z)/8)
                    var direct=(.25+.75*lit)*(.62+.38*facing)
                    gain*=1+terrain*(1.21*opening*direct-.21)
            if natural:
                # Keep the key on the roof planes, with a softer pool of light on the near grass.
                var roofs=exp(-((p.x+9)*(p.x+9)/220+(p.z+55)*(p.z+55)/234))
                var verge=exp(-((p.z+8)*(p.z+8)/250+(p.x-1)*(p.x-1)/95))
                gain*=1+.29*roofs*lit*facing-.14*verge*lit
            values.append(gain)
    return values^

def grade(color: UInt32, fog: Float32, gain: Float32, natural: Bool = False) -> UInt32:
    var r=Float32((color>>16)&255)
    var g=Float32((color>>8)&255)
    var b=Float32(color&255)
    var l=.23*r+.60*g+.17*b
    var warmth=sat(gain-.86)
    r*=gain*(1+.11*warmth)
    g*=gain
    b*=gain*(1-.12*warmth)
    var air_r=173+sat(l/230)*28
    var air_g=179+sat(l/230)*24
    var air_b=181+sat(l/230)*22
    if natural:
        # Mid-valley scatter is cooler than light above the skyline.
        var sky=sat((l-55)/150)
        air_r=155+50*sky
        air_g=167+40*sky
        air_b=168+31*sky
    r=sqrt(r*r*(1-fog)+air_r*air_r*fog)
    g=sqrt(g*g*(1-fog)+air_g*air_g*fog)
    b=sqrt(b*b*(1-fog)+air_b*air_b*fog)
    var grey=.24*r+.59*g+.17*b
    return rgb((.92*r+.08*grey-91)*1.085+93,(.92*g+.08*grey-91)*1.075+92,(.92*b+.08*grey-91)*1.06+91)

def film_stock(color: UInt32, fog: Float32, gain: Float32, look: Int, natural: Bool = False) -> UInt32:
    var index=Float32(look)
    var density=.73+.075*Float32((look*3)%7)
    var p=grade(color,sat(fog*density),gain,natural)
    var r=Float32((p>>16)&255)
    var g=Float32((p>>8)&255)
    var b=Float32(p&255)
    var l=.23*r+.61*g+.16*b
    var shadows=sat(1-l/110)
    var highlights=sat((l-122)/118)
    var warmth=Float32(2.4) if natural else (index-3)*.85
    var chroma=.83+.035*Float32(look%5)
    var contrast=.98+.023*Float32((look*2)%5)
    var offset=1.8*Float32(look%3-1)
    var mid=(l-106)*contrast+106+offset
    r=mid+(r-l)*chroma+warmth*highlights-2.8*shadows
    g=mid+(g-l)*chroma+.16*warmth*highlights+.3*shadows
    b=mid+(b-l)*chroma-warmth*highlights+3*shadows
    return rgb(r-.17*max(Float32(0),r-197),g-.17*max(Float32(0),g-197),b-.17*max(Float32(0),b-197))

def main() raises:
    var args=argv()
    if len(args)<7 or len(args)>9: raise Error("Usage: finish_overlook SCENE SEQUENCE INPUT_FRAMES OUTPUT_FRAMES FIRST LAST [0..9 | sunbreak | woodland | morning | natural | all] [review.json]")
    var sweep=False
    var solo=String("beauty")
    var mist_delta=Float32(0)
    var moss=List[UInt8]()
    if len(args)==9:
        var review=parse_json(read_bytes(args[8]))
        if not review.valid or args[7]!="natural": raise Error("Invalid landscape preview")
        solo=review.text(review.object_get(review.root,"solo"),"beauty")
        if solo!="beauty" and solo!="ridge" and solo!="canopy" and solo!="mist" and solo!="moss":
            raise Error("Unknown landscape preview layer")
        mist_delta=Float32(review.number(review.object_get(review.root,"mist_height_m"),0))
        if solo=="moss": moss=read_bytes(review.text(review.object_get(review.root,"mask_path")))
    var natural=len(args)>=8 and args[7]=="natural"
    var morning=False
    var woodland=False
    var sunbreak=False
    var look= -1
    if len(args)>=8:
        sweep=args[7]=="all"
        morning=natural or args[7]=="morning"
        woodland=morning or args[7]=="woodland"
        sunbreak=woodland or args[7]=="sunbreak"
        if sunbreak: look=0
        elif not sweep:
            if args[7].byte_length()!=1 or args[7]<"0" or args[7]>"9": raise Error("Invalid finish index")
            look=Int(atol(args[7]))
    var model=load_native_glb(args[1])
    var seq=TimelinePanelState()
    var data=read_bytes(args[2])
    if len(model.nodes)==0 or not seq.load_flseq_json(String(unsafe_from_utf8=data)): raise Error("Invalid shot inputs")
    var first=Int(atol(args[5]))
    var last=Int(atol(args[6]))
    if first<0 or last<first or last>=Int(seq.duration_sec*Float32(seq.fps)+.5): raise Error("Invalid frame range")
    var direction=Vec3(-.84,.52,-.24).normalized()
    var facing= -direction
    var side=Vec3(0,1,0).cross(facing).normalized()
    var light=Camera(Vec3(0,13,-45)+direction*370,facing,side,facing.cross(side),Float32(2730),1536,1536)
    var shadow=depth_pass(model,light)
    for fi in range(first,last+1):
        var name="/"+String(fi)+".png"
        var im=decode_png(read_bytes(args[3]+name),maximum_size=4096)
        if im.width<1 or im.height<1: raise Error("Cannot decode frame "+String(fi))
        var time=Float32(fi)/Float32(seq.fps)
        var pose=seq.evaluate_at(time)
        var f=(pose.cam_target-pose.cam_eye).normalized()
        var r=Vec3(0,1,0).cross(f).normalized()
        var h=(im.height+2)//3
        var w=(im.width+2)//3
        var cam=Camera(pose.cam_eye,f,r,f.cross(r),Float32(h)*.5/tan(pose.cam_fov_deg*.00872664626),w,h)
        var mask=List[Float32]()
        if solo!="beauty" and solo!="mist": mask=List[Float32](length=w*h,fill=0)
        var depth=visibility_pass(model,cam,solo,moss,mask)
        if solo!="beauty":
            if solo=="mist": mask=air(model,cam,depth,time,True,True,True,True,mist_delta,True)
            var out_pixels=im.pixels.copy()
            for y in range(im.height):
                for x in range(im.width):
                    var luminance=sat(mask[min(h-1,y*h//im.height)*w+min(w-1,x*w//im.width)])*255
                    out_pixels[y*im.width+x]=rgb(luminance,luminance,luminance)
            if not write_png(args[4]+name,out_pixels,im.width,im.height,stamped=False): raise Error("Cannot write solo")
            continue
        var sun=sunlight(cam,depth,light,shadow,sweep or look>=0,time,sunbreak,woodland,morning,natural)
        var fog=air(model,cam,depth,time,sweep or look>=0,sunbreak,morning,natural,mist_delta)
        for trial in range(10 if sweep else 1):
            var stock=trial if sweep else look
            var pixels=im.pixels.copy()
            for y in range(im.height):
                var fy=max(Float32(0),(Float32(y)+.5)*Float32(h)/Float32(im.height)-.5)
                var iy=Int(fy)
                var dy=fy-Float32(iy)
                var next_y=min(iy+1,h-1)
                for x in range(im.width):
                    var fx=max(Float32(0),(Float32(x)+.5)*Float32(w)/Float32(im.width)-.5)
                    var ix=Int(fx)
                    var dx=fx-Float32(ix)
                    var next_x=min(ix+1,w-1)
                    var top=fog[iy*w+ix]*(1-dx)+fog[iy*w+next_x]*dx
                    var low=fog[next_y*w+ix]*(1-dx)+fog[next_y*w+next_x]*dx
                    var idx=y*im.width+x
                    var sun_top=sun[iy*w+ix]*(1-dx)+sun[iy*w+next_x]*dx
                    var sun_low=sun[next_y*w+ix]*(1-dx)+sun[next_y*w+next_x]*dx
                    var vapor=top*(1-dy)+low*dy
                    var gain=sun_top*(1-dy)+sun_low*dy
                    var pixel=im.pixels[idx]
                    if sunbreak and gain>1:
                        var luma=.23*Float32((pixel>>16)&255)+.60*Float32((pixel>>8)&255)+.17*Float32(pixel&255)
                        gain=1+(gain-1)/(1+.95*sat((luma-85)/74))
                    pixels[idx]=grade(pixel,vapor,gain) if stock<0 else film_stock(pixel,vapor,gain,stock,natural)
            var dest=args[4]+("/look-"+String(stock) if sweep else "")+name
            if not write_png(dest,pixels,im.width,im.height,stamped=False): raise Error("Failed to write frame")
