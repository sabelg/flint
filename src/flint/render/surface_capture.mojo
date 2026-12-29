"""Metric patch reconstruction. Local (u,v) run right/down, relief points at the observer.

A rectified reference plane constrains even a cropped lens. Supplied camera centres
locate the epipolar trajectories above and below that plane. No model dependencies.
"""
from std.math import abs, cos, isfinite, min, max, sin, sqrt
from flint.core.math import Vec2, Vec3
from flint.assets.image import NativeImage, srgb_u8_to_linear, linear_to_srgb_u8
from flint.assets.model import NativeMesh, NativeTexture, NativeModel
from flint.assets.mesh_builder import append_node_meshes


def least_squares(rows: List[Float64], target: List[Float64], n: Int) raises -> List[Float64]:
    """Householder QR, with column scaling to mix metre and pixel coefficients."""
    var m=len(target)
    if n<1 or m<n or len(rows)!=m*n:
        raise Error("insufficient capture controls")
    var a=rows.copy()
    var b=target.copy()
    var scales=List[Float64]()
    for j in range(n):
        var norm=Float64(0)
        for i in range(m):
            norm+=a[i*n+j]*a[i*n+j]
        if not isfinite(norm) or norm<1e-22:
            raise Error("degenerate control set")
        scales.append(sqrt(norm))
        for i in range(m):
            a[i*n+j]/=scales[j]
    for j in range(n):
        var mag=Float64(0)
        for i in range(j,m):
            mag+=a[i*n+j]*a[i*n+j]
        if mag<1e-18:
            raise Error("controls do not constrain the camera")
        var pivot=-sqrt(mag) if a[j*n+j]>=0 else sqrt(mag)
        a[j*n+j]-=pivot
        var denom=-pivot*a[j*n+j]
        for col in range(j+1,n+1):
            var dot=Float64(0)
            for i in range(j,m):
                dot+=a[i*n+j]*(b[i] if col==n else a[i*n+col])
            dot/=denom
            for i in range(j,m):
                if col==n:
                    b[i]-=dot*a[i*n+j]
                else:
                    a[i*n+col]-=dot*a[i*n+j]
        a[j*n+j]=pivot
    var result=List[Float64](length=n,fill=0)
    for k in range(n):
        var j=n-1-k
        for col in range(j+1,n):
            b[j]-=a[j*n+col]*result[col]
        result[j]=b[j]/a[j*n+j]
    for j in range(n):
        result[j]/=scales[j]
        if not isfinite(result[j]):
            raise Error("invalid calibration")
    return result^


@fieldwise_init
struct PatchCamera(Copyable, ImplicitlyCopyable, Movable):
    var u: Vec3
    var v: Vec3
    var w: Vec3
    var eye: Vec3

    def project(self, p: Vec3) -> Vec2:
        var d=self.eye.z-p.z
        var q=Vec3(self.eye.z*p.x-self.eye.x*p.z,self.eye.z*p.y-self.eye.y*p.z,d)
        var z=self.w.dot(q)
        if d<=0 or z<=1e-6:
            return Vec2(-1,-1)
        return Vec2(self.u.dot(q)/z,self.v.dot(q)/z)

    def scale(self, p: Vec3) -> Float32:
        var a=self.project(p)
        return min((self.project(p+Vec3(0.01,0,0))-a).length(),
                   (self.project(p+Vec3(0,0.01,0))-a).length())*100


def calibrate_patch(world: List[Vec3], image: List[Vec2], eye: Vec3 = Vec3()) raises -> PatchCamera:
    """Recover the complete pinhole matrix from 6+ noncoplanar controls or fit
    a homography with 4+ coplanar controls and an independently supplied eye."""
    var full=eye.z==0
    if len(image)!=len(world) or len(image)<(6 if full else 4):
        raise Error("need matching 2D and 3D controls")
    var a=List[Float64]()
    var b=List[Float64]()
    var nc=4 if full else 3
    for i in range(len(world)):
        var p=world[i]
        if not full and p.z!=0:
            raise Error("planar control must have zero relief")
        var coord:List[Float64]=[Float64(p.x),Float64(p.y),Float64(p.z),1]
        if not full:
            coord[2]=1
        for k in range(2):
            var pixel=Float64(image[i].x if k==0 else image[i].y)
            for r in range(2):
                for j in range(nc):
                    a.append(coord[j] if k==r else Float64(0))
            for j in range(nc-1):
                a.append(-pixel*coord[j])
            b.append(pixel)
    var h=least_squares(a,b,3*nc-1)
    var center=eye
    if full:
        var x=Vec3(Float32(h[0]),Float32(h[1]),Float32(h[2]))
        var y=Vec3(Float32(h[4]),Float32(h[5]),Float32(h[6]))
        var z=Vec3(Float32(h[8]),Float32(h[9]),Float32(h[10]))
        var det=x.dot(y.cross(z))
        if abs(det)<1e-10:
            raise Error("singular camera")
        center=(y.cross(z)*Float32(h[3])+z.cross(x)*Float32(h[7])+x.cross(y))*(-1/det)
    if not isfinite(center.x+center.y+center.z) or center.z<=0:
        raise Error("camera must be in front of the surface")
    return PatchCamera(Vec3(Float32(h[0]),Float32(h[1]),Float32(h[nc-1])),
        Vec3(Float32(h[nc]),Float32(h[nc+1]),Float32(h[2*nc-1])),
        Vec3(Float32(h[2*nc]),Float32(h[2*nc+1]),1),center)


@fieldwise_init
struct Plate(Copyable, Movable):
    var camera: PatchCamera
    var image: NativeImage
    var gain: Float32

    def read(self, p: Vec3) -> Vec3:
        var uv=self.camera.project(p)
        if not (uv.x>=0 and uv.y>=0 and uv.x<Float32(self.image.width) and uv.y<Float32(self.image.height)):
            return Vec3(-1,-1,-1)
        var c=self.image.pixels[Int(uv.y)*self.image.width+Int(uv.x)]
        return Vec3(srgb_u8_to_linear(Int((c>>16)&255)),srgb_u8_to_linear(Int((c>>8)&255)),srgb_u8_to_linear(Int(c&255)))*self.gain


def luminance(c: Vec3) -> Float32:
    return c.x*0.2126+c.y*0.7152+c.z*0.0722


def normalize_plates(mut views: List[Plate], w: Float32, h: Float32) raises:
    """Estimate multiplicative exposure over overlapping, unclipped midtones."""
    if len(views)<2:
        raise Error("a surface needs two or more views")
    for j in range(1,len(views)):
        var a=Float32(0)
        var b=Float32(0)
        var n=0
        for y in range(32):
            for x in range(64):
                var p=Vec3((Float32(x)+0.5)*w/64,(Float32(y)+0.5)*h/32,0)
                var s=luminance(views[0].read(p))
                var t=luminance(views[j].read(p))
                if min(s,t)>0.04 and max(s,t)<0.87:
                    a+=s
                    b+=t
                    n+=1
        if n<16:
            raise Error("too little shared midtone coverage")
        views[j].gain*=min(Float32(4),max(Float32(0.25),a/b))


def depth_uncertainty(views: List[Plate], p: Vec3) -> Float32:
    """Worst-axis estimate for one pixel of disparity noise at the best camera pair."""
    var best=Float32(0)
    for a in range(len(views)):
        var x=views[a].camera
        if views[a].read(p).x<0:
            continue
        for b in range(a+1,len(views)):
            var y=views[b].camera
            if views[b].read(p).x<0:
                continue
            var angle=(p-x.eye).normalized().cross((p-y.eye).normalized()).length()
            best=max(best,angle*min(x.scale(p),y.scale(p)))
    return 1/max(best,Float32(1e-6))


@fieldwise_init
struct SurfaceSample(Copyable, ImplicitlyCopyable, Movable):
    var position: Vec3
    var diffuse: Vec3
    var rough: Float32
    var support: Int
    var confidence: Float32


def fuse_texel(views: List[Plate], p: Vec3, tolerance: Float32) -> SurfaceSample:
    """Fuse consistent samples in linear space. Use the sharpest unclipped view as anchor."""
    var anchor=Vec3()
    var best=Float32(0)
    for plate in views:
        var c=plate.read(p)
        if c.x<0:
            continue
        var score=plate.camera.scale(p)*(plate.camera.eye-p).normalized().z
        if max(c.x,max(c.y,c.z))>0.98*plate.gain:
            score*=0.05
        if score>best:
            best=score
            anchor=c
    var sum=Vec3()
    var weight=Float32(0)
    var variance=Float32(0)
    var count=0
    for plate in views:
        var c=plate.read(p)
        if c.x<0:
            continue
        var err=(c-anchor).length()
        if err>tolerance:
            continue
        var w=plate.camera.scale(p)*(plate.camera.eye-p).normalized().z
        w*=1/(1+64*err*err)
        sum=sum+c*w
        weight+=w
        variance+=err*w
        count+=1
    var inv=1/max(Float32(1e-6),weight)
    # This roughness prior reflects cross-view disagreement, not measured gloss.
    return SurfaceSample(p,sum*inv,max(Float32(0.24),0.79-variance*inv*2),count,
                         Float32(count)/Float32(len(views)))


def reconstruct_patch(views: List[Plate], w: Float32, h: Float32, nx: Int, ny: Int,
                      relief: Float32, steps: Int, tolerance: Float32=0.34) raises -> List[SurfaceSample]:
    """Plane sweep using a truncated 3x3 photometric cost. Uncertain depth stays on the prior."""
    if nx<3 or ny<3 or nx>4096 or ny>4096 or w<=0 or h<=0 or steps<1 or steps>128 or relief<0 or len(views)<2 or tolerance<=0:
        raise Error("invalid patch dimensions or search range")
    for v in views:
        if v.camera.eye.z<=relief:
            raise Error("search volume intersects camera")
    var out=List[SurfaceSample](capacity=nx*ny)
    var sx=w/Float32(nx)
    var sy=h/Float32(ny)
    for iy in range(ny):
        for ix in range(nx):
            var p=Vec3((Float32(ix)+0.5)*sx,(Float32(iy)+0.5)*sy,0)
            var sigma=depth_uncertainty(views,p)
            var best=Float32(1e6)
            var runner=best
            var depth=Float32(0)
            if sigma<=relief:
                for k in range(-steps,steps+1):
                    var z=relief*Float32(k)/Float32(steps)
                    var cost=Float32(0)
                    var n=0
                    for dy in range(-1,2):
                        for dx in range(-1,2):
                            var q=p+Vec3(sx*Float32(dx),sy*Float32(dy),z)
                            var ref_y=luminance(views[0].read(q))
                            if ref_y<0:
                                continue
                            for j in range(1,len(views)):
                                var other=luminance(views[j].read(q))
                                if other>=0:
                                    cost+=min(abs(ref_y-other),Float32(0.18))
                                    n+=1
                    if n<6:
                        continue
                    cost=cost/Float32(n)+abs(Float32(k)/Float32(steps))*0.003
                    if cost<best:
                        runner=best
                        best=cost
                        depth=z
                    elif cost<runner:
                        runner=cost
            var trusted=runner<1e5 and runner-best>0.001 and best<0.07
            if not trusted:
                depth=0
            var texel=fuse_texel(views,p+Vec3(0,0,depth),tolerance)
            texel.confidence*=min(Float32(1),(runner-best)*50) if trusted else Float32(0)
            if texel.support<2:
                texel.confidence=0
                texel.position.z=0
            out.append(texel)
    return out^



@fieldwise_init
struct SurfaceRegion(Copyable, ImplicitlyCopyable, Movable):
    var left: Int
    var top: Int
    var right: Int
    var bottom: Int
    var pixels: Int


def extract_regions(mask: List[UInt8], nx: Int, ny: Int, area: Int) raises -> List[SurfaceRegion]:
    """Connected components from a semantic or photometric mask. Half-open pixel bounds."""
    if nx<1 or ny<1 or nx*ny!=len(mask) or area<1:
        raise Error("invalid segmentation dimensions")
    var alive=mask.copy()
    var result=List[SurfaceRegion]()
    var queue=List[Int]()
    for seed in range(len(mask)):
        if alive[seed]==0:
            continue
        var r=SurfaceRegion(nx,ny,0,0,0)
        queue.clear()
        queue.append(seed)
        alive[seed]=0
        while r.pixels<len(queue):
            var idx=queue[r.pixels]
            r.pixels+=1
            var u=idx%nx
            var v=idx//nx
            r.left=min(r.left,u)
            r.right=max(r.right,u+1)
            r.top=min(r.top,v)
            r.bottom=max(r.bottom,v+1)
            for direction in range(4):
                if (direction==0 and u==0) or (direction==1 and u+1==nx):
                    continue
                var j=idx+(-1 if direction==0 else 1 if direction==1 else -nx if direction==2 else nx)
                if j>=0 and j<len(mask) and alive[j]==mask[seed]:
                    alive[j]=0
                    queue.append(j)
        if r.pixels>=area:
            result.append(r)
    return result^


def segment_dark_regions(grid: List[SurfaceSample], nx: Int, ny: Int, limit: Float32) raises -> List[SurfaceRegion]:
    """Reject speckle and reflective outliers before proposing openings or furniture."""
    if nx<3 or ny<3 or nx*ny!=len(grid):
        raise Error("invalid sample grid")
    var mask=List[UInt8](length=len(grid),fill=0)
    for y in range(1,ny-1):
        for x in range(1,nx-1):
            var votes=0
            for j in range(-1,2):
                for i in range(-1,2):
                    var p=grid[(y+j)*nx+x+i]
                    if p.support>0 and luminance(p.diffuse)<limit:
                        votes+=1
            mask[y*nx+x]=UInt8(votes>=5)
    return extract_regions(mask,nx,ny,max(9,nx*ny//200))


def make_surface(grid: List[SurfaceSample], nx: Int, ny: Int, cut: List[SurfaceRegion]) raises -> NativeModel:
    """Lit mesh with relief normals, filtered geometry and separate base and roughness maps."""
    if nx<3 or ny<3 or nx*ny!=len(grid):
        raise Error("invalid sample grid")
    var tex=NativeTexture()
    tex.width=nx
    tex.height=ny
    tex.wrap_s=33071
    tex.wrap_t=33071
    var orm=tex.copy()
    var mesh=NativeMesh()
    mesh.name="observed"
    mesh.double_sided=True
    mesh.base_color=0xFFFFFFFF
    mesh.texture=0
    mesh.orm_texture=1
    mesh.roughness=1
    mesh.metallic=0
    var keep=List[UInt8](length=len(grid),fill=0)
    var dx=grid[1].position.x-grid[0].position.x
    var dy=grid[nx].position.y-grid[0].position.y
    for j in range(ny):
        for i in range(nx):
            var k=j*nx+i
            var t=grid[k]
            var c=t.diffuse
            tex.pixels.append(UInt32(linear_to_srgb_u8(c.z))+(UInt32(linear_to_srgb_u8(c.y))<<8)+(UInt32(linear_to_srgb_u8(c.x))<<16)|0xFF000000)
            orm.pixels.append(0xFFFF0000|(UInt32(t.rough*255)<<8))
            var z=Float32(0)
            var weight=Float32(1)
            for y in range(max(0,j-1),min(ny,j+2)):
                for x in range(max(0,i-1),min(nx,i+2)):
                    var tap=grid[y*nx+x]
                    z+=tap.confidence*tap.position.z
                    weight+=tap.confidence
            mesh.positions.append(t.position.x)
            mesh.positions.append(-t.position.y)
            mesh.positions.append(z/weight)
            mesh.texcoords.append((Float32(i)+0.5)/Float32(nx))
            mesh.texcoords.append((Float32(j)+0.5)/Float32(ny))
            keep[k]=UInt8(t.support>0)
    for box in cut:
        if box.left<0 or box.top<0 or box.right>nx or box.bottom>ny:
            raise Error("region outside mesh")
        for j in range(box.top,box.bottom):
            for i in range(box.left,box.right):
                keep[j*nx+i]=0
    for j in range(ny):
        for i in range(nx):
            var k=j*nx+i
            var a=j*nx+max(0,i-1)
            var b=j*nx+min(nx-1,i+1)
            var u=max(0,j-1)*nx+i
            var v=min(ny-1,j+1)*nx+i
            var normal=Vec3((mesh.positions[a*3+2]-mesh.positions[b*3+2])/(dx*Float32(b-a)),
                            (mesh.positions[v*3+2]-mesh.positions[u*3+2])/(dy*Float32((v-u)//nx)),1).normalized()
            mesh.normals.append(normal.x)
            mesh.normals.append(normal.y)
            mesh.normals.append(normal.z)
            if i>0 and j>0 and (keep[k]&keep[k-1]&keep[k-nx]&keep[k-nx-1])!=0:
                mesh.indices.append(k-nx-1)
                mesh.indices.append(k-1)
                mesh.indices.append(k)
                mesh.indices.append(k-nx-1)
                mesh.indices.append(k)
                mesh.indices.append(k-nx)
    if len(mesh.indices)==0:
        raise Error("no connected surface")
    var model=NativeModel()
    model.textures.append(tex^)
    model.textures.append(orm^)
    var parts=List[NativeMesh]()
    parts.append(mesh^)
    _=append_node_meshes(model,"capture",parts)
    return model^


def vertical_repeats(samples: List[SurfaceSample], nx: Int, ny: Int, low: Int, high: Int) raises -> Int:
    """Dominant repeating vertical elements across a rectified facade, cabinet or wall."""
    if nx*ny!=len(samples) or low<1 or high<low or high>nx//2:
        raise Error("invalid frequency band")
    var profile=List[Float32](length=nx,fill=0)
    var mean=Float32(0)
    for i in range(nx):
        for j in range(ny):
            profile[i]+=luminance(samples[i+j*nx].diffuse)/Float32(ny)
        mean+=profile[i]/Float32(nx)
    var strongest=Float32(1e-6)
    var found=0
    for k in range(low,high+1):
        var a=Float32(0)
        var b=Float32(0)
        for i in range(nx):
            var phi=Float32(6.283185307)*Float32(k*i)/Float32(nx)
            a+=cos(phi)*(profile[i]-mean)
            b+=sin(phi)*(profile[i]-mean)
        var score=a*a+b*b
        if score>strongest:
            strongest=score
            found=k
    return found


def photometric_fit(colors: List[Vec3], lights: List[Vec3]) raises -> Tuple[Vec3, Vec3]:
    """Calibrated Lambertian photometric stereo in patch X-right, Y-up, Z-out.

    The length of each light vector includes the known irradiance/exposure.
    Callers exclude invalid or clipped observations before solving.
    """
    if len(colors)<3 or len(colors)!=len(lights):
        raise Error("three independent lighting directions required")
    var rows=List[Float64]()
    var values=List[Float64]()
    for i in range(len(lights)):
        var l=lights[i]
        rows.append(Float64(l.x))
        rows.append(Float64(l.y))
        rows.append(Float64(l.z))
        values.append(Float64(luminance(colors[i])))
    var solved=least_squares(rows,values,3)
    var n=Vec3(Float32(solved[0]),Float32(solved[1]),Float32(solved[2])).normalized()
    if n.z<=0:
        raise Error("normal facing away from source cameras")
    var rgb=Vec3()
    var total=Float32(0)
    for i in range(len(lights)):
        var cosine=max(Float32(0),n.dot(lights[i]))
        rgb=rgb+colors[i]*cosine
        total+=cosine*cosine
    if total<1e-6:
        raise Error("unlit surface")
    return (rgb*(1/total),n)


def recover_lighting(mut grid: List[SurfaceSample], views: List[Plate], lights: List[Vec3]) raises -> List[Vec3]:
    """Replace supported albedo and normals only. Black or saturated pixels cannot vote."""
    if len(views)!=len(lights) or len(views)<3:
        raise Error("supply one calibrated light per view in capture order")
    var normals=List[Vec3](length=len(grid),fill=Vec3())
    var accepted=0
    for i in range(len(grid)):
        var colors=List[Vec3]()
        var directions=List[Vec3]()
        for j in range(len(views)):
            var c=views[j].read(grid[i].position)
            if luminance(c)<0.005 or max(c.x,max(c.y,c.z))>0.98:
                continue
            directions.append(lights[j])
            colors.append(c)
        if len(colors)<3:
            continue
        try:
            var estimate=photometric_fit(colors,directions)
            grid[i].diffuse=estimate[0]
            normals[i]=estimate[1]
            accepted+=1
        except:
            continue
    if accepted==0:
        raise Error("no usable illuminated pixels, check light directions and clipping")
    return normals^
