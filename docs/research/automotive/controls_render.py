"""Render metric RGB, optical-axis depth and masks in a single OpenGL draw per pose."""
import argparse
import hashlib
import math
import pathlib
import json
import numpy as np
import moderngl
import trimesh
from PIL import Image

from controls_sfm import BASE, OUT, write_json

VERTEX = """#version 330
uniform mat4 camera;
uniform mat4 projection;
in vec3 pos;
in vec3 normal;
in float car;
out vec3 world;
out vec3 norm;
out float foreground;
out float depth;
void main(){
    world=pos; norm=normal; foreground=car;
    vec4 eye=camera*vec4(pos,1.);
    depth=-eye.z;
    gl_Position=projection*eye;
}
"""
FRAGMENT = """#version 330
uniform sampler3D noise_map;
in vec3 world,norm;
in float foreground,depth;
layout(location=0) out vec4 color;
layout(location=1) out vec2 diagnostic;
void main(){
    float coarse=texture(noise_map,world*.13+vec3(.42,.18,.23)).r;
    float detail=texture(noise_map,world*.48+vec3(.21,.18,.65)).r;
    float ink=smoothstep(.43,.62,coarse*.65+detail*.35);
    vec3 pigment=mix(vec3(.14,.18,.19),vec3(.82,.67,.46),ink);
    if(foreground>.5) pigment=mix(vec3(.085,.12,.16),vec3(.92,.81,.68),ink);
    float diffuse=.68+.32*abs(dot(normalize(norm),normalize(vec3(1.,2.,1.))));
    color=vec4(pigment*diffuse,1.);
    diagnostic=vec2(depth,foreground);
}
"""


def unit(x):
    return x/np.linalg.norm(x)


def main():
    cli=argparse.ArgumentParser()
    cli.add_argument("--views",type=int,choices=[36,72],default=36)
    cli.add_argument('--model', type=pathlib.Path, required=True, help='Licensed reference GLB in capture orientation')
    cli.add_argument('--backend', help='Optional ModernGL context backend, for example egl on headless Linux')
    cli.add_argument('--license', required=True, help='Actual license of the supplied reference mesh')
    args=cli.parse_args()
    n=args.views
    out=OUT/("spectral-calibrated" if n==36 else "spectral-calibrated-72");out.mkdir(parents=True,exist_ok=True)
    for name in ["images","masks","depth","held-out"]: (out/name).mkdir(exist_ok=True)
    model=args.model
    mesh=trimesh.load_scene(model).to_geometry()
    vertices=np.column_stack([mesh.vertices,mesh.vertex_normals,np.ones(len(mesh.vertices))])
    plane=np.array([[x,-.014,z,0,1,0,0] for x,z in [(-7,-7),(-7,7),(7,7),(7,-7)]])
    faces=np.vstack([mesh.faces,np.array([[0,1,2],[2,3,0]])+len(vertices)])
    ctx=moderngl.create_standalone_context(require=330, **({"backend":args.backend} if args.backend else {}))
    program=ctx.program(vertex_shader=VERTEX,fragment_shader=FRAGMENT)
    buffer=ctx.buffer(np.vstack([vertices,plane]).astype("f4").tobytes())
    indices=ctx.buffer(faces.astype("u4").tobytes())
    vao=ctx.vertex_array(program,[(buffer,"3f 3f 1f","pos","normal","car")],indices)
    w,h=800,600; focal=720.; near=.1;far=40.
    projection=np.array([[2*focal/w,0,0,0],[0,2*focal/h,0,0],[0,0,-(far+near)/(far-near),-2*far*near/(far-near)],[0,0,-1,0]])
    program["projection"].write(projection.T.astype("f4").tobytes())
    rgb=ctx.texture((w,h),3,dtype="f1");aux=ctx.texture((w,h),2,dtype="f4")
    fb=ctx.framebuffer([rgb,aux],ctx.depth_renderbuffer((w,h)));fb.use();ctx.enable(moderngl.DEPTH_TEST)
    rng=np.random.default_rng(202612)
    noise=ctx.texture3d((128,128,128),1,rng.integers(0,256,(128,128,128),dtype="u1").tobytes())
    noise.build_mipmaps();noise.filter=(moderngl.LINEAR_MIPMAP_LINEAR,moderngl.LINEAR);noise.use(location=0);program["noise_map"]=0
    frames={};heldout={}
    for k in range(n):
        a=k*2*math.pi/n;eye=np.array([6*math.cos(a),2+.45*math.cos(a*2),6*math.sin(a)])
        forward=unit(np.array([0,.65,0])-eye)
        right=unit(np.cross(forward,[0,1,0]));down=np.cross(forward,right)
        R=np.vstack([right,down,forward]);t=-R@eye
        cv=np.eye(4);cv[:3,:3]=R;cv[:3,3]=t
        view=np.diag([1,-1,-1,1])@cv
        program["camera"].write(view.T.astype("f4").tobytes());fb.clear();vao.render()
        pixels=np.frombuffer(rgb.read(),dtype="u1").reshape(h,w,3)[::-1]
        data=np.frombuffer(aux.read(),dtype="f4").reshape(h,w,2)[::-1]
        pic=f"{k:03}.png";hold=k%(n//6)==n//12
        Image.fromarray(pixels).save(out/("held-out" if hold else "images")/pic)
        Image.fromarray(np.where(data[:,:,1]>.5,255,0).astype("u1")).save(out/"masks"/(pic+".png"))
        np.savez_compressed(out/"depth"/(pic+".npz"),depth=data[:,:,0])
        (heldout if hold else frames)[pic]={"center":eye.tolist(),"R":R.tolist(),"t":t.tolist(),"azimuth":360*k/n}
    write_json(out/"meta.json",{"camera":[w,h,focal,focal,w/2,h/2],"frames":frames,"held_out":heldout,"source":model.name,"source_sha256":hashlib.sha256(model.read_bytes()).hexdigest(),"license":args.license,"renderer":ctx.info["GL_RENDERER"],"material":"controlled seeded multiscale object-space diagnostic texture on original geometry and floor","foreground": "exact draw ID, white car and black background","depth":"float32 optical-axis distance in GLB units, zero missing","coordinates":"COLMAP world-to-camera, +X right +Y down +Z forward, no distortion; pixel centers at half integers","mesh_bounds":mesh.bounds.tolist(),"faces_car":len(mesh.faces)})
if __name__=="__main__":main()
