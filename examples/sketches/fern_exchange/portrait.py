"""Tailor the licensed Rocketbox carpenter portrait to the Exchange surveyor coat."""
import io
import json
import struct
from pathlib import Path

import numpy as np
from PIL import Image

folder = Path(__file__).resolve().parent
source = folder.parent / "three_rivers/people/carpenter.glb"
raw = source.read_bytes()
js_size = struct.unpack_from("<I", raw, 12)[0]
gltf = json.loads(raw[20:20+js_size])
buffer = raw[28+js_size:]
primitive = gltf["meshes"][0]["primitives"][0]

def view(index):
    value = gltf["bufferViews"][index]
    start = value.get("byteOffset", 0)
    return buffer[start:start+value["byteLength"]]

def read(index):
    acc = gltf["accessors"][index]
    dtype = {5123:"<u2",5125:"<u4",5126:"<f4"}[acc["componentType"]]
    dim = {"VEC3":3,"VEC2":2,"SCALAR":1}[acc["type"]]
    return np.frombuffer(view(acc["bufferView"]),dtype,count=acc["count"]*dim,offset=acc.get("byteOffset",0)).reshape(-1,dim)

positions = read(primitive["attributes"]["POSITION"])
tri = read(primitive["indices"]).reshape(-1,3)
# Cut at the lower neck where the fabric storm collar hides the seam.
tri = tri[positions[tri,1].min(axis=1) >= .920]
verts, indices = np.unique(tri,return_inverse=True)
positions = positions[verts].copy()
positions *= 1.84
positions[:,1] += 1.727 - 1.10*1.84
positions[:,2] -= .050
normals = read(primitive["attributes"]["NORMAL"])[verts].copy()
uv = read(primitive["attributes"]["TEXCOORD_0"])[verts].copy()
image = Image.open(io.BytesIO(view(gltf["images"][0]["bufferView"]))).convert("RGB")
lo = np.maximum(0,np.floor(uv.min(axis=0)*image.size).astype(int)-2)
hi = np.minimum(image.size,np.ceil(uv.max(axis=0)*image.size).astype(int)+2)
uv = ((uv*image.size-lo)/(hi-lo)).astype("<f4")
image = image.crop((*lo,*hi))
image.thumbnail((640,400),Image.Resampling.LANCZOS)
jpg = io.BytesIO()
image.save(jpg,format="JPEG",quality=88,optimize=True)
binary = bytearray()
views = []
def add(blob, target=None):
    binary.extend(bytes(-len(binary)%4))
    item={"buffer":0,"byteOffset":len(binary),"byteLength":len(blob)}
    if target:item["target"]=target
    views.append(item)
    binary.extend(blob)

add(positions.tobytes(),34962)
add(normals.tobytes(),34962)
add(uv.tobytes(),34962)
add(indices.astype("<u2").tobytes(),34963)
add(jpg.getvalue())
binary.extend(bytes(-len(binary)%4))
asset={"asset":{"version":"2.0","generator":"Flint Fern Exchange portrait crop","copyright":(folder/"ROCKETBOX-LICENSE.md").read_text().strip()},
       "scene":0,"scenes":[{"nodes":[0]}],"nodes":[{"name":"Surveyor portrait","mesh":0}],
       "meshes":[{"primitives":[{"attributes":{"POSITION":0,"NORMAL":1,"TEXCOORD_0":2},"indices":3,"material":0}]}],
       "materials":[{"pbrMetallicRoughness":{"baseColorTexture":{"index":0},"metallicFactor":0,"roughnessFactor":.80}}],
       "images":[{"bufferView":4,"mimeType":"image/jpeg"}],"textures":[{"source":0}],
       "accessors":[{"bufferView":0,"componentType":5126,"count":len(verts),"type":"VEC3","min":positions.min(axis=0).tolist(),"max":positions.max(axis=0).tolist()},
                    {"bufferView":1,"componentType":5126,"count":len(verts),"type":"VEC3"},
                    {"bufferView":2,"componentType":5126,"count":len(verts),"type":"VEC2"},
                    {"bufferView":3,"componentType":5123,"count":indices.size,"type":"SCALAR"}],
       "bufferViews":views,"buffers":[{"byteLength":len(binary)}]}
doc=json.dumps(asset,separators=(",",":")).encode()
doc+=b" "*(-len(doc)%4)
(folder/"surveyor-head.glb").write_bytes(struct.pack("<4sIII4s",b"glTF",2,28+len(doc)+len(binary),len(doc),b"JSON")+doc+struct.pack("<I4s",len(binary),b"BIN\0")+binary)
