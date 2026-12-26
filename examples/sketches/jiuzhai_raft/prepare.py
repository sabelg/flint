"""Package four picture-world estimates as camera-matched, editable Flint assets.

The input directory contains the picture-world skill's per-view output folders.
Coordinates in the outlines are on a 750 x 315 reference contact sheet.
"""
import argparse
import json
import struct
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

SHOTS = {
    "reach": ("Lake approach", 0, 107),
    "raft": ("Bamboo raft", 20, 0),
    "cormorant": ("Cormorant", 98, 0),
    "rain": ("Rain shelter", 79, 90),
}
# Draw the big surfaces first. Smaller, independently editable objects override them.
PARTS = {
    "reach": [
        ("Bamboo and lashings", [(335,315),(347,275),(352,165),(362,138),(410,137),(600,315)]),
        ("Wicker basket and hoops", [(351,315),(355,259),(403,234),(471,226),(510,239),(599,315)]),
        ("Fisher and straw cape", [(400,197),(405,168),(427,151),(438,148),(438,140),(463,139),(465,151),(483,157),(495,182),(499,196),(488,214),(481,244),(451,249),(411,234)]),
        ("Woven hat", [(417,131),(448,111),(454,112),(485,130),(483,139),(463,145),(434,144),(418,139)]),
        ("Cormorant", [(356,133),(364,128),(370,132),(368,141),(377,146),(395,172),(387,171),(374,160),(370,164),(365,165),(368,155),(362,148),(361,141),(364,136)]),
        ("Lantern and crook", [(393,145),(393,125),(400,121),(409,121),(413,126),(412,156),(409,155),(407,126),(403,124),(402,143)]),
    ],
    "raft": [
        ("Bamboo and lashings", [(16,45),(53,37),(95,44),(167,48),(291,111),(426,178),(459,224),(381,315),(222,315),(182,270),(173,234),(73,120)]),
        ("Wicker basket and hoops", [(174,226),(199,156),(275,116),(316,118),(421,170),(408,199),(372,244),(295,315),(248,315)]),
        ("Fisher and straw cape", [(172,110),(174,67),(185,55),(201,50),(197,40),(235,37),(236,49),(262,53),(279,66),(291,84),(292,138),(267,151),(232,163),(207,151)]),
        ("Woven hat", [(154,27),(182,5),(193,0),(219,0),(253,23),(256,29),(244,37),(204,47),(167,44),(155,38)]),
        ("Cormorant", [(16,45),(31,37),(46,39),(57,49),(57,60),(74,64),(111,78),(147,88),(154,97),(127,94),(103,87),(106,102),(94,105),(96,89),(82,86),(59,76),(44,62),(48,51),(43,47)]),
        ("Lantern and crook", [(109,32),(109,23),(119,16),(133,14),(141,20),(162,61),(156,61),(136,23),(128,19),(114,27),(121,39),(137,38),(146,55),(123,58)]),
    ],
    "cormorant": [
        ("Bamboo and lashings", [(202,315),(205,272),(219,264),(234,288),(238,249),(256,242),(265,156),(303,149),(299,79),(308,77),(314,145),(328,122),(401,117),(485,127),(504,151),(534,157),(532,176),(504,180),(480,315)]),
        ("Fisher and straw cape", [(456,315),(504,229),(519,179),(555,166),(616,151),(619,126),(724,125),(734,154),(749,158),(749,315)]),
        ("Woven hat", [(527,95),(530,58),(553,34),(617,6),(638,0),(749,0),(749,132),(676,132),(600,121),(555,112)]),
        ("Cormorant", [(251,77),(260,68),(272,64),(283,67),(286,81),(284,101),(270,122),(275,127),(309,141),(328,158),(356,199),(407,267),(390,273),(350,252),(324,229),(310,231),(304,252),(305,263),(285,268),(276,265),(295,258),(297,231),(286,222),(269,198),(249,160),(244,145),(244,131),(253,118),(263,102),(267,86)]),
        ("Lantern and crook", [(410,133),(411,100),(413,62),(420,47),(432,41),(438,34),(455,31),(473,34),(487,41),(489,55),(478,250),(466,251),(481,52),(476,43),(458,38),(441,42),(420,54),(416,76),(451,80),(453,130),(448,148),(415,149)]),
    ],
    "rain": [
        ("Bamboo and lashings", [(245,141),(245,126),(254,111),(304,107),(375,175),(501,289),(514,315),(236,315)]),
        ("Rain shelter", [(271,315),(277,235),(300,208),(349,179),(390,172),(412,178),(514,275),(524,294),(508,314)]),
        ("Fisher and straw cape", [(299,157),(303,134),(310,123),(332,119),(331,109),(355,107),(360,118),(372,124),(380,151),(381,176),(350,188),(320,201),(306,186)]),
        ("Woven hat", [(310,103),(336,84),(345,82),(375,102),(370,108),(349,111),(318,110)]),
        ("Cormorant", [(228,113),(239,107),(246,108),(252,116),(248,121),(260,127),(269,129),(289,147),(288,153),(271,146),(261,140),(262,149),(252,150),(256,140),(245,129),(240,121),(243,115)]),
        ("Lantern and crook", [(282,126),(283,106),(287,97),(296,95),(303,101),(306,131),(302,133),(299,103),(295,99),(287,102),(284,109),(294,106),(299,125)]),
    ],
}


def save_glb(path, doc, blob):
    js = json.dumps(doc, separators=(",", ":")).encode()
    js += b" " * (-len(js) % 4)
    blob.extend(bytes(-len(blob) % 4))
    path.write_bytes(struct.pack("<4sII", b"glTF", 2, 28 + len(js) + len(blob))
                     + struct.pack("<I4s", len(js), b"JSON") + js
                     + struct.pack("<I4s", len(blob), b"BIN\0") + blob)


def prepare(root, dest, name):
    src = root / name
    report = json.loads((src / "manifest.json").read_text())
    data = np.load(src / "geometry.npz")
    k, depth = data["K_normalized"], data["depth_m"]
    title, time, skyline = SHOTS[name]
    h, w = depth.shape
    y = np.unique(np.r_[0: h: 2, h-1])
    x = np.unique(np.r_[0: w: 2, w-1])
    u, v = np.meshgrid((x+.5)/w, (y+.5)/h)
    z = depth[np.ix_(y,x)]
    limit = float(np.percentile(depth[np.isfinite(depth)], 99.9)*1.2)
    # The input camera is centered; extend the outer samples to the edge of its sensor.
    u[:,0], u[:,-1], v[0], v[-1] = 0., 1., 0., 1.
    uv = np.stack([u,v],axis=-1).reshape(-1,2)
    d = np.nan_to_num(z.ravel(), nan=limit).clip(.001,limit)
    rays = np.column_stack([(uv[:,0]-.5)/k[0,0], (.5-uv[:,1])/k[1,1], -np.ones(len(d))])
    pos = rays*d[:,None]
    g = np.arange(z.size).reshape(z.shape)
    faces = np.concatenate([np.stack(c,axis=-1).reshape(-1,3) for c in
                            [(g[:-1,:-1],g[1:,:-1],g[:-1,1:]),(g[:-1,1:],g[1:,:-1],g[1:,1:])]])
    dz = z.ravel()[faces]
    keep = np.isfinite(dz).all(1) & (dz.max(1)<=1.08*dz.min(1))
    # Give missing sky and depth discontinuities a separate backing surface at
    # the far depth of the local triangle. Never weld across the observed edge.
    gaps = faces[~keep]
    far = np.max(d[gaps],axis=1)
    extra = (rays[gaps]*far[:,None,None]).reshape(-1,3)
    gap_indices = np.arange(len(extra),dtype="<u4")+len(pos)
    pos = np.concatenate([pos,extra]).astype("<f4")
    texcoords = np.concatenate([uv,uv[gaps].reshape(-1,2)]).astype("<f4")
    labels = Image.new("L",(750,315),0)
    paint = ImageDraw.Draw(labels)
    names = ["Lake water","Forested shore"]
    if skyline: paint.rectangle((0,0,749,skyline),fill=1)
    for label, contour in PARTS[name]:
        names.append(label)
        paint.polygon(contour,fill=len(names)-1)
    found = faces[keep]
    centers = uv[found].mean(axis=1)
    ids = np.asarray(labels)[np.minimum(314,(centers[:,1]*315).astype(int)),np.minimum(749,(centers[:,0]*750).astype(int))]
    # Retain the lossless camera plate already embedded by the reconstruction.
    raw = (src/"visible-world.glb").read_bytes()
    size = struct.unpack_from("<I",raw,12)[0]
    orig = json.loads(raw[20:20+size])
    img = orig["bufferViews"][orig["images"][0]["bufferView"]]
    start = 28+size+img["byteOffset"]
    picture = raw[start:start+img["byteLength"]]
    bin_data = bytearray()
    views, access, meshes, nodes = [],[],[],[]
    def view(value,target=None):
        bin_data.extend(bytes(-len(bin_data)%4))
        item=dict(buffer=0,byteOffset=len(bin_data),byteLength=len(value))
        if target: item["target"]=target
        views.append(item)
        bin_data.extend(value)
        return len(views)-1
    def accessor(arr,kind,typ,target,bounds=False):
        item=dict(bufferView=view(arr.tobytes(),target),count=len(arr),componentType=kind,type=typ)
        if bounds: item.update(min=arr.min(0).tolist(),max=arr.max(0).tolist())
        access.append(item)
        return len(access)-1
    for label,indices in [(n,found[ids==i].ravel()) for i,n in enumerate(names)]+[("Inferred depth-edge fill",gap_indices)]:
        if not len(indices): continue
        used, local = np.unique(indices,return_inverse=True)
        a=accessor(pos[used],5126,"VEC3",34962,True)
        b=accessor(texcoords[used],5126,"VEC2",34962)
        idx=accessor(local.ravel().astype("<u4"),5125,"SCALAR",34963)
        nodes.append(dict(name=label,mesh=len(meshes)))
        meshes.append(dict(name=label,primitives=[dict(attributes=dict(POSITION=a,TEXCOORD_0=b),indices=idx,material=0)]))
    material=orig["materials"][0]
    material["doubleSided"]=True
    cam=orig["cameras"][0]
    nodes.append(dict(name=title+" camera",camera=0))
    pic_view=view(picture)
    doc=dict(asset=dict(version="2.0",generator="Flint · Jiuzhai raft"),scene=0,
        scenes=[dict(name=title,nodes=list(range(len(nodes))))],nodes=nodes,meshes=meshes,
        accessors=access,bufferViews=views,buffers=[dict(byteLength=len(bin_data))],
        images=[dict(bufferView=pic_view,mimeType="image/png")],materials=[material],
        textures=orig["textures"],samplers=orig["samplers"],extensionsUsed=["KHR_materials_unlit"],cameras=[cam])
    save_glb(dest/(name+".glb"),doc,bin_data)
    return dict(id=name,title=title,time=time,fov=cam["perspective"]["yfov"],aspect=cam["perspective"]["aspectRatio"],
                pivot=float(np.nanmedian(z[int(.65*len(z)): ,int(.4*z.shape[1]):int(.65*z.shape[1])])),depthLimit=limit,
                measuredTriangles=int(keep.sum()),fillTriangles=int((~keep).sum()),sourceCheck=report["view_check"])


if __name__ == "__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("inputs",type=Path)
    p.add_argument("output",type=Path)
    args=p.parse_args()
    args.output.mkdir(exist_ok=True,parents=True)
    shots=[prepare(args.inputs,args.output,n) for n in SHOTS]
    (args.output/"shots.json").write_text(json.dumps(shots,indent=2)+"\n")
