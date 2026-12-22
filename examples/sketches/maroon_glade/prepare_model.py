"""Combine DeepSong's separate Blender exports into a single GLB with the playable clips."""
from copy import deepcopy
import json
from pathlib import Path
import struct

HERE = Path(__file__).resolve().parent
SOURCE = HERE.parents[1] / "art_gallery" / "deepsong-assets"

def load(path):
    data = path.read_bytes()
    size, = struct.unpack_from("<I", data, 12)
    return json.loads(data[20:20+size]), bytearray(data[28+size:])

def chunk(tag, data, pad):
    data += pad * (-len(data) % 4)
    return struct.pack("<I4s", len(data), tag) + data

def main():
    body, blob = load(SOURCE / "Base.glb")
    motion, tracks = load(SOURCE / "motion.glb")
    nodes = {node["name"]: i for i, node in enumerate(body["nodes"])}
    accessors, views = {}, {}

    def copy_accessor(index):
        if index in accessors:
            return accessors[index]
        accessor = deepcopy(motion["accessors"][index])
        source = accessor["bufferView"]
        if source not in views:
            view = dict(motion["bufferViews"][source])
            offset = view.get("byteOffset", 0)
            blob.extend(bytes(-len(blob) % 4))
            view["byteOffset"] = len(blob)
            blob.extend(tracks[offset:offset+view["byteLength"]])
            views[source] = len(body["bufferViews"])
            body["bufferViews"].append(view)
        accessor["bufferView"] = views[source]
        accessors[index] = len(body["accessors"])
        body["accessors"].append(accessor)
        return accessors[index]

    names = {"Maroon_Idle", "Maroon_Walk", "Maroon_Jump", "Maroon_Carry", "Maroon_Throw", "Maroon_Punch_1"}
    body["animations"] = []
    for clip in motion["animations"]:
        if clip["name"] not in names:
            continue
        for channel in clip["channels"]:
            target = channel["target"]
            target["node"] = nodes[motion["nodes"][target["node"]]["name"]]
        for sampler in clip["samplers"]:
            for key in ("input", "output"):
                sampler[key] = copy_accessor(sampler[key])
        body["animations"].append(clip)
    assert {clip["name"] for clip in body["animations"]} == names
    # Both source loops are one second. Keep the carrying spine and arms while
    # stepping with the six animated leg joints from the walk cycle.
    clips = {clip["name"]: clip for clip in body["animations"]}
    carry_walk = {"name": "Maroon_Carry_Walk", "channels": [], "samplers": []}
    legs = {nodes[f"{joint}.{side}"] for joint in ("Thigh", "Shin", "Foot") for side in ("L", "R")}
    for name in ("Maroon_Carry", "Maroon_Walk"):
        clip = clips[name]
        for channel in clip["channels"]:
            if (channel["target"]["node"] in legs) != (name == "Maroon_Walk"):
                continue
            carry_walk["channels"].append({**channel, "sampler": len(carry_walk["samplers"])})
            carry_walk["samplers"].append(clip["samplers"][channel["sampler"]])
    body["animations"].append(carry_walk)
    body["buffers"][0]["byteLength"] = len(blob)
    payload = chunk(b"JSON", json.dumps(body,separators=(",",":")).encode(), b" ") + chunk(b"BIN\0",blob,b"\0")
    (HERE/"maroon.glb").write_bytes(struct.pack("<4sII",b"glTF",2,len(payload)+12)+payload)

if __name__ == "__main__":
    main()
