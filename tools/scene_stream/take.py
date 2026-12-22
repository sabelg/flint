"""Extract the gallery card from the original take before hosted downsampling."""
import json
import math
import struct
from pathlib import Path
from sketch_hosted import unpack_scene_v7_mesh


def export_take(data, meta, path):
    version, fps, count, *camera = struct.unpack_from('<III8f', data)
    if not 2 <= version <= 7 or count == 0:
        return False
    eye, target, fov, ortho = camera[:3], camera[3:6], *camera[6:]
    dx, dy, dz = [a - b for a, b in zip(eye, target)]
    distance = max(.01, math.hypot(dx, dy, dz))
    yaw = math.atan2(dx, dz)
    pitch = math.asin(max(-1, min(1, dy / distance)))
    sy, cy, sp, cp = math.sin(yaw), math.cos(yaw), math.sin(pitch), math.cos(pitch)
    hand = (meta.get('camera_basis') or {}).get('handedness', -1)
    cursor = 44
    blob = bytearray()

    def read(code):
        nonlocal cursor
        values = struct.unpack_from('<' + code, data, cursor)
        cursor += struct.calcsize('<' + code)
        return values

    def uint():
        return read('I')[0]

    def block(size):
        nonlocal cursor
        cursor += size
        if cursor > len(data):
            raise ValueError('Truncated Stage3D capture')
        return data[cursor-size:cursor]

    def column(raw, kind='Float32Array'):
        if not raw:
            return None
        start = len(blob)
        blob.extend(raw)
        return [start, len(raw) // (1 if kind == 'Uint8Array' else 4), kind]

    meshes = {}
    fields = ['positions', 'normals', 'uvs', 'colors', 'indices', 'uvs1']
    for i in range(uint()):
        if version == 7:
            mesh, cursor = unpack_scene_v7_mesh(data, cursor)
        else:
            mesh = {k: block(uint() * (1 if k == 'colors' else 4))
                    for k in fields[:6 if version >= 5 else 5]}
        meshes[i] = {k: column(mesh.get(k), {'indices': 'Uint32Array', 'colors': 'Uint8Array'}.get(k, 'Float32Array'))
                     for k in fields}
    images = {}
    for i in range(1, uint() + 1):
        w, h = read('II')
        images[i] = dict(w=w, h=h, data=column(block(4*w*h), 'Uint8Array'))
    if version >= 6:
        for _ in range(uint()):
            dim, levels = read('II')
            block(108)
            for level in range(levels):
                block(48 * max(1, dim >> level)**2)

    def frame():
        sun = read('3f')
        block(28 + (4 if version >= 6 else 0))
        block(64 * uint())
        draws = []
        for _ in range(uint()):
            if version >= 3:
                block(8)
            mesh = uint()
            if version >= 6:
                block(4)
            matrix, color, emission = read('16f'), read('3f'), read('3f')
            block(16)
            uv_scale = read('2f')
            if version >= 4:
                block(8)
            blend, tex, _, _, _ = read('5I')
            mask = uint() if version >= 5 else 0
            if version >= 6:
                block(20)
            if version >= 7:
                block(4)
            draws.append(dict(id=mesh, matrix=matrix, color=color, emission=emission,
                              uvScale=uv_scale, tex=tex, blend=blend, uvMask=mask))
        return sun, draws

    sun, draws = frame()
    if not draws or any(d['id'] not in meshes or (d['tex'] and d['tex'] not in images) for d in draws):
        return False  # e.g. generated entirely by a runtime callback
    scene = dict(eye=eye, right=[hand*cy, 0, -hand*sy], forward=[-sy*cp, -sp, -cy*cp],
                 up=[-sy*sp, cp, -cy*sp], aspect=1.8, halfHeight=ortho*.5,
                 far=max(1000, 100*distance), slope=math.tan(fov*math.pi/360), distance=distance,
                 sun=sun, meshes=meshes, images=images, draws=draws, bytes=len(blob))
    # Preserve baked rigid animations. Topology-changing performances and
    # live scripts always open in the original Stage3D viewer.
    if 1 < count <= 240 and count*len(draws) <= 16000:
        keys = []
        for _ in range(1, count):
            _, current = frame()
            if len(current) != len(draws) or any(a['id'] != b['id'] for a, b in zip(draws, current)):
                break
            keys.append([d['matrix'] for d in current])
        else:
            scene['clip'] = dict(fps=fps, matrices=[[d['matrix'] for d in draws], *keys])
    header = json.dumps(scene, separators=(',', ':'), allow_nan=False).encode()
    Path(path).write_bytes(struct.pack('<I', len(header)) + header + blob)
    return True
