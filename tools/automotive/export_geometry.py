"""Export registered scan geometry without re-encoding the photographic atlas."""
import argparse
import json
import struct
from pathlib import Path

import numpy as np
import trimesh

def align_glb(source, transform, dest):
    """Wrap existing scene roots; leave geometry, UVs and compressed texture bytes intact."""
    raw=source.read_bytes()
    json_size=struct.unpack_from('<I',raw,12)[0]
    tree=json.loads(raw[20:20+json_size])
    scene=tree['scenes'][tree.get('scene',0)]
    root=len(tree['nodes'])
    tree['nodes'].append({'name':'Calibrated comparison frame','children':scene['nodes'],
                          'matrix':np.asarray(transform).T.ravel().tolist()})
    scene['nodes']=[root]
    payload=json.dumps(tree,separators=(',',':')).encode()
    payload+=b' '*(-len(payload)%4)
    binary=raw[20+json_size:]
    dest.write_bytes(struct.pack('<4sIIII',b'glTF',2,20+len(payload)+len(binary),len(payload),0x4e4f534a)+payload+binary)


def export_proxy(source,destination):
    proxy=trimesh.load(source,process=False)
    light=np.array([.45,.8,.4]); light/=np.linalg.norm(light)
    gray=(110+130*np.maximum(proxy.vertex_normals@light,0)).astype(np.uint8)
    proxy.visual.vertex_colors=np.column_stack([gray,gray,gray,np.full_like(gray,255)])
    destination.write_bytes(proxy.export(file_type='glb'))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source',type=Path)
    parser.add_argument('destination',type=Path)
    parser.add_argument('--transform',type=Path,help='4 by 4 row-major affine matrix JSON, or a blind-run result.json')
    args=parser.parse_args()
    if args.transform:
        matrix=json.loads(args.transform.read_text())
        if isinstance(matrix,dict):matrix=matrix['evaluation_similarity']
        align_glb(args.source,matrix,args.destination)
    else:
        export_proxy(args.source,args.destination)
