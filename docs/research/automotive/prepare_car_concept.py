#!/usr/bin/env python3
"""Create a private CC-BY concept-car demo with excluded trademarks removed."""
import hashlib
import io
import json
import pathlib
import struct
from PIL import Image

root=pathlib.Path.cwd()
source=root/'experiments/car-concept/CarConcept.glb'
target=root/'public/visuals/flint/car-concept-neutral.glb'
b=source.read_bytes();json_size,tag=struct.unpack_from('<II',b,12)
assert tag==0x4e4f534a
doc=json.loads(b[20:20+json_size]);offset=20+json_size
bin_size,bin_tag=struct.unpack_from('<II',b,offset);assert bin_tag==0x004e4942
blob=bytearray(b[offset+8:offset+8+bin_size])
for index in [3,10]:
    image=doc['images'][index];view=doc['bufferViews'][image['bufferView']]
    start=view.get('byteOffset',0);end=start+view['byteLength'];blob[start:end]=bytes(end-start)
    dimensions=(512,128) if index==3 else (1024,1024)
    im=Image.new('RGBA',dimensions,(30,31,32,255))
    encoded=io.BytesIO();im.save(encoded,format='PNG');data=encoded.getvalue()
    while len(blob)%4:blob.append(0)
    next_offset=len(blob);blob.extend(data)
    while len(blob)%4:blob.append(0)
    view_id=len(doc['bufferViews']);doc['bufferViews'].append({'buffer':0,'byteOffset':next_offset,'byteLength':len(data)})
    image['bufferView']=view_id
# The plate and steering badge carried logo geometry/UVs; remove their nodes
# from the active hierarchy. Source is retained privately for audit.
doc['nodes'][0]['children'].remove(32)
doc['nodes'][22]['children'].remove(23)
# The current Flint web importer does not evaluate texture transforms or
# transmission. Use a neutral smooth clearcoat and alpha glass for this demo.
for material in doc['materials']:
    if material.get('name','').startswith('Paint '):material.pop('normalTexture',None)
glass=next(m for m in doc['materials'] if m.get('name')=='Glass')
glass['alphaMode']='BLEND';glass['pbrMetallicRoughness']['baseColorFactor']=[0.38,0.43,0.47,0.18]
doc['buffers'][0]['byteLength']=len(blob)
doc.setdefault('extras',{})['flintAutomotive']={'representation':'licensed reference concept, not customer vehicle','trademark_nodes_removed':['License Plate','InteriorSteeringEmblem'],'trademark_image_indices_replaced':[3,10]}
jb=json.dumps(doc,separators=(',',':')).encode();jb+=b' ' *((-len(jb))%4)
out=bytearray(struct.pack('<III',0x46546c67,2,12+8+len(jb)+8+len(blob)))
out+=struct.pack('<II',len(jb),0x4e4f534a)+jb
out+=struct.pack('<II',len(blob),0x004e4942)+blob
target.parent.mkdir(parents=True, exist_ok=True)
target.write_bytes(out)
print(json.dumps({'source_sha256':hashlib.sha256(b).hexdigest(),'neutral_sha256':hashlib.sha256(out).hexdigest(),'bytes':len(out),'target':str(target)}))
