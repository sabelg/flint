"""Transfer the painted skin accents onto a shared sRGB albedo for the GLB."""
def bake_skin_palette(collection):
    import numpy as np
    from pathlib import Path
    from struct import pack
    from tempfile import TemporaryDirectory
    import zlib

    # The continuous face already has its own UV painting. Sample the adjacent
    # lips, eyelids, ears, neck and hands through the same texture colour path.
    parts = [ob for ob in collection.objects if ob.type == 'MESH' and (
        ob.get('skin_palette') or ob.name == 'Neck' or
        ob.data.materials[0].name.startswith('Ione | warm skin'))]
    painted = []
    for ob in parts:
        data = ob.data.color_attributes['Pigment'].data
        values = np.empty((len(data),4),dtype=np.float32)
        data.foreach_get('color_srgb', values.ravel())
        painted.append(values[:,:3])

    all_colors = np.concatenate(painted)
    center = all_colors.mean(axis=0)
    # Skin hues occupy a narrow gamut. Preserve its two principal axes so that
    # interpolation across a triangle follows the artist's original gradient.
    _,_,axes = np.linalg.svd(all_colors-center,full_matrices=False)
    basis = axes[:2]
    projected = (all_colors-center) @ basis.T
    lo,hi=projected.min(axis=0),projected.max(axis=0)
    width=128
    v,u=np.mgrid[0:width,0:width].astype(np.float32)/(width-1)
    coords=np.stack((u,1-v),axis=-1)
    pixels=np.uint8(np.rint(255*np.clip(center+(lo+coords*(hi-lo))@basis,0,1)))
    def chunk(tag,data):
        return pack('>I',len(data))+tag+data+pack('>I',zlib.crc32(tag+data)&0xffffffff)
    rows=b''.join(b'\x00'+row.tobytes() for row in pixels)
    png=(b'\x89PNG\r\n\x1a\n'+chunk(b'IHDR',pack('>2I5B',width,width,8,2,0,0,0))
         +chunk(b'IDAT',zlib.compress(rows,9))+chunk(b'IEND',b''))
    with TemporaryDirectory() as directory:
        file=Path(directory)/'skin-palette.png'
        file.write_bytes(png)
        image=bpy.data.images.load(str(file))
        image.name='Ione | skin palette'
        image.pack()
        image.filepath='//skin-palette.png'
    material=bpy.data.materials.new('Ione | matched complexion accents')
    material.use_nodes=True
    nodes=material.node_tree.nodes
    shader=nodes.get('Principled BSDF')
    shader.inputs['Roughness'].default_value=.52
    texture=nodes.new('ShaderNodeTexImage')
    texture.image=image
    texture.extension='EXTEND'
    material.node_tree.links.new(texture.outputs['Color'],shader.inputs['Base Color'])
    for ob,colors in zip(parts,painted):
        mesh=ob.data
        uv=mesh.uv_layers.new(name='Skin palette')
        values=(((colors-center) @ basis.T - lo)/(hi-lo)*(width-1)+.5)/width
        uv.data.foreach_set('uv',np.ascontiguousarray(values).ravel())
        mesh.materials[0]=material
        attr=mesh.color_attributes['Pigment']
        attr.data.foreach_set('color',np.ones(4*len(attr.data),dtype=np.float32))
