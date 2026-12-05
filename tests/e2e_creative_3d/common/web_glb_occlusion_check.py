"""Pixel-check independent glTF occlusion, UV1 and strength through the gallery loader."""
import argparse
import base64
import contextlib
import json
import struct
import tempfile
import zlib
from pathlib import Path
from gallery_layouts_check import open_page,chrome


def fixture(strength, mr_red=0, uv=1):
    binary=bytearray();views=[];accessors=[]
    def append(raw):
        binary.extend(bytes(-len(binary)%4))
        views.append(dict(buffer=0,byteOffset=len(binary),byteLength=len(raw)))
        binary.extend(raw)
        return len(views)-1
    def attr(kind, rows):
        raw=b''.join(struct.pack('<'+'f'*len(v),*v) for v in rows)
        accessors.append(dict(bufferView=append(raw),componentType=5126,count=len(rows),type=kind))
        return len(accessors)-1
    def texture(colors):
        def chunk(name,data):
            return struct.pack('>I',len(data))+name+data+struct.pack('>I',zlib.crc32(name+data))
        png=b'\x89PNG\r\n\x1a\n'+chunk(b'IHDR',struct.pack('>2I5B',len(colors),1,8,2,0,0,0))
        png+=chunk(b'IDAT',zlib.compress(bytes([0])+bytes(x for rgb in colors for x in rgb)))+chunk(b'IEND',b'')
        return {'bufferView':append(png),'mimeType':'image/png'}
    points=[(-1,-1,0),(1,-1,0),(1,1,0),(-1,-1,0),(1,1,0),(-1,1,0)]
    attrs=dict(POSITION=attr('VEC3',points),NORMAL=attr('VEC3',[(0,0,1)]*6),
               TEXCOORD_0=attr('VEC2',[(0,0)]*6),TEXCOORD_1=attr('VEC2',[((x+1)/2,.5) for x,y,z in points]))
    accessors[0].update(min=[-1,-1,0],max=[1,1,0])
    material={'pbrMetallicRoughness':{'metallicFactor':0,'metallicRoughnessTexture':{'index':0}}}
    if strength is not None:material['occlusionTexture']=dict(index=1,texCoord=uv,strength=strength)
    images=[texture([(mr_red,255,0)]),texture([(0,0,0),(255,255,255)])]
    binary.extend(bytes(-len(binary)%4))
    doc=dict(asset={'version':'2.0'},scene=0,scenes=[{'nodes':[0]}],nodes=[{'mesh':0}],meshes=[{'primitives':[{'attributes':attrs,'material':0}]}],
             accessors=accessors,materials=[material],textures=[{'source':i,'sampler':0} for i in range(2)],
             samplers=[{'magFilter':9728,'minFilter':9728,'wrapS':33071,'wrapT':33071}],images=images,bufferViews=views,buffers=[{'byteLength':len(binary)}])
    raw=json.dumps(doc).encode();raw+=b' '*(-len(raw)%4)
    return base64.b64encode(struct.pack('<4sII',b'glTF',2,28+len(raw)+len(binary))+struct.pack('<I4s',len(raw),b'JSON')+raw+struct.pack('<I4s',len(binary),b'BIN\0')+binary).decode()


def check(page,browser):
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as profile, contextlib.chdir(profile),chrome(browser) as api:
        open_page(api,page.as_uri()+'?flintProbe&flintQuality=fixed')
        api.evaluate("""flintViewer.setView([20,1,4],[20,1,0]);
          window.measure=async(data,progressiveTextures)=>{
            const bytes=Uint8Array.from(atob(data),v=>v.charCodeAt(0));
            const mesh=await flintViewer.loadModel(bytes,{fitSize:2,position:[20,1,0],progressiveTextures});
            await mesh.detailReady;
            const canvas=document.querySelector('canvas');
            const samples=await new Promise(resolve=>canvas.addEventListener('flint-rendered',()=>{
              const dest=document.createElement('canvas');dest.width=canvas.width;dest.height=canvas.height;
              const ctx=dest.getContext('2d');ctx.drawImage(canvas,0,0);
              const sample=x=>ctx.getImageData(dest.width/2+x*dest.height*.08,dest.height/2,1,1).data[0];
              resolve([sample(-1),sample(1)]);
            },{once:true}));
            mesh.remove();return samples;
          }""")
        for progressive in (False,True):
            def pixels(strength,red=0,uv=1):
                return api.evaluate('measure('+json.dumps(fixture(strength,red,uv))+','+json.dumps(progressive)+')')
            plain=pixels(None)
            assert plain==pixels(None,255)==pixels(0),('MR red or zero-strength AO changed color',plain)
            full=pixels(1);half=pixels(.5);uv0=pixels(1,uv=0)
            dark=min(range(2),key=lambda i:full[i]);light=1-dark
            assert full[dark]<half[dark]<plain[dark] and full[light]==half[light]==plain[light],(plain,half,full)
            assert uv0==[full[dark],full[dark]],(uv0,full)
            print('Progressive' if progressive else 'Immediate', 'AO levels and UV selection:',plain,half,full,uv0)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('page',type=Path);p.add_argument('--browser',default='/usr/bin/google-chrome')
    args=p.parse_args();check(args.page.resolve(),args.browser)
