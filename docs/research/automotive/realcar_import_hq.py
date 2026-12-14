"""Reproduce capture 2024_09_26_09_10_53 from the official HQ200 ZIP (one vehicle)."""
import hashlib
import json
import pathlib
import struct
import subprocess
import zlib

ARCHIVE = 'https://drive.usercontent.google.com/download?export=download&confirm=t&id=1OdLv3_tJeO4fQa6rPaR8fxfVqLHMloqN'
ID = '2024_09_26_09_10_53'
ROOT = pathlib.Path.cwd() / 'experiments' / 'realcar'
# ZIP64 central directory offset verified against end-of-central-directory.
INDEX = 50290699907

def fetch(job):
    start, size, target = job
    if target.is_file() and target.stat().st_size==size: return
    tmp=target.with_suffix('.partial')
    for attempt in range(5):
        result=subprocess.run(['curl','-fsSL','--max-time','180','--retry','2','--range',f'{start}-{start+size-1}','--max-filesize',str(size),ARCHIVE,'-o',str(tmp)])
        if result.returncode==0 and tmp.stat().st_size==size:
            tmp.replace(target)
            return
    raise IOError(f'Unsuccessful range {start}/{size}')

def main():
    manifest=json.loads(pathlib.Path(__file__).with_name('capture.json').read_text())
    cache=ROOT/'range-cache'; cache.mkdir(parents=True,exist_ok=True)
    index=cache/'index'; fetch((INDEX,400000,index))
    if hashlib.sha256(index.read_bytes()).hexdigest()!=manifest['expected']['index']['sha256']:
        raise ValueError('HQ200 index digest mismatch, check upstream version or clear corrupt range-cache/index')
    data=index.read_bytes(); pos=0; members=[]
    while data[pos:pos+4]==b'PK\x01\x02':
        row=struct.unpack_from('<4s6H3L5H2L',data,pos)
        n,e,c=row[10:13]
        name=data[pos+46:pos+46+n].decode(); pos+=46+n+e+c
        if ID in name and not name.endswith('/'): members.append((row[-1],row[8],row[7],row[4],pathlib.PurePosixPath(name).name))
        elif members:break
    if len(members)!=2963: raise ValueError('Archive index changed')
    end=row[-1]
    if end!=manifest['expected']['whole.tmp']['bytes']:
        raise ValueError('Unexpected capture range size')
    whole=cache/'whole.tmp'
    if not whole.exists() or whole.stat().st_size!=end:
        fetch((0,end,whole))
    with whole.open('rb') as stream:
        if hashlib.file_digest(stream,'sha256').hexdigest()!=manifest['expected']['whole.tmp']['sha256']:
            raise ValueError('HQ200 capture digest mismatch, check upstream or clear corrupt range-cache/whole.tmp')
    out=ROOT/ID; out.mkdir(exist_ok=True)
    with open(whole,'rb') as f:
        for off,comp,crc,method,name in members:
            f.seek(off); header=struct.unpack('<4s5H3L2H',f.read(30))
            if header[0]!=b'PK\x03\x04':raise ValueError('invalid local header')
            f.seek(sum(header[-2:]),1); payload=f.read(comp)
            raw=zlib.decompress(payload,-15) if method==8 else payload
            if zlib.crc32(raw)!=crc:raise ValueError(name)
            (out/name).write_bytes(raw)
    print(out, len(members), end, flush=True)
if __name__=='__main__':main()
