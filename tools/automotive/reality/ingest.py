"""Import one authenticated Flint HQ capture, preserving its original JPEG bytes and ZIP clock."""
import hashlib,json,shutil,os,datetime,struct
from pathlib import Path
import cv2,numpy as np
from PIL import Image
from types import SimpleNamespace
from coverage import coverage

def sha(path):
    with path.open("rb") as stream:return hashlib.file_digest(stream,"sha256").hexdigest()

def stamps(cache):
    data=cache.read_bytes(); out={}; pos=0
    while data[pos:pos+4]==b'PK\x03\x04':
        header=struct.unpack_from('<4s5H3L2H',data,pos)
        n,e=header[-2:]
        name=Path(data[pos+30:pos+30+n].decode()).name
        t,d=header[4:6]
        if name and d:out[name]=datetime.datetime(1980+(d>>9),(d>>5)&15,d&31,t>>11,(t>>5)&63,(t&31)*2)
        pos+=30+n+e+header[7]
    return out

def run(raw,workspace,reference,cache):
    meta=json.loads((reference/'capture.json').read_text())
    assert raw.name==meta["id"] and sha(cache)==meta['expected']['whole.tmp']['sha256']
    times=stamps(cache)
    def save(p,dest):
        target=dest/p.name
        if not target.exists():
            shutil.copy2(p,target)
            if p.name in times:os.utime(target,(times[p.name].timestamp(),)*2)
        digest=sha(p)
        if sha(target)!=digest:raise ValueError("Existing file differs")
        return dict(path=str(target.relative_to(workspace)),sha256=digest,bytes=p.stat().st_size,zipTimeLocal=times[p.name].isoformat() if p.name in times else None)
    rows=[];seen=set();dirs=[]
    for i,p in enumerate(sorted(raw.glob('frame_*.jpg'))):
        uid=p.stem.split('_')[1]
        pose=p.with_suffix('.json')
        d=raw/f'depth_{uid}.png'; c=raw/f'conf_{uid}.png'
        dig=sha(p)
        if dig in seen:continue
        seen.add(dig)
        assert meta['photographs'][p.name]==dict(rgb_sha256=dig,pose_sha256=sha(pose))
        frame=json.loads(pose.read_text())
        with Image.open(p) as im:
            assert im.getexif().get(274,1)==1
            size=im.size
        hold=i%10==4
        pixels=cv2.imread(str(p),cv2.IMREAD_REDUCED_GRAYSCALE_2)
        center=np.asarray(frame['cameraPoseARFrame']).reshape(4,4)[:3,3]
        if not hold:dirs.append(SimpleNamespace(center=center))
        rows.append(dict(source=p.name,size=size,role="validation" if hold else "training",group="exterior-closed",image=save(p,workspace/'originals/exterior'),pose=save(pose,workspace/'derived/cameras'),depth=save(d,workspace/'derived/depth'),confidence=save(c,workspace/'derived/depth'),seconds=frame['time'],laplacianVariance=float(cv2.Laplacian(pixels,cv2.CV_32F).var()),clipped=float(((pixels<5)|(pixels>250)).mean())))
    report=dict(id=raw.name,subject="White Honda SUV, model year unverified",source=meta['source'],archive=meta['archive'],sha256=meta['expected']['whole.tmp']['sha256'],bytes=cache.stat().st_size,range=[0,cache.stat().st_size-1],license=meta['license'],terms="https://github.com/xiaobiaodu/3DRealCar_Toolkit",device=json.loads((raw/'info.json').read_text())['device'],timestampPolicy="Unzoned ZIP local clock and original ARKit times. No EXIF rewrite.",cameraSource="Registered device ARKit, OpenCV convention after Y and Z reversal",videos=0,training=len(dirs),heldOut=len(rows)-len(dirs),coverage=coverage(dirs,np.array([0.,0.,.42])),frames=rows)
    print({k:report[k] for k in ['training','heldOut','coverage']},len(times))
    with (workspace/'metadata/manifest.json').open('x') as out:json.dump(report,out,indent=2)
    shutil.copy2(reference/'APACHE-2.0.txt',workspace/'metadata')
    (workspace/'metadata/NOTICE.txt').write_text((reference/'NOTICE.txt').read_text().split("Changes by Flint")[0]+"Changes by Flint Automotive Reality. Calibrated depth fusion, segmentation, photographic texture projection and Gaussian optimization. No supplied mesh, atlas or external vehicle is used.\n")

if __name__=='__main__':
    import sys
    run(*map(Path,sys.argv[1:]))
