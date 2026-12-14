"""Prepare the Fountain-P11 positive control."""
import concurrent.futures
import hashlib
import json
import urllib.request
from pathlib import Path

from PIL import Image

from controls_sfm import OUT, write_json

REV = "348a981ef51112e9848acfb20004f4ed6fbc6ce3"
SOURCE = f"https://raw.githubusercontent.com/openMVG/SfM_quality_evaluation/{REV}/Benchmarking_Camera_Calibration_2008/fountain-P11"


def fountain():
    out=OUT/"fountain"; images=out/"images";orig=out/"originals"
    orig.mkdir(parents=True,exist_ok=True);images.mkdir(exist_ok=True)
    def get(i):
        name=f"{i:04d}.jpg";src=orig/name;url=SOURCE+"/images/"+name
        if not src.exists():
            with urllib.request.urlopen(url,timeout=60) as r: body=r.read()
            Image.open(__import__("io").BytesIO(body)).verify()
            src.write_bytes(body)
        with Image.open(src) as im:
            im.thumbnail((1280,1280)); im.save(images/name,quality=95)
        return {"name":name,"url":url,"sha256":hashlib.sha256(src.read_bytes()).hexdigest()}
    with concurrent.futures.ThreadPoolExecutor(max_workers=3) as exe:inputs=list(exe.map(get,range(11)))
    write_json(out/"meta.json",{"source":SOURCE,"attribution":"C. Strecha et al., CVPR 2008, fountain-P11 camera calibration benchmark. Private local evaluation only.","inputs":inputs})


if __name__ == '__main__':
    fountain()
