"""Generate repeatable material samples for the inferred, free-orbit raft."""
from pathlib import Path
import numpy as np
from PIL import Image

def atlas():
    n=256
    y,x=np.mgrid[0:n,0:n]/n
    rng=np.random.default_rng(35)
    def strands(frequency, bend):
        phase=x+bend*np.sin(2*np.pi*y)+.002*np.cos(6*np.pi*y)
        return (np.cos(2*np.pi*frequency*phase)+.4*np.cos(2*np.pi*(frequency*2)*phase))/1.4
    coarse=rng.normal(size=(32,32))
    patch=Image.fromarray(np.uint8(np.clip(128+29*coarse,0,255))).resize((n,n),Image.Resampling.BICUBIC)
    cloud=(np.asarray(patch).astype(float)-128)/29
    noise=rng.normal(size=(n,n))
    weave=np.sin(x*2*np.pi*57)*np.cos(y*2*np.pi*49)
    bamboo=7*cloud+6*strands(30,.003)+4*strands(61,.002)+3*noise
    reed=11*cloud+17*strands(34,.008)+8*strands(76,.011)+3*noise
    straw=9*cloud+23*strands(51,.015)+7*strands(81,.008)+4*noise
    feather=2*cloud+5*np.cos(2*np.pi*(28*y-20*abs(x-.5)))+6*np.exp(-((x-.5)/.02)**2)
    recipes=[((171,159,124),bamboo),((155,123,78),reed),((108,88,71),straw),
             ((116,91,63),15*weave+8*cloud+5*noise),((39,45,57),4*weave+3*cloud+3*noise),
             ((38,39,46),feather),((153,119,77),10*cloud+4*noise),
             ((126,99,65),7*cloud+7*strands(43,.012)),((130,108,82),6*cloud+3*noise)]
    result=Image.new('RGB',(n*3,n*3))
    for i,(rgb,pattern) in enumerate(recipes):
        tile=np.asarray(rgb)[None,None,:]+pattern[:,:,None]
        result.paste(Image.fromarray(np.uint8(np.clip(tile,0,255))),(i%3*n,i//3*n))
    return result
if __name__=='__main__':atlas().save(Path(__file__).with_name('craft-atlas.png'))
