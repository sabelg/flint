"""128 evenly spaced samples from each original 4096-step translation trace."""
import json, math, random
rng=random.Random(12304)
paths={key:[] for key in ('still','pan','orbit-offset','cuts')}
for i in range(4096):
    u=i*math.tau/4096
    cut=[rng.uniform(-4,4) for _ in range(3)]
    if i%32==0:
        paths['still'].append([0,0,0])
        paths['pan'].append([6*math.sin(u),0,0])
        paths['orbit-offset'].append([4*math.sin(u),3*math.cos(u),-3*math.sin(2*u)])
        paths['cuts'].append(cut)
paths['look-at']=paths['still']
paths['turn-zoom']=paths['still']
print(json.dumps(paths))
