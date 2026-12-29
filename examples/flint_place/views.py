"""Turn /tmp/v.txt (x z nx nz distance pitch [js] per line) into the STEPS of shots.py. Used by look9.sh."""
import math
L=[l.split() for l in open('/tmp/v.txt') if l.strip()]; out=[]
for i,l in enumerate(L,1):
    js=' '.join(l[6:]); x,z,nx,nz,d,p=map(float,l[:6])
    if d==0: yaw=math.atan2(nx,-nz); q=(x,z)   # stand here, look along nx nz
    else: h=math.hypot(nx,nz); nx/=h; nz/=h; yaw=math.atan2(-nx,nz); q=(x+nx*d,z+nz*d)
    out.append(f"m{i}|{js}PLACE.roam('walk',{q[0]:.1f},{q[1]:.1f},{yaw:.3f});PLACE.look({yaw:.3f},{p})|{3 if i>1 else 5}")
print(';;'.join(out))
