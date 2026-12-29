# python3 tour.py SEED N X Z R : random spots on streets, looking along them -> STEPS for shots.py
import json,random,math,sys
S,N,X,Z,R=int(sys.argv[1]),int(sys.argv[2]),*map(float,sys.argv[3:6]); random.seed(S); L=[q for q in json.load(open('bench/lanes.json')) if q['n'] and q['k']!='trail']; o=[]
while len(o)<N:
    q=random.choice(L); i=random.randrange(len(q['p'])-1); a,b=q['p'][i],q['p'][i+1]; d=math.hypot(b[0]-a[0],b[1]-a[1]); f=random.random(); x,z=a[0]+(b[0]-a[0])*f,a[1]+(b[1]-a[1])*f
    if d<8 or math.hypot(x-X,z-Z)>R: continue
    t=math.atan2(b[0]-a[0],-(b[1]-a[1]))+random.choice((0,math.pi)); w=q['w']/2-1.0 if len(o)%2 else 1.5; x+=math.cos(t)*w; z+=math.sin(t)*w; n=len(o)+1
    o.append(f"m{n}|PLACE.roam('walk',{x:.1f},{z:.1f},{t:.2f});PLACE.look({t+(random.choice((-.7,.7)) if n%2==0 else 0):.2f},-.02)|1.3")
print(';;'.join(o))
