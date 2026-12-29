"""Parked cars where the County's 2025 air photo shows them. python realcars.py PLACE (after parking.py): the guessed cars on the streets that were looked at make way for realcars.txt (and realcars_town.txt downtown, where guessed cars stay only in spaces that a tree hides from the photograph)"""
import sys, json, struct, zlib, math, numpy as np
from scipy.spatial import cKDTree
P = sys.argv[1]; C = json.load(open(f'{P}/place.json')); W, D = C['wide'], C['deep']; J = json.load(open(f'{P}/web/world.json')); M = J['extra']['more']; R = np.array([[float(v) for v in l.split()] for l in [*open(f'{P}/realcars.txt'), *(open(f'{P}/realcars_lots.txt') if __import__('os').path.exists(f'{P}/realcars_lots.txt') else [])] if l[0] != '%'])
T = [l.split() for l in open(f'{P}/realcars_town.txt') if l[0] != '%']; TR = np.array([[float(v) for v in l] for l in T if l[0] != 't']); TH = np.array([[float(v) for v in l[1:]] for l in T if l[0] == 't'])
def load(f):
    b = open(f, 'rb').read(); n = struct.unpack_from('<I', b)[0]; p = 4 + n * 8; o = []
    for i in range(n): c = struct.unpack_from('<I', b, 8 + i * 8)[0]; o.append(zlib.decompress(b[p:p + c])); p += c
    return o
B = load(f'{P}/web/props.bin'); N = load(f'{P}/web/near.bin'); cov = np.frombuffer(N[4], 'u1').reshape(D, W); G = np.frombuffer(B[1], '<f4').reshape(-1, 4)
A = np.vstack([np.reshape([float(v) for v in l.split()], (-1, 2)) for l in open(f'{P}/realcars_streets.txt')]); near = cKDTree(A); mid = lambda x, z: 3840 < x < 4560 and 3180 < z < 3790
tr, th = cKDTree(TR[:, :2]), cKDTree(TH); town = lambda x, z: th.query((x, z))[0] < .6 and tr.query((x, z))[0] > 2.75
R = np.vstack([[q for q in R if tr.query(q[:2])[0] > 2.2], TR]); keep = np.array([town(x, z) if mid(x, z) else near.query((x, z))[0] > 13 and tr.query((x, z))[0] > 2.75 for x, z in G[:, :2]]); B[1] = G[keep].tobytes(); G = G[keep]
old = [c for c in M['cars'] if len(c) < 5]; real = cKDTree(R[:, :2]); n0 = len(old); old = [c for c in old if (town(*c[:2]) if mid(*c[:2]) else real.query(c[:2])[0] > 3.1 and tr.query(c[:2])[0] > 2.75)]; stay = cKDTree(np.vstack([G[:, :2], np.array([c[:2] for c in old])])); hard = cKDTree(np.array([q[:2] for k in ('signal', 'bench', 'pin', 'mail', 'charger', 'flag', 'art', 'busstop', 'trough', 'globe') for q in M.get(k, [])]))
no = np.array([q[:3] for q in M.get('nocar', []) if len(q) > 2]) # tents of the market, awnings over the street
def market(x, z):
    for x0, z0, x1, z1 in json.load(open(f'{P}/ground.json')).get('market', []):
        d = np.array([x1 - x0, z1 - z0]); t = min(1, max(0, ((x - x0) * d[0] + (z - z0) * d[1]) / (d @ d)))
        if math.hypot(x - x0 - d[0] * t, z - z0 - d[1] * t) < 9 and 7 < t * math.hypot(*d) < math.hypot(*d) - 7: return True
    return bool((np.hypot(no[:, 0] - x, no[:, 1] - z) < no[:, 2]).any())
road = np.cumsum(np.frombuffer(N[0], 'u1').reshape(D, W), axis=1, dtype='u1').astype('f4') * .063 - 128 * .063; zeb = np.frombuffer(B[0], '<f4').reshape(-1, 4)
def zebra(x, z): # a car at a crosswalk was waiting there, not parked
    dx, dz = x - zeb[:, 0], z - zeb[:, 1]; c, s = np.cos(zeb[:, 2]), np.sin(zeb[:, 2]); a, b = np.abs(dx * c + dz * s), np.abs(dz * c - dx * s); k = np.hypot(np.maximum(a - zeb[:, 3] / 2, 0), b); k2 = np.hypot(np.maximum(b - zeb[:, 3] / 2, 0), a); return min(k.min(), k2.min()) < (14 if road[int(z), int(x)] > 3.05 else 3.4) # far from the kerb: still in the queue
r = np.random.default_rng(9); out = []; lost = {}
for x, z, a, k in R:
    c, s = math.cos(a), math.sin(a); wall = any(cov[min(D - 1, max(0, int(z + s * u + c * v))), min(W - 1, max(0, int(x + c * u - s * v)))] == 13 for u in (-2.1, 0, 2.1) for v in (-.8, .8)); why = 'wall' if wall else 'market' if market(x, z) else 'crosswalk' if zebra(x, z) else 'another car' if stay.query((x, z))[0] < 2.6 else 'thing' if hard.query((x, z))[0] < 1.4 else ''
    if why: lost[why] = lost.get(why, 0) + 1; continue
    out.append([round(x, 2), round(z, 2), round(a, 3), 3072 + int(k), int(r.choice(4, p=(.46, .20, .20, .14)))])
M['cars'] = old + out; n = len(B); c_ = [zlib.compress(a, 9) for a in B]; open(f'{P}/web/props.bin', 'wb').write(struct.pack('<I', n) + b''.join(struct.pack('<II', len(a), len(c)) for a, c in zip(B, c_)) + b''.join(c_)); json.dump(J, open(f'{P}/web/world.json', 'w'), separators=(',', ':')); print('real cars', len(out), 'left out', lost, 'guessed cars gone', int((~keep).sum()) + n0 - len(old), 'still guessed', len(G) + len(old))
