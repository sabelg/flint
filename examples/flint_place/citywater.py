"""Rivers, creeks, ponds and footbridges where the City drew them (citymap.py): the water layer of the ground maps, the bed of the creeks in the ground, missing footbridges.
python citywater.py PLACE [look]   (after cityground.py, before rebuild.sh; can run again)
Our own water stays where the City drew none, unless it is the same creek beside its true bed or PLACE/nowater.txt says that nothing is there (x z reach)."""
import sys, os, json, struct, zlib, shutil, subprocess, numpy as np, cv2
from scipy import ndimage as nd
P = sys.argv[1]; C = json.load(open(f'{P}/place.json')); W, D = C['wide'], C['deep']; V = f'{P}/raw/city/v/'; Z = np.load(f'{P}/raster.npz'); big = (D * 2, W * 2); old = np.unpackbits(Z['water'])[:big[0] * big[1]].reshape(big)
def fill(f, keep):
    m = np.zeros(big, 'u1')
    for q in json.load(open(V + f)):
        if keep(q['a'].get('LAYER')):
            pp = [np.round((np.array(p)[:, :2] * 2 - .5) * 16).astype('i4') for p in q['p'] if len(p) > 3]
            if pp: t = np.zeros((1, 1)); x0, z0 = np.min([p.min(0) for p in pp], 0) // 16 - 1; x1, z1 = np.max([p.max(0) for p in pp], 0) // 16 + 2; x0, z0, x1, z1 = max(0, x0), max(0, z0), min(big[1], x1), min(big[0], z1)
            if not pp or x1 <= x0 or z1 <= z0: continue
            t = np.zeros((z1 - z0, x1 - x0), 'u1'); cv2.fillPoly(t, [p - np.int32([x0 * 16, z0 * 16]) for p in pp], 1, shift=4); m[z0:z1, x0:x1] |= t
    return m
flow = fill('water.json', lambda l: l in ('WATER_RIVER', 'WATER_STREAM', 'WATER_CANAL')); pond = fill('water.json', lambda l: l not in ('WATER_RIVER', 'WATER_STREAM', 'WATER_CANAL')); city = flow | pond
ditch = np.zeros(big, 'u1'); [cv2.polylines(ditch, [np.int32(np.array(p)[:, :2] * 2)], False, 1, 9) for q in json.load(open(V + 'ditches.json')) for p in q['p'] if len(p) > 1]
near = lambda m, r: cv2.distanceTransform(1 - m, cv2.DIST_L2, 5) < r * 2
fat = cv2.morphologyEx(old, cv2.MORPH_OPEN, np.ones((9, 9), 'u1')); lb, n = nd.label(fat); on = nd.mean(pond, lb, range(1, n + 1)); lake = cv2.dilate(np.uint8(np.r_[False, np.array(on) > .35][lb]), np.ones((7, 7), 'u1'))  # a pond of ours that the City drew too: its shore counts
same = old & (1 - city) & (near(flow, 15) & (1 - ditch) | near(pond, 6) | (lake > 0)).astype('u1'); rest = old & (1 - city) & (1 - same)
for l in open(f'{P}/nowater.txt') if os.path.exists(f'{P}/nowater.txt') else []:
    q = l.split('%')[0].split()
    if len(q) > 2: x, z, r = map(float, q[:3]); lb, n = nd.label(rest[(a := max(0, int((z - r) * 2))):int((z + r) * 2), (b := max(0, int((x - r) * 2))):int((x + r) * 2)]); rest[a:int((z + r) * 2), b:int((x + r) * 2)][lb > 0] = 0
lb, n = nd.label(rest); s = nd.sum(rest, lb, range(1, n + 1)); small = np.r_[True, s < 60]; rest[small[lb]] = 0; new = city | rest
print('water: City', int(city.sum() / 4), 'm2, ours moved to it', int(same.sum() / 4), 'ours kept', int(rest.sum() / 4))
if 'look' in sys.argv:
    fat = cv2.morphologyEx(rest, cv2.MORPH_OPEN, np.ones((9, 9), 'u1')); lb, n = nd.label(fat); s = nd.sum(fat, lb, range(1, n + 1)) / 4; ce = nd.center_of_mass(fat, lb, range(1, n + 1)); print('ponds only we have', [(round(ce[i][1] / 2), round(ce[i][0] / 2), int(s[i])) for i in np.argsort(-s) if s[i] > 40]); sys.exit()
def sdf(m, lim=8.): q = (np.minimum(cv2.distanceTransform(m, cv2.DIST_L2, 5), 99) - np.minimum(cv2.distanceTransform(1 - m, cv2.DIST_L2, 5), 99)) / 2; return np.uint8(np.clip(np.round(cv2.resize(q, (W, D), interpolation=cv2.INTER_AREA) * 127 / lim + 128), 0, 255))
v = sdf(new); d = v.copy(); d[:, 1:] -= v[:, :-1]; z = zlib.compress(d.tobytes(), 9)
def load(F):
    b = open(F, 'rb').read(); n = struct.unpack_from('<I', b)[0]; H = [struct.unpack_from('<II', b, 4 + i * 8) for i in range(n)]; p = 4 + n * 8; o = []
    for h in H: o.append(b[p:p + h[1]]); p += h[1]
    return H, o
def save(F, H, o): open(F, 'wb').write(struct.pack('<I', len(o)) + b''.join(struct.pack('<II', *h) for h in H) + b''.join(o))
# golf: fairways, greens, tees and bunkers as the City drew them; a bunker only where the air photo shows sand
GF = json.load(open(V + 'fairways.json')); ph = np.load(f'{P}/photo.npy', mmap_mode='r'); golf = {}; sands = [0, 0]
for t in ('fairway', 'tee', 'green', 'sand'):
    m = np.zeros((D, W), 'u1')
    for q in GF:
        if q['a'].get('TYPE') != t: continue
        pp = [np.int32(np.round((np.array(p)[:, :2] - .5) * 16)) for p in q['p'] if len(p) > 3]
        if not pp: continue
        k = np.zeros((D, W), 'u1') if t == 'sand' else m; cv2.fillPoly(k, pp, 1, shift=4)
        if t == 'sand':
            z_, x_ = np.nonzero(k)
            if len(x_) and z_.max() * 2 < ph.shape[0]:
                c_ = np.asarray(ph[z_.min() * 2:z_.max() * 2 + 2:2, x_.min() * 2:x_.max() * 2 + 2:2])[:, :, :3][k[z_.min():z_.max() + 1, x_.min():x_.max() + 1] > 0].astype(float); ok = np.median(c_[:, 1] - c_[:, 2]) < 9 and np.median(c_) > 105; sands[not ok] += 1
                if ok: m |= k
    golf[t] = m > 0
gd = cv2.distanceTransform(np.uint8(~golf['fairway']), cv2.DIST_L2, 5) < 28; print('bunkers with sand', sands[0], 'grown over', sands[1])
def course(c):
    n = c.copy(); n[(c == 3) & gd & ~golf['fairway']] = 2; soft = np.isin(n, (0, 1, 2, 3, 6, 7, 8)); n[soft & golf['fairway']] = 3; n[soft & (golf['tee'] | golf['green'])] = 4; n[np.isin(n, (0, 1, 2, 3, 4, 6, 7, 8)) & golf['sand']] = 5; return n
for F in (f'{P}/near_drives.bin', f'{P}/near_base.bin', f'{P}/web/near.bin'):
    H, o = load(F); a = np.cumsum(np.frombuffer(zlib.decompress(o[5]), 'u1').reshape(D, W), axis=1, dtype='u1'); print(F, 'water cells changed', int(((a > 128) != (v > 128)).sum())); H[5] = (W * D, len(z)); o[5] = z; c = np.frombuffer(zlib.decompress(o[4]), 'u1').reshape(D, W); n = course(c); print('  golf cells changed', int((n != c).sum())); zc = zlib.compress(n.tobytes(), 9); H[4] = (W * D, len(zc)); o[4] = zc; save(F, H, o)
# the bed: the old one is filled, the new one sinks as far
L0, L1 = f'{P}/land_first.bin', f'{P}/land0.bin'; os.path.exists(L0) or shutil.copy(L1, L0); J = json.load(open(f'{P}/web/world.json')); S = J['scale']; H, o = load(L0); q = [np.frombuffer(zlib.decompress(x), 'u1') for x in o]; d = (q[0].astype('u4') | (q[1].astype('u4') << 8)).reshape(D // 2, W // 2).astype('u2'); d[:, 0] = np.cumsum(d[:, 0], dtype='u2'); h = np.cumsum(d, axis=1, dtype='u2').astype('f8')
bed = lambda m: cv2.resize(.55 * nd.gaussian_filter(np.clip(cv2.resize(m.astype('f4'), (W, D), interpolation=cv2.INTER_AREA) * 1.4 - .3, 0, 1), 1.), (W // 2, D // 2), interpolation=cv2.INTER_AREA)
h2 = np.clip(np.round(h + (bed(old) - bed(new)) / S), 0, 65535).astype('i4'); e = h2.copy(); e[:, 1:] -= h2[:, :-1]; e[1:, 0] -= h2[:-1, 0]; e = np.uint16(e & 65535); z = [zlib.compress(np.uint8(q).tobytes(), 9) for q in (e & 255, e >> 8)]; save(L1, [(e.size, len(q)) for q in z], z); print('ground changed at', int((np.abs(h2 - h) * S > .05).sum()), 'cells'); subprocess.run([sys.executable, 'river.py', P], check=True)
# footbridges the City drew and we lack
def middle(p):  # the line along a narrow shape
    import shapely
    g = shapely.make_valid(shapely.Polygon(p)); r = np.array(shapely.minimum_rotated_rectangle(g).exterior.coords); a, b = r[1] - r[0], r[2] - r[1]; long, wide = (a, b) if np.hypot(*a) > np.hypot(*b) else (b, a); L = np.hypot(*long); t = long / L; c = r[:4].mean(0); k = max(2, int(L / 5) + 1); o = []
    for u in np.linspace(-L / 2 + .15, L / 2 - .15, k):
        x = shapely.intersection(g, shapely.LineString([c + t * u + np.array([-t[1], t[0]]) * 9, c + t * u - np.array([-t[1], t[0]]) * 9]))
        if not x.is_empty: o.append([round(v, 2) for v in x.centroid.coords[0]])
    return o, L, g.area / L
import shapely
for F in (f'{P}/world_base.json', f'{P}/world_first.json', f'{P}/web/world.json'):
    J = json.load(open(F)); J['bridges'] = [b for b in J['bridges'] if not b.get('city')]; B = [shapely.LineString(b['p']) for b in J['bridges']]; n = 0
    for q in json.load(open(V + 'bridges.json')):
        for p in q['p']:
            m, L, w = middle(np.array(p)[:, :2])
            if L < 3 or w > 6 or min(b.distance(shapely.LineString(m)) for b in B) < 3: continue
            J['bridges'].append(dict(w=round(w + .4, 1), p=m, city=1)); n += 1
    json.dump(J, open(F, 'w'), separators=(',', ':'), ensure_ascii=False)
print('footbridges added', n, [(b['p'][0], b['w']) for b in J['bridges'] if b.get('city')])
