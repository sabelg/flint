"""The town's real buses: python buses.py PLACE -> PLACE/web/buses.json from the open timetable of the bus company (RFTA, GTFS): lines on the map in the lane where a bus drives, stops with names, and every trip of a weekday, a Saturday and a Sunday."""
import sys, json, zipfile, csv, io, math, datetime, collections, numpy as np
from pyproj import Transformer
from scipy.spatial import cKDTree
P = sys.argv[1]; C = json.load(open(f'{P}/place.json')); W = json.load(open(f'{P}/web/world.json')); F = C['unit']; w, d = W['wide'], W['deep']; z_ = zipfile.ZipFile(f'{P}/raw/gtfs/rfta.zip'); R = lambda n: list(csv.DictReader(io.TextIOWrapper(z_.open(n), 'utf-8-sig')))
tr = Transformer.from_crs(4326, C['crs'], always_xy=True)
def xy(lon, lat): X, Y = tr.transform(lon, lat); return (np.asarray(X) - C['x0']) * F, C['deep'] - (np.asarray(Y) - C['y0']) * F
SH = collections.defaultdict(list)
for q in R('shapes.txt'): SH[q['shape_id']].append((int(q['shape_pt_sequence']), float(q['shape_pt_lon']), float(q['shape_pt_lat'])))
ST = {q['stop_id']: (q['stop_name'], *map(float, xy(float(q['stop_lon']), float(q['stop_lat'])))) for q in R('stops.txt')}; T = {q['trip_id']: q for q in R('trips.txt')}; TM = collections.defaultdict(list); sec = lambda s: sum(int(a) * b for a, b in zip(s.split(':'), (3600, 60, 1)))
for q in R('stop_times.txt'):
    if q['arrival_time']: TM[q['trip_id']].append((int(q['stop_sequence']), q['stop_id'], sec(q['arrival_time']), sec(q['departure_time'])))
CAL = {q['service_id']: q for q in R('calendar.txt')}; EX = collections.defaultdict(dict)
for q in R('calendar_dates.txt'): EX[q['date']][q['service_id']] = q['exception_type']
def day(dt):
    n = dt.strftime('%A').lower(); s = dt.strftime('%Y%m%d'); S = {k for k, q in CAL.items() if q[n] == '1' and q['start_date'] <= s <= q['end_date']}; return (S | {k for k, v in EX[s].items() if v == '1'}) - {k for k, v in EX[s].items() if v == '2'}
days = [day(datetime.date(2027, 1, i)) for i in (13, 16, 17)]; print('services', [len(s) for s in days], [sum(q['service_id'] in s for q in T.values()) for s in days])
# streets as points with a direction
pt = []; seg = 2.5; BIG = ('trunk', 'primary', 'secondary'); TL = json.load(open(f'{P}/town.json'))['lanes']; S_ = [(n, p, 0, 9.2) for n, p in W['streets'] if not any(e in n for e in ('Trail', 'Path', 'Bike', 'Mall'))] + [('', q['p'], 1 if q['one'] else 0, q['w']) for q in TL if not q['name'] and q['kind'] not in ('trail', 'track')]
for n, p, one, wd in S_:
    p = np.reshape(p, (-1, 2)).astype(float); main = 'Main Street' in n
    for a, b in zip(p[:-1], p[1:]):
        L = np.hypot(*(b - a))
        if L < .1: continue
        for k in range(max(1, int(L / seg))): q = a + (b - a) * (k + .5) / max(1, int(L / seg)); pt.append((*q, *((b - a) / L), main, 0, one, wd))
# Highway 82 has no name on the map: its pieces joined into long one-way and two-way lines, for the traffic
H = [[1 if q['one'] else 0, np.reshape(q['p'], (-1, 2)).astype(float)] for q in TL if not q['name'] and q['kind'].split('_')[0] in BIG]; go = True
while go:
    go = False
    for i in range(len(H)):
        for j in range(len(H)):
            if i == j or H[i][0] != H[j][0]: continue
            a, b = H[i][1], H[j][1]
            if np.hypot(*(a[0] - a[-1])) < 3 or np.hypot(*(b[0] - b[-1])) < 3: continue
            if not H[i][0]:
                if np.hypot(*(a[-1] - b[-1])) < 2: b = b[::-1]
                elif np.hypot(*(a[0] - b[0])) < 2: a = a[::-1]
            if np.hypot(*(a[-1] - b[0])) > 2: continue
            u, v = a[-1] - a[-2], b[1] - b[0]
            if u @ v < .3 * np.hypot(*u) * np.hypot(*v): continue
            H[i][1] = np.r_[a, b[1:]]; H.pop(j); go = True; break
        if go: break
HW = []
for one, p in H:
    L = np.r_[0, np.cumsum(np.hypot(*np.diff(p, axis=0).T))]
    if L[-1] < 60: continue
    s = np.linspace(0, L[-1], max(2, int(L[-1] / 24) + 1)); HW.append([one, *[round(float(c), 1) for c in np.c_[np.interp(s, L, p[:, 0]), np.interp(s, L, p[:, 1])].ravel()]])
print('highway lines', len(HW), [round(len(h) * 12) for h in HW])
pt = np.array(pt); pt = pt[pt[:, 5] == 0]; tree = cKDTree(pt[:, :2]); mn = (W['extra'] or {}).get('main')
def lane(S):
    x, z = xy(np.array([q[1] for q in S]), np.array([q[2] for q in S])); p = np.c_[x, z]; L = np.r_[0, np.cumsum(np.hypot(*np.diff(p, axis=0).T))]; L, k = np.unique(L, return_index=True); p = p[k]; s = np.arange(0, L[-1], 4.); p = np.c_[np.interp(s, L, p[:, 0]), np.interp(s, L, p[:, 1])]
    ins = (p[:, 0] > 8) & (p[:, 0] < w - 8) & (p[:, 1] > 8) & (p[:, 1] < d - 8)
    if ins.sum() < 20: return None
    t = np.gradient(p, axis=0); t /= np.maximum(np.hypot(*t.T), 1e-6)[:, None]; o = np.zeros((len(p), 2)); hit = np.zeros(len(p), bool)
    for i in np.nonzero(ins)[0]:
        j = np.array(tree.query_ball_point(p[i], 16))
        if not len(j): continue
        c = pt[j, 2:4] @ t[i]; c = np.where(pt[j, 6] > 0, c, np.abs(c)); j = j[c > .82]
        if not len(j): continue
        q = pt[j[np.argmin(np.hypot(*(pt[j, :2] - p[i]).T))]]; f = q[2:4] * np.sign(q[2:4] @ t[i]); side = q[7] / 4 if q[6] else 1.9
        if q[4] and mn and mn['x'][0] < q[0] < mn['x'][1]: side = (mn['e'] if f[0] > 0 else mn['w'])[1]
        m = p[i] + (-(p[i] - q[:2]) @ np.array([-f[1], f[0]]) + side) * np.array([-f[1], f[0]]); o[i] = m - p[i]; hit[i] = True
    k = np.nonzero(hit)[0]
    if len(k) < 10: return None
    for a in (0, 1): o[:, a] = np.interp(np.arange(len(p)), k, o[k, a])
    g = np.exp(-.5 * (np.arange(-6, 7) / 2.) ** 2); g /= g.sum(); o = np.stack([np.convolve(np.pad(o[:, a], 6, 'edge'), g, 'valid') for a in (0, 1)], 1); q = p + o; q = np.stack([np.convolve(np.pad(q[:, a], 1, 'edge'), [.25, .5, .25], 'valid') for a in (0, 1)], 1); return p, q, s, ins, hit[ins].mean()
lines = {}; stops = {}; prof = {}; trips = [{}, {}, {}]; names = {q['route_id']: q['route_long_name'] for q in R('routes.txt')}; miss = []
for tid, q in T.items():
    D = [k for k, s in enumerate(days) if q['service_id'] in s]
    if not D or tid not in TM: continue
    sid = q['shape_id']
    if sid not in lines:
        r = lane(sorted(SH[sid])) if sid in SH else None
        if r is None: lines[sid] = None; continue
        p, l, s, ins, ok = r; e = np.r_[0, np.cumsum(np.hypot(*np.diff(l, axis=0).T))]; a, b = np.nonzero(ins)[0][[0, -1]]; lines[sid] = dict(id=len([v for v in lines.values() if v]), p=p, l=l, e=e, a=a, b=b, ins=ins, tree=None); miss.append((sid, round(float(ok), 2), int(ins.sum() * 4)))
    v = lines[sid]
    if v is None: continue
    tm = sorted(TM[tid]); key = (sid, tuple((e[1], e[2] - tm[0][2], e[3] - tm[0][2]) for e in tm))
    if key not in prof:
        pos = 0; P_ = []
        for _, st, a_, d_ in tm:
            n, x, z = ST[st]; dd = np.hypot(v['p'][pos:, 0] - x, v['p'][pos:, 1] - z); near = np.nonzero(dd < 45)[0]
            j = pos + (int(near[0] + np.argmin(dd[near[0]:near[0] + 25])) if len(near) else int(np.argmin(dd))); 
            if dd[j - pos] > 120: continue
            pos = j; P_.append((round(float(v['e'][j] - v['e'][v['a']]), 1), a_ - tm[0][2], max(d_, a_ + 8) - tm[0][2], st))
            if v['ins'][j]: stops.setdefault(st, [n, round(float(v['l'][j][0]), 1), round(float(v['l'][j][1]), 1), round(x, 1), round(z, 1)])
        prof[key] = None if len(P_) < 2 else (len([1 for e in prof.values() if e]), P_)
    if prof[key] is None: continue
    for k in D: trips[k][(prof[key][0], tm[0][2], q['route_id'], q['trip_headsign'])] = 1
sk = {k: i for i, k in enumerate(stops)}; L = sorted((v for v in lines.values() if v), key=lambda v: v['id']); rt = sorted(names)
def thin(p):  # few points on straights
    k = [0]
    for i in range(1, len(p) - 1):
        a, b = p[k[-1]], p[i + 1]; n = np.array([-(b - a)[1], (b - a)[0]]) / max(np.hypot(*(b - a)), 1e-6)
        if np.abs((p[k[-1]:i + 1] - a) @ n).max() > .10 or np.hypot(*(b - a)) > 90: k.append(i)
    return p[k + [len(p) - 1]]
heads = sorted({k[3] for t in trips for k in t}); J = dict(hwy=HW, lines=[[round(float(c), 1) for c in thin(v['l'][v['a']:v['b'] + 1]).ravel()] for v in L], stops=list(stops.values()), routes=[[r, names[r]] for r in rt], heads=heads, runs=[[lines[k[0]]['id'], [[s, a, b, sk.get(st, -1)] for s, a, b, st in v[1]]] for k, v in prof.items() if v], days=[sorted([s, a, rt.index(r), heads.index(h)] for a, s, r, h in t) for t in trips])
json.dump(J, open(f'{P}/web/buses.json', 'w'), separators=(',', ':'), ensure_ascii=False); import os
print('lines', len(L), 'stops', len(stops), 'profiles', len(J['runs']), 'trips', [len(t) for t in trips], 'kB', os.path.getsize(f'{P}/web/buses.json') // 1000); print(sorted(miss, key=lambda q: q[1])[:12]); print([s[0] for s in stops.values()][:70])
