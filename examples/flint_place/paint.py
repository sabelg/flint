"""python3 paint.py PLACE : walls and shop fronts in the colours that people's photographs show.
PLACE/paint.txt : name | x z reach | wall kind | wall colour | trim colour | a (0-1: over .5 a dark wood wall gets a stone foot) | windows (0 plain, .4 three-part, .6 round, .9 wide; boards: over .5 shutters)
PLACE/looks.txt : shop | posts | name board | letters | cloth awning. `!` in front of a shop: it lives in a cottage, no shop window, only the hanging sign."""
import sys, json, re, os, math, shutil, struct, zlib, numpy as np, town_io as t
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
P = sys.argv[1]; F = f'{P}/web/build.bin'; O = f'{P}/build_plain.bin'; W, V, ii, pos, T, b = t.load(P)
if (V['q'][:, 0] & 64).any(): shutil.copy(O, F); W, V, ii, pos, T, b = t.load(P)
else: shutil.copy(F, O)
KIND = dict(brick=0, stone=1, lodge=2, boards=3, wood=4, log=5, plaster=6); tri = ii.reshape(-1, 3); tile = np.searchsorted([q[3] for q in W['tiles']], np.arange(0, len(ii), 3), 'right') - 1; tri = tri + np.array([q[2] for q in W['tiles']])[tile][:, None]; e = np.r_[tri[:, :2], tri[:, 1:]]; nc, lab = connected_components(coo_matrix((np.ones(len(e), 'u1'), (e[:, 0], e[:, 1])), (len(V),) * 2), directed=False)
cnt = np.bincount(lab, minlength=nc); C = np.stack([np.bincount(lab, pos[:, k], nc) / cnt for k in (0, 2)], 1)[lab]; up = (V['q'][:, 0] < 8); S = [q for q in open(f'{P}/paint.txt') if q.strip() and q[0] not in '#*']; out = []
for ln in S:
    q = [v.strip() for v in ln.split('|')]; x, z, r = map(float, q[1].split());
    if q[2] == 'gone':  # taken away: something better stands there
        k = np.hypot(C[:, 0] - x, C[:, 1] - z) < r; V['p'][k] = V['p'][np.nonzero(k)[0][0]]; up &= ~k; E_ = W['extra']; E_['roof'] = [v for v in E_.get('roof', []) if math.hypot(v[0] - x, v[2] - z) > r]; E_['balc'] = [v for v in E_.get('balc', []) if math.hypot(v[1] - x, v[2] - z) > r]; print(q[0], 'taken away', int(k.sum()), 'points'); continue
    d = np.hypot(C[:, 0] - x, C[:, 1] - z); d[~up] = 1e9; j = int(np.argmin(d)); k = up & ((V['q'][:, 1] == V['q'][j, 1]) | (q[2][-1] == '+')) & (d < r); st = V['q'][j, 0] if q[2] == '-' else KIND[q[2].rstrip('+')]; i = len(out); out.append([q[3], float(q[5]), q[4], float(q[6])]); V['q'][k, 0] = 64 | st; V['q'][k, 1] = i; up &= ~k; print(f'{q[0]:28s} walls {len(np.unique(lab[k])):3d}  nearest {d[j]:.1f} m')
TY = [q.strip().lstrip('*').split('|') for q in open(f'{P}/paint.txt') if q[0] == '*']; core = up & (V['q'][:, 0] < 3) & (np.hypot(C[:, 0] - 4100, C[:, 1] - 3450) < 520); n0 = len(out); out += [[q[2].strip(), float(q[4]), q[3].strip(), float(q[5])] for q in TY]; m_ = 0  # every other downtown front wears one of the usual coats
if TY:
    g = V['q'][:, 1].astype('i8') * 7919 + (C[:, 0] // 48).astype('i8') * 0 ; own_ = np.array([v * 2654435761 % 4294967296 // 65536 % len(TY) for v in g[core].tolist()]); V['q'][core, 1] = n0 + own_; V['q'][core, 0] = 64 | np.array([KIND[q[1].strip()] for q in TY])[own_]; m_ = len(np.unique(lab[core]))
if TY:  # where no shop with a name is near, the ground floor is an ordinary wall with windows, and there is no shop front
    from scipy.spatial import cKDTree
    NS = np.array([[s_[1], s_[3]] for s_ in W['signs'] if s_[0] and s_[7] != 8]); KT = cKDTree(NS); quiet = core & (KT.query(C)[0] > 27); V['q'][quiet, 1] += len(TY); out += [[*o_[:3], o_[3] + 2] for o_ in out[n0:n0 + len(TY)]]
    a_ = len(W['signs']); W['signs'] = [s_ for s_ in W['signs'] if s_[0] or KT.query([s_[1], s_[3]])[0] < 27]; print('quiet walls', len(np.unique(lab[quiet])), 'shop fronts taken away', a_ - len(W['signs']))
print('usual coats on', m_, 'walls'); assert len(out) <= 128
W['extra']['paint'] = out
HU = [m for m in re.findall(r"\['(\w+)', '#", open('player/hues.js').read())]; INK = dict(gold=0, cream=1, dark=2, red=3); AW = dict(none=0, black=1, cream=2, green=3, navy=4, red=5, wine=6, orange=7, sand=8, turq=9, yellow=10, brown=11, blackstripe=12, redstripe=13, greenstripe=14, grey=15); L = {}
for ln in open(f'{P}/looks.txt'):
    if ln.strip() and ln[0] != '#': q = [v.strip() for v in ln.split('|')]; L[q[0].lstrip('!=')] = q
for q in L.values(): assert q[1] in HU and q[2] in HU and q[3] in INK and q[4] in AW, q
n = 0; miss = set(L)
for s in W['signs']:
    q = L.get(s[0])
    if not q: continue
    miss.discard(s[0]); n += 1; dr = sum(map(ord, s[0])) % 4
    if q[0][0] == '!': s[9] = 1; s[8] = 48; continue
    if q[0][0] == '=': s[9] = 2
    if s[9] == 1: continue
    s[8] = 4096 + dr + (HU.index(q[1]) << 2) + (INK[q[3]] << 7) + (AW[q[4]] << 9) + (HU.index(q[2]) << 13)
# a wall is two triangles; where one half was measured lower than the other it came out flat, without windows
def halves():
    tr = ii.reshape(-1, 3); st = np.array([q[2] for q in W['tiles']]); tl = np.searchsorted([q[3] for q in W['tiles']], np.arange(0, len(ii), 3), 'right') - 1; tr = tr + st[tl][:, None]
    q = V['q'][tr[:, 0]].astype(int); n = V['n'][tr[:, 0]][:, :3].astype(int); p = pos[tr].round(1); i = np.nonzero((np.abs(n[:-1, 1]) < 40) & (n[:-1] == n[1:]).all(1) & (q[:-1, :3] == q[1:, :3]).all(1) & (q[:-1, 3] != q[1:, 3]) & (np.maximum(q[:-1, 3], q[1:, 3]) < 255) & ((q[:-1, 0] & 63) < 8))[0]
    i = [j for j in i if sum((p[j, k] == p[j + 1, m]).all() for k in range(3) for m in range(3)) == 2]
    for j in i: V['q'][tr[j:j + 2].ravel(), 3] = max(q[j, 3], q[j + 1, 3])
    k = np.nonzero((np.abs(n[:-1, 1]) < 40) & (n[:-1] == n[1:]).all(1) & (q[:-1, 2] == q[1:, 2]) & (q[:-1, 0] & 64 > 0) & (q[1:, 0] & 64 > 0) & (q[:-1, 1] != q[1:, 1]))[0]; two = 0
    for j in k:
        if sum((p[j, a] == p[j + 1, c]).all() for a in range(3) for c in range(3)) == 2: s_ = j if q[j, 1] < q[j + 1, 1] else j + 1; V['q'][tr[j:j + 2].ravel(), 0] = q[s_, 0]; V['q'][tr[j:j + 2].ravel(), 1] = q[s_, 1]; two += 1
    print('walls of two colours', two)
    print('walls made whole', len(i))
halves()
t.save(P, V, b); json.dump(W, open(f'{P}/web/world.json', 'w'), separators=(',', ':')); print('buildings painted', len(out), 'shops dressed', n, 'not found', sorted(miss))
