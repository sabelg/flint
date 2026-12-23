"""Step 2a: ground, ground cover, roads, water, buildings and trees as clean layers. python bake_land.py PLACE -> PLACE/land.npz, PLACE/town.json"""
import sys, os, json, math, numpy as np, cv2, rasterio
from scipy import ndimage as nd
from pyproj import Transformer
P = sys.argv[1]; C = json.load(open(f'{P}/place.json')); F = C['unit']; W, D = C['wide'], C['deep']; R = f'{P}/raw/'; S0 = round((C.get('base_y0', C['y0']) - C['y0']) * F); J0 = -((S0 + 1023) // 1024); NX, NY = -(-W // 1024), -(-(D - S0) // 1024) - J0; CUT = NY * 1024 - (-J0 * 1024 - S0) - D; say = lambda *a: print(*a, flush=True)


def mosaic(kind, n):
    """Tiles from the south-west, joined with north at the top."""
    out = np.full((NY * n, NX * n), np.nan, 'f4')
    for j in range(NY):
        for i in range(NX):
            try: a = rasterio.open(f'{R}{kind}_{i}_{j + J0}.tif').read(1).astype('f4')
            except Exception as e: say('no', kind, i, j, e); continue
            out[(NY - 1 - j) * n:(NY - j) * n, i * n:(i + 1) * n] = a[:n, :n]
    s = n / 1024; return out[int(CUT * s):int((CUT + D) * s), :int(W * s)]


g = mosaic('dtm', 1024); g[(g < 5000) | (g > 20000)] = np.nan; g *= F; e = mosaic('ned', 512); e[(e < 1000) | (e > 5000)] = np.nan; e = cv2.resize(e, (W, D), interpolation=cv2.INTER_CUBIC); bad = np.isnan(g); d = np.where(bad, 0, g - e); w = nd.gaussian_filter((~bad).astype('f4'), 12); off = nd.gaussian_filter(np.nan_to_num(d), 12) / np.maximum(w, 1e-3); med = np.nanmedian((g - e)[~bad]); say('city scan missing', bad.mean().round(3), 'height difference', med); G = np.where(bad, e + np.where(w > .02, off, med), g).astype('f4')
dt = mosaic('dtmh', 2048); ds = mosaic('dsm', 2048); no = (dt < 5000) | (ds < 5000) | np.isnan(dt) | np.isnan(ds); H = np.where(no, 0, np.clip((ds - dt) * F, 0, 60)).astype('f4'); del dt, ds; say('ground', float(np.nanmin(G)), float(np.nanmax(G)))
ph = np.zeros((NY * 2048, NX * 2048, 3), 'u1')
for j in range(NY):
    for i in range(NX):
        a_ = cv2.imread(f'{R}photo_{i}_{j + J0}.jpg')
        if a_ is not None: ph[(NY - 1 - j) * 2048:(NY - j) * 2048, i * 2048:(i + 1) * 2048] = a_
ph = ph[CUT * 2:(CUT + D) * 2, :W * 2].copy()
# ---- the map: metres east and south of the north-west corner
TF = Transformer.from_crs(4326, C['crs'], always_xy=True); O = json.load(open(R + 'osm.json'))['elements']


def line(geo): a = np.array([(p['lon'], p['lat']) for p in geo]); x, y = TF.transform(a[:, 0], a[:, 1]); return np.c_[(np.array(x) - C['x0']) * F, D - (np.array(y) - C['y0']) * F]


def rings(el):
    """Outer and inner outlines of an area."""
    if el['type'] == 'way': return [line(el['geometry'])], []
    parts = {'outer': [], 'inner': []}
    for m in el.get('members', []):
        if m['type'] == 'way' and m.get('geometry'): parts['inner' if m.get('role') == 'inner' else 'outer'].append(line(m['geometry']))
    for k in parts:
        todo, done = parts[k], []
        while todo:
            a = todo.pop()
            while np.hypot(*(a[0] - a[-1])) > .3:
                for q, b in enumerate(todo):
                    if np.hypot(*(b[0] - a[-1])) < .3: a = np.vstack([a, b[1:]]); todo.pop(q); break
                    if np.hypot(*(b[-1] - a[-1])) < .3: a = np.vstack([a, b[::-1][1:]]); todo.pop(q); break
                else: break
            done.append(a)
        parts[k] = done
    return parts['outer'], parts['inner']


S = 2; big = (D * S, W * S); fix = lambda a: np.int32(np.round(a * S * 16))
def area(M, el, v=1):
    o, i = rings(el)
    if len(i) == 0: cv2.fillPoly(M, [fix(a) for a in o if len(a) > 2], v, cv2.LINE_8, 4); return
    T = np.zeros_like(M); cv2.fillPoly(T, [fix(a) for a in o if len(a) > 2], 1, cv2.LINE_8, 4); cv2.fillPoly(T, [fix(a) for a in i if len(a) > 2], 0, cv2.LINE_8, 4); M[T > 0] = v
def stroke(M, a, wide, v=1): cv2.polylines(M, [fix(a)], False, v, max(1, int(round(wide * S))), cv2.LINE_8, 4)


road, walk, brick, path, water = [np.zeros(big, 'u1') for _ in range(5)]; cover = np.zeros(big, 'u1'); lanes = []; names = []; places = []; bridges = []; bl = []
WIDE = dict(motorway=14, trunk=13.4, primary=12.2, secondary=11, tertiary=10.4, residential=9.2, unclassified=8., living_street=7, service=5., track=3.2)
COV = {('landuse', 'grass'): 1, ('leisure', 'park'): 1, ('leisure', 'garden'): 1, ('leisure', 'pitch'): 1, ('landuse', 'recreation_ground'): 1, ('landuse', 'cemetery'): 1, ('leisure', 'golf_course'): 2, ('golf', 'rough'): 2, ('golf', 'fairway'): 3, ('golf', 'tee'): 4, ('golf', 'green'): 4, ('golf', 'bunker'): 5, ('natural', 'sand'): 5, ('natural', 'wood'): 6, ('landuse', 'forest'): 6, ('natural', 'scrub'): 7, ('natural', 'grassland'): 8, ('landuse', 'meadow'): 8, ('landuse', 'farmland'): 8, ('natural', 'wetland'): 9, ('natural', 'bare_rock'): 10, ('natural', 'scree'): 10, ('leisure', 'playground'): 11, ('landuse', 'construction'): 11, ('leisure', 'track'): 12}
els = [(e, e.get('tags') or {}) for e in O]; count = {}
for lv in (2, 1, 8, 7, 9, 6, 10, 11, 12, 3, 4, 5):
    for el, t in els:
        for (k, v), c in COV.items():
            if c == lv and t.get(k) == v and el['type'] in ('way', 'relation'): area(cover, el, c); count[f'{k}={v}'] = count.get(f'{k}={v}', 0) + 1
for el, t in els:
    if el['type'] == 'node':
        if t.get('name') and any(k in t for k in ('amenity', 'shop', 'tourism', 'leisure', 'natural')): x, y = TF.transform(el['lon'], el['lat']); places.append([round((x - C['x0']) * F, 1), round(D - (y - C['y0']) * F, 1), t['name'], next(t[k] for k in ('amenity', 'shop', 'tourism', 'leisure', 'natural') if k in t)])
        continue
    h = t.get('highway')
    if t.get('natural') == 'water' or t.get('waterway') == 'riverbank' or t.get('golf') in ('water_hazard', 'lateral_water_hazard'): area(water, el)
    elif t.get('waterway') in ('river', 'stream', 'canal', 'ditch') and el['type'] == 'way' and t.get('tunnel') is None: stroke(water, line(el['geometry']), dict(river=13, stream=2.4).get(t['waterway'], 1.4))
    if t.get('amenity') == 'parking' and el['type'] != 'node' and t.get('parking') not in ('underground', 'multi-storey'): area(road, el)
    if t.get('building') and el['type'] != 'node' and t['building'] != 'no': bl.append((el, t))
    if h and el['type'] == 'way':
        a = line(el['geometry']); closed = np.hypot(*(a[0] - a[-1])) < .3 and (t.get('area') == 'yes' or h == 'pedestrian' and len(a) > 4)
        if t.get('tunnel') in ('yes', 'building_passage'): continue
        paved = t.get('surface') not in ('gravel', 'dirt', 'ground', 'unpaved', 'fine_gravel', 'compacted', 'grass', 'earth', 'sand')
        if h.replace('_link', '') in WIDE and (paved or h != 'track'):
            wd = float(t['width'].split()[0]) if t.get('width', '').replace('.', '').isdigit() else WIDE[h.replace('_link', '')] * (.62 if t.get('service') in ('driveway', 'parking_aisle') else 1) * (.7 if t.get('oneway') == 'yes' and h in ('trunk', 'primary') else 1); stroke(road if paved else path, a, wd); lanes.append(dict(kind=h, name=t.get('name', ''), w=round(wd, 1), one=t.get('oneway') == 'yes', p=a.round(2).tolist()))
        elif h == 'pedestrian': area(brick, el) if closed else stroke(brick, a, 13 if t.get('name') else 5)
        elif h in ('footway', 'steps', 'corridor') : (area(walk, el) if closed else stroke(walk, a, 1.9 if paved else 1.5)) if paved else stroke(path, a, 1.6)
        elif h in ('cycleway', 'path', 'track', 'bridleway'): stroke(walk if paved and h == 'cycleway' or t.get('surface') in ('asphalt', 'paved', 'concrete') else path, a, 2.9 if h in ('cycleway', 'track') else 1.7); lanes.append(dict(kind='trail', name=t.get('name', ''), w=2.9, one=False, p=a.round(2).tolist()))
        if t.get('bridge') not in (None, 'no'): bridges.append(dict(w=WIDE.get(h.replace('_link', ''), 3.4) + 1.6, p=a.round(2).tolist(), kind=h, name=t.get('name', '')))
say('map', len(lanes), 'streets and trails', len(bl), 'buildings', len(bridges), 'bridges', len(places), 'places'); say(count)
if os.path.exists(R + 'city/curbs.json'):  # the surveyed curbs, and malls paved from wall to wall
    import curbs
    ll = lambda p: line([dict(lon=v[0], lat=v[1]) for v in p]); KL = curbs.lines(R + 'city/', ll, W, D); road = curbs.streets(road, lanes, KL); bm = np.zeros(big, 'u1')
    for e_, t_ in bl: cv2.fillPoly(bm, [fix(a) for a in rings(e_)[0] if len(a) > 2], 1, cv2.LINE_8, 4)
    core_ = cv2.morphologyEx(brick, cv2.MORPH_OPEN, np.ones((15, 15), 'u1')); wide_ = cv2.dilate(core_, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (29, 29))); wide_[(bm > 0) | (cv2.dilate(road, np.ones((5, 5), 'u1')) > 0) | (cover == 1)] = 0; brick = np.maximum(brick, wide_); brick[road > 0] = 0; say('malls', round(float(brick.sum()) / 4e4, 2), 'hectares')
if os.path.exists(f'{P}/ground.json'):  # squares the scan left lumpy: made even, and joined by real stairs
    gj = json.load(open(f'{P}/ground.json')); bm_ = np.zeros(big, 'u1')
    for e_, t_ in bl: cv2.fillPoly(bm_, [fix(a) for a in rings(e_)[0] if len(a) > 2], 1, cv2.LINE_8, 4)
    for q_ in gj.get('flat', []):
        q_ = np.array(q_, 'f8'); m_ = np.zeros(G.shape, 'u1'); cv2.fillPoly(m_, [np.int32(q_)], 1); x0_, z0_ = np.int32(q_.min(0)) - 12; x1_, z1_ = np.int32(q_.max(0)) + 12
        g_ = G[z0_:z1_, x0_:x1_]; mm = m_[z0_:z1_, x0_:x1_] > 0; f_ = np.where(mm, g_, np.median(g_[mm])).astype('f4'); f_ = cv2.GaussianBlur(cv2.medianBlur(cv2.medianBlur(f_, 5), 5), (0, 0), 5); lo_ = np.median(g_[mm]); f_ = np.clip(f_, lo_ - .35, lo_ + .35); g_[mm] = f_[mm]
        M_ = np.zeros(big, 'u1'); cv2.fillPoly(M_, [fix(q_)], 1, cv2.LINE_8, 4); M_[(bm_ > 0) | (road > 0)] = 0; walk[M_ > 0] = 1; brick[M_ > 0] = 0; path[M_ > 0] = 0; cover[M_ > 0] = 0
    for q_ in gj.get('lawn', []): M_ = np.zeros(big, 'u1'); cv2.fillPoly(M_, [fix(np.array(q_, 'f8'))], 1, cv2.LINE_8, 4); M_[(bm_ > 0) | (road > 0) | (walk > 0)] = 0; cover[M_ > 0] = 1; brick[M_ > 0] = 0; path[M_ > 0] = 0
    for s_ in gj.get('stairs', []):
        a_, b_ = np.array(s_['from'], 'f8'), np.array(s_['to'], 'f8'); d_ = b_ - a_; L_ = np.hypot(*d_); d_ /= L_; n_ = np.array([-d_[1], d_[0]]); at = lambda p: float(G[int(p[1]), int(p[0])]); ya, yb = at(a_ - d_ * 2), at(b_ + d_ * 2)
        zz_, xx_ = np.mgrid[0:G.shape[0], 0:G.shape[1]][:, int(min(a_[1], b_[1])) - 30:int(max(a_[1], b_[1])) + 30, int(min(a_[0], b_[0])) - 30:int(max(a_[0], b_[0])) + 30]; u_ = (xx_ - a_[0]) * d_[0] + (zz_ - a_[1]) * d_[1]; v_ = (xx_ - a_[0]) * n_[0] + (zz_ - a_[1]) * n_[1]; k_ = (np.abs(v_) <= s_['wide'] / 2 + .5) & (u_ > -1.01) & (u_ < L_ + 1.01)
        G[zz_[k_], xx_[k_]] = ya + (yb - ya) * np.clip(u_[k_] / L_, 0, 1); q_ = [a_ + n_ * s_['wide'] / 2, b_ + n_ * s_['wide'] / 2, b_ - n_ * s_['wide'] / 2, a_ - n_ * s_['wide'] / 2]; M_ = np.zeros(big, 'u1'); cv2.fillPoly(M_, [fix(np.array(q_))], 1, cv2.LINE_8, 4); walk[M_ > 0] = 1; brick[M_ > 0] = 0; cover[M_ > 0] = 0; say('stairs', round(ya, 2), round(yb, 2))
np.savez(f'{P}/raster.npz', G=G, H=H, road=np.packbits(road), walk=np.packbits(walk), brick=np.packbits(brick), path=np.packbits(path), water=np.packbits(water), cover=cover, no=np.packbits(no)); cv2.imwrite(f'{P}/photo.png', ph, [1, 1]) if False else np.save(f'{P}/photo.npy', ph)
json.dump(dict(lanes=lanes, bridges=bridges, places=places, buildings=[dict(o=[a.round(2).tolist() for a in rings(e)[0]], i=[a.round(2).tolist() for a in rings(e)[1]], t={k: v for k, v in t.items() if k in ('building', 'name', 'building:levels', 'height', 'amenity', 'shop', 'roof:shape', 'building:material', 'tourism')}) for e, t in bl]), open(f'{P}/town.json', 'w'))
v = np.zeros((*big, 3), 'u1') + np.array([60, 90, 110], 'u1'); pal = {1: (70, 140, 90), 2: (60, 120, 80), 3: (80, 180, 110), 4: (120, 220, 150), 5: (170, 220, 235), 6: (40, 80, 50), 7: (60, 100, 90), 8: (80, 130, 130), 9: (120, 120, 60), 10: (140, 140, 140), 11: (90, 130, 160), 12: (80, 90, 200)}
for k, c in pal.items(): v[cover == k] = c
v[path > 0] = (110, 160, 200); v[walk > 0] = (190, 190, 190); v[brick > 0] = (80, 90, 190); v[road > 0] = (50, 50, 50); v[water > 0] = (200, 130, 50)
for e, t in bl: cv2.fillPoly(v, [fix(a) for a in rings(e)[0] if len(a) > 2], (60, 60, 160), cv2.LINE_8, 4)
cv2.imwrite('build/look/town.jpg', cv2.resize(v, (2560, 2048), interpolation=cv2.INTER_AREA), [1, 88]); say('done')
