"""The open mountainside: oak thickets, sagebrush, rabbitbrush, ledges and fallen rock. Run by ride.py inside its own names."""
r = np.random.default_rng(57); Gs = nd.gaussian_filter(G, 2); sy_, sx_ = np.gradient(Gs, px); sl = np.hypot(sx_, sy_); hf = lambda s: (lambda g: g / g.std())(nd.gaussian_filter(r.normal(size=(1400, 1400)), s)); f1, f2, f3 = hf(6.5), hf(2.4), hf(14); fld = lambda F, a, b: F[np.clip((b + R).astype(int), 0, 1399), np.clip((a + R).astype(int), 0, 1399)]


def spots(m, lo, hi, want, flat=.20):
    """Random places on the slopes between lo and hi metres from the path."""
    a, b = r.uniform(-330, 460, m), r.uniform(-420, 330, m); d_ = KT.query(np.c_[a, b])[0]; s_l = at(sl, a, b); q = (d_ > lo) & (d_ < hi) & (at(river.astype('f4'), a, b) < .05) & (at(bank.astype('f4'), a, b) > 4) & (s_l > flat - .01) & (r.random(m) < want(a, b, s_l) * np.clip((s_l - flat) / .14 + (flat <= 0), 0, 1)); a, b, d_ = a[q], b[q], d_[q]; return a, b, np.min(np.hypot(a[:, None] - eyes[:, 0], b[:, None] - eyes[:, 1]), 1)


def bushes(a, b, de, vars_, H, Rr, tones, m, size, wood, sc, shape='oval', stems=30, seed=400):
    k = r.integers(0, vars_, len(a))
    for v_ in range(vars_):
        for L in (0, 1):
            q = (k == v_) & ((de < 80) == (L == 0))
            if not q.any(): continue
            h_ = H * (.8 + .15 * (v_ % 4)); bu = pl.shrub(seed + v_, h_, Rr * (.85 + .1 * (v_ % 4)), tones[v_ % len(tones)], m=m[L], size=size[L], shape=shape, stems=stems, quad=True); M = place(a[q], ground(a[q], b[q]) - .10, b[q], r.random(q.sum()) * 6.28, r.uniform(*sc, q.sum()) * np.clip(1 + .2 * r.normal(size=q.sum()), .6, 1.5), None)
            P.add('wood', bu[0][0], bu[0][1], None, wood, bu[0][-1], M); P.add('leaf', bu[1][0], bu[1][1], None, bu[1][3], bu[1][-1], M)
    return len(a)


a, b, de = spots(150000, 8, 235, lambda a, b, s: np.clip((fld(f1, a, b) + .35 * fld(f2, a, b) - .35) * 2.2, 0, 1) * .55); OAK = [[(.40, .17, .045), (.46, .24, .06), (.30, .13, .045)], [(.50, .30, .065), (.42, .22, .05), (.34, .26, .08)], [(.30, .20, .075), (.36, .15, .05), (.25, .22, .08)], [(.46, .10, .045), (.38, .13, .05), (.50, .22, .06)], [(.34, .32, .10), (.42, .32, .08), (.30, .24, .08)]]
n1 = bushes(a, b, de, 5, 2.3, 1.35, OAK, (7000, 1900), (.052, .105), (.17, .145, .125), (.55, 1.45)); say(n1, 'oaks')
a, b, de = spots(230000, 4.6, 210, lambda a, b, s: .16 + .30 * np.clip(fld(f3, a, b) + .3, 0, 1) - .3 * (fld(f1, a, b) > .5)); SAGE = [[(.27, .30, .21), (.33, .35, .26), (.38, .37, .27)], [(.31, .32, .23), (.25, .28, .19), (.40, .38, .25)]]
n2 = bushes(a, b, de, 4, .62, .48, SAGE, (3600, 900), (.024, .055), (.19, .165, .14), (.55, 1.55), 'willow', 40, 440); say(n2, 'sage')
a, b, de = spots(45000, 4.4, 200, lambda a, b, s: .10 + .4 * np.clip(fld(f2, a, b) - .2, 0, 1)); n3 = bushes(a, b, de, 2, .60, .45, [[(.58, .44, .12), (.50, .40, .16), (.44, .38, .19)], [(.52, .40, .20), (.60, .50, .24), (.46, .36, .17)]], (3000, 800), (.024, .055), (.25, .21, .15), (.6, 1.5), 'willow', 44, 460); say(n3, 'rabbitbrush')
# rock: strata that break the surface along the slope, and what has rolled down from them
RED = np.array([[.95, .60, .44], [.84, .62, .50], [.78, .69, .60]]); hgt = lambda a, b: at(Gs, a, b) + 1.3 * fld(f3, a, b); band = lambda a, b: np.exp(-((np.mod(hgt(a, b), 13.) - 6.5) / .75) ** 2)
a, b, de = spots(90000, 17, 235, lambda a, b, s: band(a, b) * np.clip(fld(f1, a, b) * -.8 + .55, 0, 1) * np.clip((s - .3) * 4, 0, 1) * .55); yaw_ = np.arctan2(at(sx_, a, b), -at(sy_, a, b)); k = r.integers(0, 6, len(a)); w_ = .7 + 1.6 * r.random(len(a)) ** 2
for v_ in range(6): q = k == v_; p, nn_, _, c, f_ = rw.boulder(60 + v_); (P.add('stone', p, nn_, None, np.clip(c * RED[v_ % 3], .01, .9), f_, place(a[q], ground(a[q], b[q]) - w_[q] * .10, b[q], yaw_[q] + r.normal(size=q.sum()) * .22, w_[q] * r.uniform(1.1, 1.9, q.sum()), w_[q] * r.uniform(.40, .70, q.sum()), w_[q] * .75)) if q.any() else None)
n4 = len(a); a, b, de = spots(170000, 3.6, 215, lambda a, b, s: .02 + .16 * np.clip(fld(f2, a, b) + .5 * fld(f3, a, b) - .3, 0, 1)); w_ = .10 + .75 * r.random(len(a)) ** 4.5; k = r.integers(0, 6, len(a))
for v_ in range(6): q = k == v_; p, nn_, _, c, f_ = rw.boulder(70 + v_); P.add('stone', p, nn_, None, np.clip(c * RED[(v_ + 1) % 3], .01, .9), f_, place(a[q], ground(a[q], b[q]) + w_[q] * .08, b[q], r.random(q.sum()) * 6.28, w_[q]))
say(n4, 'ledges', len(a), 'fallen rocks'); a, b, de = spots(120000, 12, 175, lambda a, b, s: .62 + 0 * a, 0.); k = r.integers(0, 6, len(a))
for v_ in range(6):  # bunchgrass and bare ground between
    m = 300; c0 = r.uniform(-1.2, 1.2, (22, 2))[r.integers(0, 22, m)] + r.normal(size=(m, 2)) * .07; bl_ = pl.blades(r, np.c_[c0[:, 0], np.zeros(m), c0[:, 1]], r.uniform(.16, .55, m), r.normal(size=(m, 2)) * .15, r.uniform(.007, .014, m), np.array([(.62, .49, .27), (.54, .44, .25), (.70, .58, .36)])[r.integers(0, 3, m)] * r.uniform(.6, 1.1, (m, 1))); q = k == v_; P.add('blade', bl_[0], bl_[1], None, bl_[3], bl_[4], lean0(place(a[q], ground(a[q], b[q]) - .03, b[q], r.random(q.sum()) * 6.28, r.uniform(.8, 1.5, q.sum())), a[q], b[q], 1.))
say(len(a), 'bunches of grass')
# scree: broken stone lying on the bare soil, coarser below the ledges
a, b, de = spots(170000, 3.6, 165, lambda a, b, s: .50 + .3 * np.clip(fld(f3, a, b), -1, 1)); k = r.integers(0, 6, len(a))
for v_ in range(6): q = k == v_; tl = pl.pebble_tile(500 + v_, 420, W=2.0, L=2.0, lo=.010, hi=(.055, .055, .08, .08, .12, .16)[v_], big=3); P.add('stone', tl[0], tl[1], None, np.clip(np.asarray(tl[3]) * np.array([.98, .76, .60]), .01, .9), tl[4], lean0(place(a[q], ground(a[q], b[q]) + .004, b[q], r.random(q.sum()) * 6.28, r.uniform(.8, 1.3, q.sum())), a[q], b[q], .8))
say(len(a), 'tiles of scree')
