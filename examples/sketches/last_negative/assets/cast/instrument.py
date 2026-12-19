"""Ione's articulated hands, rolled sleeves and a portable double-extension plate camera.

Executed in the cast builder's modelling coordinates (forward X, up Y).
"""
def build_instrument():
    color_spec = {
        'instrument rosewood': '603E37', 'instrument endgrain': '916449',
        'instrument graphite': '3A3E47', 'instrument leather': '49383D',
        'instrument ridge': '806461', 'instrument brass': 'BE9264',
        'instrument bevel': 'DFB87B', 'instrument steel': 'A9B5B5',
        'instrument patina': '687C76', 'instrument glass': '244657',
        'instrument crown glass': '475887', 'instrument silvering': '93BDB7',
        'instrument iris': '26313B', 'instrument warm skin': 'B87D62',
        'instrument nail': 'C68A76', 'instrument hand': 'AA7056',
        'instrument crease': '955F4B', 'instrument welt': '38495D',
        'instrument wool': '30445D', 'instrument dye': '405974',
    }
    for label, value in color_spec.items():
        rgba[label] = rgb(value)

    def sweep(label, path, widths, thicknesses, up_hint, colour, segments=14, metal=False, compression=None):
        points = [V(p) for p in path]
        verts, polys, shades = [], [], []
        for i, p in enumerate(points):
            tangent = (points[min(len(points)-1,i+1)] - points[max(0,i-1)]).normalized()
            up = V(up_hint)
            if abs(tangent.dot(up)) > .96:
                up = V((0,0,1)) if abs(tangent.z)<.96 else V((1,0,0))
            across = (up - tangent * up.dot(tangent)).normalized()
            outward = tangent.cross(across).normalized()
            for j in range(segments):
                a = j*TAU/segments
                scale = compression(i,a) if compression else 1
                verts.append(p + scale*(across*widths[i]*cos(a) + outward*thicknesses[i]*sin(a)))
        for i in range(len(points)-1):
            for j in range(segments):
                k=i*segments+j
                l=i*segments+(j+1)%segments
                polys.append((k,l,l+segments,k+segments))
                shades.append(colour(i,j) if callable(colour) else colour)
        polys.extend((tuple(reversed(range(segments))),tuple(range((len(points)-1)*segments,len(points)*segments))))
        shades.extend((shades[0],shades[-1]))
        return obj(label,verts,polys,shades,True,metal)

    def stud(label, center, normal, radius, thick, col='instrument bevel'):
        p=V(center);axis=V(normal).normalized()
        return tube(label,[p-axis*thick*.5,p+axis*thick*.5],radius,col,16,True)

    def sleeve(side, centers, widths):
        # Cut on the bias; the ridges spiral slightly around each bent elbow.
        pts=[V(p) for p in centers]
        def wrinkle(i,a):
            turn=.05*i+.25*side
            wave=(.011 if i<2 else .035)*cos(5*a+turn)
            return 1+wave+.026*cos(3*a-.48*i)
        def dye(i,j):
            return 'instrument dye' if j in (4,5) else 'instrument wool'
        sweep('Indigo sleeve • curved two-piece cut',pts,widths,[r*.88 for r in widths],
              (0,0,1),dye,24,compression=wrinkle)
        wrist=pts[-1];direction=(pts[-1]-pts[-2]).normalized()
        near=V((0,0,side));side_axis=(near-direction*direction.dot(near)).normalized()
        seam=[]
        for i,(p,r) in enumerate(zip(pts,widths)):
            tangent=(pts[min(i+1,len(pts)-1)]-pts[max(0,i-1)]).normalized()
            axis=(near-tangent*near.dot(tangent)).normalized()
            seam.append(p+axis*(r*wrinkle(i,0 if side>0 else pi)*1.003))
        wire('Bound outside sleeve seam',seam,.0025,'instrument welt')
        start=wrist-direction*.067
        sweep('Bias-cut gauntlet cuff',[start,start+direction*.006,wrist-direction*.004,wrist],
              [.061,.065,.064,.060],[.052,.056,.055,.052],(0,0,1),'denim',22)
        for shift in (.010,.056):
            a=start+direction*shift
            sweep('Cuff welt',[a-direction*.0018,a+direction*.0018],[.064,.064],
                  [.056,.056],(0,0,1),'instrument welt',22)
        stud('Hammered cuff button',start+direction*.038+side_axis*.063,side_axis,.010,.004)
        return wrist

    sleeve(1,[(.008,1.445,.219),(.016,1.403,.252),(.053,1.302,.282),(.112,1.207,.307),
              (.135,1.192,.309),(.162,1.209,.300),(.178,1.216,.295),(.201,1.204,.283),
              (.226,1.224,.270),(.291,1.297,.240),(.357,1.347,.217),(.438,1.399,.194)],
           [.105,.112,.102,.099,.092,.087,.094,.090,.093,.085,.076,.061])
    sleeve(-1,[(.007,1.455,-.220),(.005,1.393,-.251),(.015,1.304,-.265),(.033,1.187,-.284),
               (.047,1.151,-.274),(.07,1.148,-.264),(.085,1.161,-.250),(.098,1.153,-.242),
               (.143,1.178,-.218),(.205,1.242,-.182),(.261,1.297,-.137),(.323,1.345,-.105)],
           [.107,.112,.107,.096,.091,.091,.085,.095,.091,.085,.076,.061])

    def digit(name, points, scale, nail_normal, colours=None):
        # The knuckle, intermediate and distal phalanges taper independently.
        pts=[V(p) for p in points];r=[scale*k for k in (1,.93,.96,.78,.81,.68,.33)]
        sweep(name,pts,r,[k*.84 for k in r],(0,1,0),colours or 'instrument warm skin',12)
        center=pts[-3].lerp(pts[-2],.68);axis=(pts[-1]-pts[-3]).normalized()
        normal=V(nail_normal);normal=(normal-axis*normal.dot(axis)).normalized()
        u=axis.cross(normal).normalized();c=center+normal*(scale*.57)
        # One low, crowned nail plate with a rounded free edge; no floating sphere.
        vs=[c+normal*scale*.075]
        for j in range(12):
            a=j*TAU/12
            vs.append(c+axis*(scale*.69*cos(a))+u*(scale*.49*sin(a)))
        faces=[(0,1+(j+1)%12,1+j) for j in range(12)]
        obj(name+' • nail',vs,faces,'instrument nail',True)

    # Near, right hand: the index and middle pads turn the fine-focus pinion.
    # Dorsal tendons rise within the palm surface. Scale only the outer arc
    # near the metacarpal joints so the hand keeps a continuous silhouette.
    def dorsal(i, a):
        if i<3 or sin(a)<=0:return 1.
        return 1.+min(.14,.055*(i-2))*sin(a)**2*cos(4*pi*cos(a)+.25)
    before_hands = set(collections[group].objects)
    palm=sweep('Right hand • carpal arch and metacarpals',
          [(.419,1.390,.198),(.449,1.405,.194),(.467,1.419,.189),(.491,1.435,.186),
           (.512,1.447,.182),(.530,1.454,.178),(.541,1.453,.174),(.550,1.452,.167)],
          [.034,.038,.042,.052,.054,.055,.050,.037],[.025,.027,.030,.031,.030,.027,.024,.016],
          (0,1,0),'instrument hand',40,compression=dorsal)
    attr=palm.data.color_attributes['Pigment']
    for lp in palm.data.loops:
        i,j=divmod(lp.vertex_index,40);a=TAU*j/40
        warmth=max(0,sin(a))*.28*min(1,i/5)
        attr.data[lp.index].color=tuple((1-warmth)*x+warmth*y for x,y in
            zip(rgba['instrument hand'],rgba['instrument warm skin']))
    near_paths=[
        [(.533,1.487,.175),(.548,1.495,.176),(.573,1.505,.172),(.593,1.505,.166),(.609,1.500,.161),(.620,1.487,.153),(.620,1.481,.148)],
        [(.541,1.468,.183),(.557,1.474,.184),(.581,1.481,.182),(.604,1.481,.177),(.619,1.473,.170),(.631,1.458,.156),(.630,1.452,.151)],
        [(.541,1.445,.183),(.556,1.451,.188),(.580,1.452,.192),(.599,1.449,.185),(.614,1.438,.174),(.621,1.423,.160),(.619,1.419,.155)],
        [(.532,1.424,.173),(.547,1.426,.180),(.562,1.425,.185),(.583,1.418,.181),(.595,1.408,.170),(.601,1.402,.156),(.597,1.402,.152)],
        [(.459,1.441,.181),(.476,1.462,.180),(.487,1.487,.177),(.509,1.505,.163),(.531,1.509,.145),(.548,1.501,.130),(.553,1.497,.124)]
    ]
    for n,pts,r in zip(('Index on the rack','Middle finger','Ring finger','Little finger','Opposing thumb'),near_paths,[.0135,.0142,.013,.0108,.016]):
        digit(n,pts,r,(1,.32,.85))
    # Left palm faces upward into the drop bed. Its heel and knuckles carry the load.
    sweep('Left palm cradling the baseboard',
          [(.307,1.335,-.111),(.331,1.350,-.100),(.350,1.361,-.088),(.377,1.370,-.080),(.404,1.377,-.078),(.423,1.377,-.078)],
          [.033,.038,.046,.054,.055,.048],[.026,.027,.029,.029,.026,.020],
          (0,0,1),'instrument hand',20)
    for k in range(4):
        z=-.039-.025*k
        x=.420-.003*abs(k-1)
        end=.495-.009*abs(k-1)-(.014 if k==3 else 0)
        digit('Supporting finger '+str(k+1),[(x-.014,1.375,z),(x,1.374,z),(x+.025,1.372,z-.004),
              (end-.016,1.370,z-.007),(end-.004,1.374,z-.011),(end,1.383,z-.014),(end-.002,1.390,z-.014)],
              [.012,.013,.012,.010][k],(1,-1,-.15))
    digit('Thumb steadying the dark-slide frame',[(.355,1.365,-.103),(.369,1.382,-.124),(.385,1.400,-.142),
          (.403,1.420,-.151),(.413,1.441,-.149),(.421,1.459,-.148),(.426,1.465,-.146)],.0155,(0,.1,-1))

    for piece in set(collections[group].objects) - before_hands:
        piece["skin_palette"] = True

    def case(name,x0,x1,y,z,half_y,half_z,cut,col,metal=False):
        profile=[(-half_y+cut,-half_z),(half_y-cut,-half_z),(half_y,-half_z+cut),(half_y,half_z-cut),
                 (half_y-cut,half_z),(-half_y+cut,half_z),(-half_y,half_z-cut),(-half_y,-half_z+cut)]
        v=[(x,y+a,z+b) for x in (x0,x1) for a,b in profile]
        f=[tuple(range(7,-1,-1)),tuple(range(8,16))]
        f += [(j,(j+1)%8,(j+1)%8+8,j+8) for j in range(8)]
        return obj(name,v,f,col,False,metal)

    case('Mahogany • dark-slide chassis',.398,.449,1.509,0,.113,.146,.012,'instrument rosewood')
    case('Rear standard • nickel frame',.446,.456,1.509,0,.108,.142,.009,'instrument steel',True)
    case('Dark slide • leather facing',.390,.399,1.509,0,.102,.133,.012,'instrument leather')
    case('Folded ground-glass hood',.364,.391,1.512,0,.073,.102,.017,'instrument graphite')
    for side in (-1,1):
        box('Mortised rosewood rail',(.421,1.51,side*.144),(.045,.192,.008),'instrument endgrain')
        for elevation in (1.426,1.595):
            stud('Slot-head chassis screw',(.421,elevation,side*.150),(0,0,side),.005,.004)
            wire('Dark screw slot',[(.418,elevation-.002,side*.1525),(.424,elevation+.002,side*.1525)],.0008,'instrument graphite')
    # Continuous tapered accordion with four scored corners on every fold.
    vs=[];fs=[];c=[]
    for i in range(19):
        t=i/18;ridge=i%2
        x=.456+.160*t
        h=.103-.025*t+ridge*.009;w=.131-.035*t+ridge*.010
        ch=.011
        for dy,dz in [(-h+ch,-w),(h-ch,-w),(h,-w+ch),(h,w-ch),(h-ch,w),(-h+ch,w),(-h,w-ch),(-h,-w+ch)]:
            vs.append((x,1.512+dy,dz))
        if i:
            for j in range(8):
                a=(i-1)*8+j;b=(i-1)*8+(j+1)%8
                fs.append((a,b,b+8,a+8))
                c.append('instrument ridge' if ridge and j%2 else 'instrument leather' if ridge else 'instrument graphite')
    obj('Hand-creased oxblood leather bellows',vs,fs,c)
    case('Front standard • oxidized lip',.613,.637,1.511,0,.090,.108,.012,'instrument brass',True)
    case('Lacquered shutter board',.637,.646,1.511,0,.083,.101,.011,'instrument graphite')
    for side in (-1,1):
        box('Double rack rail',(.526,1.394,side*.119),(.274,.023,.019),'instrument rosewood')
        box('Rail brightwork',(.543,1.409,side*.119),(.250,.005,.013),'instrument steel',True)
        box('Rack face',(.567,1.401,side*.130),(.166,.010,.004),'instrument bevel',True)
        for j in range(16):
            box('Rack tooth',(.489+.010*j,1.402,side*.134),(.003,.009,.004),'instrument brass',True)
        for a,b in [((.438,1.410),(.603,1.542)),((.603,1.416),(.457,1.535))]:
            st=V((a[0],a[1],side*.134));en=V((b[0],b[1],side*.134))
            sweep('Folding strut', [st,en],[.006,.006],[.003,.003],(0,1,0),'instrument steel',10,True)
            for at in (st,en):stud('Strut pivot',at+V((0,0,.0035*side)),(0,0,side),.007,.004)
    box('Hinged camera bed',(.514,1.391,0),(.260,.022,.252),'instrument rosewood')
    # Large transverse focus control. The index and middle fingertips touch its perimeter.
    stud('Rack and pinion hub',(.596,1.452,.118),(0,0,1),.034,.027,'instrument graphite')
    stud('Focusing wheel',(.596,1.452,.140),(0,0,1),.036,.018,'instrument brass')
    stud('Recessed proud face',(.596,1.452,.150),(0,0,1),.026,.003,'instrument graphite')
    for j in range(24):
        a=TAU*j/24
        st=V((.596+.036*cos(a),1.452+.036*sin(a),.133));en=st+V((0,0,.014))
        wire('Knurled focus wheel tooth',[st,en],.0016,'instrument bevel',True)

    # Lens barrel with mechanical bezel, shingled iris leaves and coated optical glass.
    for x,r,w,col in [(.650,.070,.010,'instrument bevel'),(.661,.064,.015,'instrument graphite'),
                      (.676,.067,.014,'instrument brass'),(.689,.063,.011,'instrument graphite'),
                      (.704,.064,.022,'instrument brass'),(.718,.061,.009,'instrument graphite'),
                      (.726,.063,.008,'instrument bevel'),(.731,.058,.005,'instrument iris')]:
        wheel('Brass barrel',x,1.513,0,r,w,col)
    for j in range(26):
        a=j*TAU/26
        wire('Tactile aperture grip',[(.695,1.513+.064*cos(a),.064*sin(a)),(.711,1.513+.064*cos(a+.045),.064*sin(a+.045))],
             .0018,'instrument bevel',True)
    y=1.513
    for j in range(8):
        a=j*TAU/8;b=(j+1)*TAU/8
        patch('Iris diaphragm sector',[(.735,y+.052*cos(a),.052*sin(a)),(.735,y+.052*cos(b),.052*sin(b)),
              (.735,y+.030*cos(b+.58),.030*sin(b+.58)),(.735,y+.030*cos(a+.58),.030*sin(a+.58))],
              'instrument graphite' if j%2 else 'instrument glass',True)
    # Model the coated element's compound curve. Paint low-frequency reflected
    # sky on its surface so the game lens still catches light at mobile distances.
    verts=[(.744,y,0)];faces=[];swatches=[(.025,.048,.063,1)]
    for ring in range(1,10):
        t=ring/9
        for j in range(40):
            a=TAU*j/40;u=t*cos(a);v=t*sin(a)
            verts.append((.736+.008*(1-t*t),y+.039*u,.039*v))
            sky=max(0,1-abs(u+.37*v-.43)*3.6)
            gold=max(0,1-abs(u+.41*v+.56)*8)
            rim=.32+.68*(1-t**3)
            swatches.append(((.014+.090*sky+.052*gold)*rim,(.028+.145*sky+.043*gold)*rim,
                             (.040+.149*sky+.024*gold)*rim,1))
        for j in range(40):
            a=1+(ring-1)*40+j;b=1+(ring-1)*40+(j+1)%40
            faces.append((0,a,b) if ring==1 else (a-40,a,b,b-40))
    optic=obj('Crowned optical glass • lilac bloom',verts,faces,'instrument crown glass',True,True)
    paint=optic.data.color_attributes['Pigment']
    for loop in optic.data.loops:paint.data[loop.index].color=swatches[loop.vertex_index]
    wire('Curved reflected skylight',[(.742,y+.023*cos(a/10),.023*sin(a/10)) for a in range(4,11)],
         .0012,'instrument silvering',True)
    for yy in (-.068,.068):
        for zz in (-.083,.083):
            stud('Board retaining screw',(.649,y+yy,zz),(1,0,0),.005,.004)
            wire('Board screw slot',[(.651,y+yy-.0024,zz-.0015),(.651,y+yy+.0024,zz+.0015)],.00065,'instrument iris')
    # The shutter scale is engraved above the lens with shorter intermediate ticks.
    for j in range(11):
        a=.13+j*.13;rad=.071;end=rad+(.006 if j%2==0 else .003)
        wire('Shutter speed detent',[(.648,y+rad*cos(a),rad*sin(a)),(.6485,y+end*cos(a),end*sin(a))],.0009,'instrument steel',True)
    sweep('Release lever',[(.668,y+.026,-.056),(.672,y+.043,-.072),(.669,y+.047,-.086)],
          [.005,.004,.006],[.005,.004,.003],(0,1,0),'instrument bevel',10,True)
    case('Folding finder body',.399,.448,1.635,-.051,.019,.032,.007,'instrument graphite')
    case('Finder bezel',.443,.451,1.635,-.051,.017,.030,.006,'instrument bevel',True)
    case('Finder pane',.450,.453,1.635,-.051,.012,.024,.004,'instrument glass',True)
    for z in (-.065,.065):
        stud('Latch bracket',(.412,1.627,z),(0,1,0),.009,.008)
    wire('Bent steel dark slide pull',[(.412,1.629,-.065),(.412,1.654,-.061),(.412,1.656,.061),(.412,1.630,.065)],.004,'instrument steel',True)
    # Double-stitched camera sling drapes from the lugs to the shoulder.
    sling=[(.429,1.567,-.151),(.376,1.396,-.151),(.283,1.298,-.139),(.192,1.278,-.134),(.080,1.398,-.112),(-.032,1.550,-.105)]
    sweep('Camera sling • saddle leather',sling,[.012]*6,[.003]*6,(0,0,1),'leather',10)
    for side in (-1,1):
        line=[V(p)+V((0,0,side*.0085)) for p in sling]
        wire('Sling saddle stitch',line,.0012,'instrument endgrain')
build_instrument()
