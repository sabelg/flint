"""Ione's field wardrobe. Executed in the cast author's modelling coordinate system."""

def build_ione_wardrobe():
    import numpy as np
    from math import exp

    def dyed_material(name, low, high, kind):
        # Seamless repeat: indigo twill, jacquard silk and scuffed grain have
        # different weave directions as well as different surface responses.
        size = 384
        y, x = np.mgrid[0:size, 0:size] / size
        noise = np.random.default_rng(917 + kind).normal(0, 1, (size, size))
        fibre = np.sin(TAU * 96 * x) * np.cos(TAU * 96 * y)
        if kind == 0:
            pattern = .48 + .22*np.cos(TAU*(48*x+48*y)) + .08*fibre
            pattern += .09*np.sin(TAU*(x*3+y*2)) + .07*noise
        elif kind == 1:
            petal = np.abs(np.sin(TAU*2*x)) + np.abs(np.sin(TAU*2*y))
            pattern = .46 + .30*np.exp(-((petal-1.02)/.15)**2)
            pattern += .11*np.cos(TAU*(64*y-32*x)) + .05*noise
        else:
            pattern = .55 + .15*np.sin(TAU*(5*x+3*y)+1.7*np.sin(TAU*y))
            pattern += .13*np.cos(TAU*(27*x+20*y)) + .10*noise
        a, b = (np.array([int(col[i:i+2],16)/255 for i in (0,2,4)]) for col in (low, high))
        pixel = np.ones((size,size,4), dtype=np.float32)
        pixel[:,:,:3] = a + np.clip(pattern,0,1)[:,:,None]*(b-a)
        image = bpy.data.images.new(name+' • weave',size,size,alpha=False)
        image.pixels.foreach_set(pixel.ravel()); image.pack()
        mat = bpy.data.materials.new(name); mat.use_nodes = True
        bs = mat.node_tree.nodes.get('Principled BSDF')
        bs.inputs['Roughness'].default_value = [.83,.49,.55][kind]
        bs.inputs['Sheen Weight'].default_value = [.24,.4,.03][kind]
        tex = mat.node_tree.nodes.new('ShaderNodeTexImage'); tex.image=image
        mapping = mat.node_tree.nodes.new('ShaderNodeUVMap'); mapping.uv_map='Tailor pattern'
        mat.node_tree.links.new(mapping.outputs['UV'],tex.inputs['Vector'])
        mat.node_tree.links.new(tex.outputs['Color'],bs.inputs['Base Color'])
        return mat

    wool = dyed_material('Twill • Prussian indigo','1b344c','547188',0)
    silk = dyed_material('Jacquard • ochre madder','975421','f3bd66',1)
    hide = dyed_material('Calfskin • cordovan','32262a','805447',2)

    def sheet(name, rows, pigment, mat=None, reverse=False, repeats=(1,1), smooth=True):
        vs = [v for row in rows for v in row]
        h,w = len(rows),len(rows[0]); faces=[];uvs=[];cols=[]
        for j in range(h-1):
            for i in range(w-1):
                ids=[(j,i),(j+1,i),(j+1,i+1),(j,i+1)]
                if reverse: ids.reverse()
                faces.append([jj*w+ii for jj,ii in ids])
                uvs.extend([(ii/(w-1)*repeats[0],jj/(h-1)*repeats[1]) for jj,ii in ids])
                cols.append(pigment(j,i) if callable(pigment) else pigment)
        ob=obj(name,vs,faces,cols,smooth)
        if mat:
            ob.data.materials[0]=mat
            # The diffuse texture carries the dye. Flint also multiplies vertex
            # color, so keep its transport layer neutral on textured cloth.
            for attr in ob.data.color_attributes:
                attr.data.foreach_set('color', np.ones(4*len(attr.data),np.float32))
            uv=ob.data.uv_layers.new(name='Tailor pattern')
            uv.data.foreach_set('uv',np.array(uvs,dtype=np.float32).ravel())
        return ob

    def sample(rows, y):
        for lo,hi in zip(rows,rows[1:]):
            if y<=hi[0]:
                t=max(0,min(1,(y-lo[0])/(hi[0]-lo[0])))
                return tuple(l+(r-l)*t for l,r in zip(lo[1:],hi[1:]))
        return rows[-1][1:]

    def piping(name, points, radius, color):
        return tube(name,points,radius,color,6)

    # Each boot is lasted on its own asymmetric foot. The projecting welt, toe
    # cap, counter seam and alternating laces remain separate editable pieces.
    for s in (-1,1):
        x = -.091 if s<0 else .073
        z = s*.117
        points=[(.019,.052,.174,.069),(.035,.054,.177,.072),(.051,.054,.178,.073),
                (.061,.057,.175,.073),(.079,.052,.169,.074),(.102,.025,.140,.077),
                (.14,.009,.111,.079),(.18,-.006,.087,.077),(.22,-.008,.079,.076),
                (.247,-.011,.081,.074),(.263,-.006,.085,.079),(.276,-.004,.081,.077),
                (.316,-.004,.086,.075),(.344,-.003,.087,.076)]
        def boot_pt(y,a):
            cx,rx,rz=sample(points,y)
            return V((x+cx+rx*cos(a),y+.003*sin(a*2),z+rz*sin(a)*(1-.28*max(0,cos(a))**2)))
        angles=[TAU*i/36 for i in range(37)]
        for idx,(ys,c,m) in enumerate([(points[:4],'shoe',None),(points[3:],'umber',hide)]):
            rows=[[boot_pt(row[0],a) for a in angles] for row in ys]
            sheet('Field boot • '+('stacked welt' if idx==0 else 'waxed upper'),rows,c,m,repeats=(2,1))
        piping('Saddle welt',[boot_pt(.051,a)+V((0,0,.001)) for a in angles],.0025,'umber')
        for j in range(5):
            y=.157+.025*j
            # Each crossing is held between opposed brass-reinforced holes.
            left=boot_pt(y,-.41);right=boot_pt(y,.41)
            for p in [left,right]: egg('Burnished lace hole',p,(.006,.006,.006),'brass',True)
            if j<4:
                for a,b in [(-.41,.41),(.41,-.41)]:
                    p=boot_pt(y,a);q=boot_pt(y+.025,b)
                    piping('Waxed lace',[p,(p+q)*.5+V((.013,0,0)),q],.003,'umber')
        piping('Top boot collar',[boot_pt(.343,a) for a in angles],.004,'leather')
        cuff = [(.31,x-.001,.072,.066),(.34,x+.003,.088,.083),(.362,x-.008,.091,.086),
                (.38,x-.001,.081,.082),(.406,x-.001,.097,.091),(.468,x-.012,.096,.092),
                (.55,x-.023,.095,.093),(.593,x-.026,.110,.099),(.622,x-.013,.122,.112),
                (.68,x-.010,.115,.105),(.78,x-.004,.120,.114),(.907,x-.015,.128,.118)]
        trou=[]
        for y,mid,rx,rz in cuff:
            row=[]
            for a in angles:
                r=1+.036*cos(4*a+6*y)+.024*sin(7*a-3*y)
                row.append((mid+rx*r*cos(a),y+.009*cos(2*a+8*y),z+rz*r*sin(a)))
            trou.append(row)
        sheet('Soft twill trouser with compressed boot folds',trou,'ink')
        piping('Trouser outseam',[row[9 if s>0 else 27] for row in trou],.0027,'blue')

    # An underbodice is visible through the working coat's split fronts.
    loft('Madder waistcoat',[(0,.86,0,.136,.167),(0,1.04,0,.143,.17),
       (.007,1.19,0,.166,.202),(.012,1.33,0,.177,.216),(0,1.47,0,.126,.201),
       (0,1.54,0,.092,.121)],'umber',32)
    for j in range(5):
        y=1.06+.078*j
        profile=[(1.04,.143),(1.19,.175),(1.33,.187),(1.47,.126)]
        x=sample(profile,y)[0]
        egg('Waistcoat stud',(x+.003,y,-.013),(.009,.011,.011),'brass',True)
    # A paper pattern for each half of the body; the lightweight lower skirts
    # open towards the stride. Lift the front hem and extend the rear vent.
    cuts=[(.49,-.078,.244,.334),(.57,-.061,.244,.322),(.71,-.038,.220,.294),
          (.82,-.018,.198,.269),(.91,-.013,.173,.235),(.99,-.004,.151,.198),
          (1.06,.002,.157,.199),(1.15,.002,.172,.218),(1.24,.002,.188,.236),
          (1.32,.002,.184,.243),(1.40,-.002,.164,.263),(1.46,-.011,.147,.277),
          (1.50,-.012,.137,.245),(1.54,-.007,.107,.160),(1.552,-.003,.095,.119)]
    def surface(y,a,s,puff=0):
        cx,rx,rz=sample(cuts,y)
        tail=max(0,min(1,(.99-y)/.49))
        # Suppress side pleats at the waist as a belted garment would.
        folds=(cos(8*a+1.1)+.66*cos(13*a-1.4)+.4*sin(19*a))*.045*tail
        folds+=.016*sin(a*6+12*y)*min(1,abs(y-1.05)*3)
        hem=exp(-((y-.49)/.122)**2)
        # The garment rides forward on the leading thigh underneath the pocket.
        knee=(.078*tail+.081*exp(-((y-.837)/.135)**2)) if s>0 else .018*tail
        return V((cx+(rx*(1+folds)+puff)*cos(a)+knee*max(0,cos(a)),
                  y+hem*(.089*max(0,cos(a))-.046*max(0,-cos(a))+.013*sin(6*a+s)),
                  s*((rz*(1+folds)+puff)*sin(a)+.012*tail*sin(2.5*a+s))))
    def angle_at(y,u):
        gap=sample([(.49,.68),(.73,.51),(.99,.12),(1.07,.075),(1.25,.26),(1.40,.48),(1.55,.73)],y)[0]
        back_vent=.11*max(0,1-(y-.49)/.36)
        return gap+u*(pi-gap-back_vent)
    ys=sorted(set([v[0] for v in cuts]+[.49+1.062*i/26 for i in range(27)]))
    for s in [-1,1]:
        front=lambda y:angle_at(y,0)
        body=[[surface(y,angle_at(y,i/54),s) for i in range(55)] for y in ys]
        sheet('Indigo greatcoat • cut panel '+str(s),body,'night',wool,reverse=s<0,repeats=(4,6))
        # Folded-back facings, ochre lining and weighted hem.
        lining=[[surface(y,front(y)+.33*i/6,s,-.013) for i in range(7)] for y in ys]
        sheet('Visible ochre silk facing',lining,'amber',silk,reverse=s>0,repeats=(.4,5))
        sheet('Folded edge of front facing',[[lining[j][0],body[j][0]] for j in range(len(ys))],'amber',reverse=s>0)
        piping('Rolled opening seam',[r[0] for r in body],.0038,'umber')
        piping('Turned hem piping',body[0],.004,'blue2')
        for u in [.25,.62,.82]:
            pts=[surface(y,angle_at(y,u),s,.002) for y in ys]
            piping('Tailored vertical seam',pts,.0023,'blue2')
        # Folded notched lapels in a curved pattern following the bust.
        lapels=[(1.085,.095,.13),(1.16,.115,.29),(1.27,.28,.59),(1.356,.39,.73),
                (1.377,.409,.58),(1.398,.48,.78),(1.469,.59,.82),(1.513,.696,.768)]
        rows=[]
        for y,a,b in lapels:
            rows.append([surface(y,a+(b-a)*k/6,s,.012+.017*sin(pi*k/6)) for k in range(7)])
        sheet('Notched shawl lapel',rows,'blue2',reverse=s<0)
        piping('Grosgrain lapel binding',[row[-1] for row in rows],.003,'denim')
        # At the hip a patch pocket with a curved gusset and an angled flap.
        pocket=[]
        for j in range(6):
            y=.725+.131*j/5
            pocket.append([surface(y+.025*(k/10),.72+.48*k/10,s,.010+.008*sin(pi*k/10)*sin(pi*j/5)) for k in range(11)])
        sheet('Gusseted meter pocket',pocket,'blue',wool,reverse=s<0,repeats=(1,1))
        flap=[[surface(.827+.021*k/10-.018*sin(pi*k/10)+j*.045,.716+.49*k/10,s,.021) for k in range(11)] for j in (0,1)]
        sheet('Slanted pocket flap',flap,'blue2',reverse=s<0)
        piping('Pocket edge',flap[0],.0026,'denim')
        # A bias-cut half-cape slopes farther down the back.
        cape=[]
        for j in range(9):
            frac=j/8;row=[]
            for k in range(38):
                a=.58+(pi-.58)*k/37
                low=1.358-.076*(1-cos(a))*.5+.008*cos(a*7)*k/37
                y=low+(1.542-low)*frac
                puff=.008+.034*(1-frac)+.007*cos(9*a)*(1-frac)
                row.append(surface(y,a,s,puff))
            cape.append(row)
        sheet('Bias-cut weather cape',cape,'blue',wool,reverse=s<0,repeats=(3,1.5))
        piping('Cape rolled brim',cape[0],.003,'brass')
        piping('Cape narrow braid',[p+V((.001,.011,.0005*s)) for p in cape[0]],.002,'denim')
        # The back carries a small stitched sunburst inspired by the camera iris.
        for a in (1.8,2.13,2.46):
            pts=[surface(1.335+.19*k/10,a+.06*sin(pi*k/10),s,.025*(1-k/10)+.012) for k in range(11)]
            piping('Cape panel topstitch',pts,.0022,'denim')

    belt=[]
    for j in range(3):
        belt.append([surface(.989+.019*j+.010*cos(TAU*k/64),TAU*k/64,1,.009) for k in range(65)])
    sheet('Oil-darkened belt',belt,'leather',hide,repeats=(3,.5))
    for j in (0,2):piping('Belt edge stitch',belt[j],.002,'umber')
    for i in range(4):
        a=TAU*(i+.5)/4
        piping('Belt loop',[surface(.978+.065*k/4,a,1,.016) for k in range(5)],.008,'blue2')
    piping('Hand-forged belt frame',[(.174,1.029,-.035),(.174,1.029,.035),(.174,.988,.035),(.174,.988,-.035),(.174,1.029,-.035)],.006,'brass')
    piping('Buckle tongue',[(.176,1.009,-.038),(.179,1.009,.021)],.004,'brass')

    # The glass-plate case contains a full box-shaped gusset with rounded
    # corners and a curved flap; the latch is fitted to its outer face.
    px,py,pz=-.067,.858,.257
    bag=[]
    for j in range(7):
        t=j/6;row=[]
        growth=1-.12*abs(2*t-1)**6
        for k in range(41):
            a=TAU*k/40
            soft=lambda n:(1 if n>=0 else -1)*abs(n)**.36
            row.append(V((px+.118*growth*soft(cos(a)),py-.095+.189*t,pz+.035*growth*soft(sin(a)))))
        bag.append(row)
    sheet('Cordovan darkslide case • four stitched gussets',bag,'leather',hide,repeats=(3,1))
    for j in (0,6):piping('Case welt',bag[j],.0028,'umber')
    sheet('Flat case base',[[bag[0][i] for i in range(21)],[bag[0][40-i] for i in range(21)]],'leather')
    for i in range(3):
        box('Film holder • engraved silver tab',(px-.067+.066*i,py+.106,pz-.009),(.029,.023,.021),'silver',True)
    flap=[]
    for j,(yb,zb) in enumerate([(.103,-.030),(.111,-.013),(.108,.018),(.088,.038),(.043,.043),(.013,.040)]):
        flap.append([V((px+(k/6-1)*.113,py+yb+(.018*(k/6-1)**2 if j==5 else 0),pz+zb)) for k in range(13)])
    sheet('Oiled case lid',flap,'umber',hide,repeats=(2,1))
    for k in (0,-1):piping('Case lid stitch',[r[k] for r in flap],.0018,'lining')
    piping('Case flap saddle stitch',flap[-1],.002,'lining')
    box('Foldover clasp on case',(px,py+.022,pz+.044),(.028,.044,.012),'brass',True)
    box('Inset clasp',(px,py+.022,pz+.052),(.017,.018,.007),'umber')
    strap=[(.031,1.53,-.15),(.105,1.49,-.132),(.163,1.408,-.092),(.186,1.32,-.037),
          (.191,1.25,.038),(.159,1.17,.108),(.117,1.084,.164),(.05,.998,.209),(-.009,.941,.251)]
    hideband=[[V(p)+V((0,-.014,.013)),V(p)+V((.002,.014,-.013))] for p in strap]
    sheet('Vegetable-tanned camera-case shoulder sling',hideband,'leather',hide,repeats=(.25,4))
    for k in (0,1):piping('Sling edge stitch',[row[k] for row in hideband],.0019,'lining')
    # Single pale surveyor's iris stitched near each coat hem in running stitch.
    for s in (-1,1):
        for i in range(6):
            angle=TAU*i/6
            coords=[]
            for j in range(6):
                t=j/5; a=1.53+.096*cos(angle+.72*t)*(1-.56*t)
                y=.578+.032*sin(angle+.72*t)*(1-.56*t)
                coords.append(surface(y,a,s,.004))
            piping('Embroidered aperture blade',coords,.0017,'denim')
    # A tied foulard with a woven diamond, a rolled hem and a pair of silk
    # tails. The fabric twists broadside in the wind to expose its patterned face.
    wrap=[]
    for j in range(11):
        t=j/10;row=[]
        for i in range(57):
            a=TAU*i/56
            y=1.49+.118*t-.029*cos(a-.25)*(1-t)+.013*sin(2*a+t)
            r=.103+.036*sin(pi*t)+.008*cos(5*pi*t+.6*sin(a))+.008*(1-t)
            row.append((r*cos(a),y,1.08*r*sin(a)))
        wrap.append(row)
    sheet('Saffron foulard • bias wrapped',wrap,'sun',silk,repeats=(4,.9))
    piping('Rolled scarf hem',wrap[-1],.003,'amber')
    egg('Folded knot',(-.041,1.53,.131),(.066,.047,.044),'amber')
    for index in range(2):
        rows=[]
        for j in range(24):
            t=j/23
            x=-.046-(.48 if index==0 else .35)*t
            z=.12+.125*sin(2.2*t)-.065*t if index==0 else .10+.08*t
            y=1.54-.17*sin(2.33*t)+.047*sin(6*t) if index==0 else 1.517-.10*sin(1.9*t)-.025*t
            w=.051+.019*sin(pi*t)-.014*t
            angle=(.98 if index==0 else .48)+1.8*t
            row=[]
            for i in range(11):
                u=i/5-1;f=.009*sin(pi*(u+1))+.013*(1-u*u)
                row.append((x+.014*t*t*u,y+u*w*sin(angle)+f,z+u*w*cos(angle)+f))
            rows.append(row)
        sheet('Jacquard scarf tail '+str(index+1),rows,'sun',silk,repeats=(1,4))
        for edge in (0,10):
            piping('Scarf selvedge',[r[edge] for r in rows],.0028,'sunlit')
        for k in range(11):
            p=V(rows[-1][k])
            piping('Silk fringe',[p,p+V((-.015-.005*(k%2),-.013+.003*k,0))],.0016,'sunlit')

build_ione_wardrobe()
