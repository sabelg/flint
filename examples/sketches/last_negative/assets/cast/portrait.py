"""Portrait sculpt in the cast author's Y-up head coordinates (+X is forward)."""
from bisect import bisect_right
from math import atan2, exp

def build_ione_portrait():
    skin = shader('Ione | warm skin, cheek stain and sun freckles', .0, .49)
    eye = shader('Ione | tear film and hazel iris', .0, .22)
    hair = shader('Ione | dressed umber hair', .0, .55)
    felt = shader('Ione | finely blocked indigo felt', .0, .86)
    def mesh(name, vertices, faces, color, material=skin):
        ob = obj(name, vertices, faces, 'skin', True)
        ob.data.materials[0] = material
        layer = ob.data.color_attributes['Pigment']
        for loop in ob.data.loops:
            layer.data[loop.index].color_srgb = (*[min(1,max(0,c/255)) for c in color[loop.vertex_index]],1)
        return ob
    def grid(n, m, closed=False, reverse=False):
        faces=[]
        for j in range(m-1):
            for i in range(n if closed else n-1):
                a=j*n+i;b=j*n+(i+1)%n
                faces.append((a,a+n,b+n,b) if reverse else (a,b,b+n,a+n))
        return faces
    def mix(a,b,t):
        t=min(1,max(0,t));return tuple(x+(y-x)*t for x,y in zip(a,b))
    def sat(t):return min(1,max(0,t))
    def gaussian(z,y,cz,cy,w,h):return exp(-((z-cz)/w)**2-((y-cy)/h)**2)

    # Anatomical cross sections from mental point through the temporal ridge.
    sections=[
        (1.611,.047,.026,.026),(1.629,.049,.060,.057),(1.649,.041,.087,.085),
        (1.674,.031,.105,.100),(1.709,.020,.120,.117),(1.746,.013,.129,.129),
        (1.784,.007,.137,.138),(1.825,.002,.142,.141),(1.871,-.001,.149,.142),
        (1.909,-.008,.151,.141),(1.949,-.015,.146,.135),(1.984,-.024,.124,.116),
        (2.013,-.030,.087,.086),(2.031,-.033,.001,.001)]
    levels=[row[0] for row in sections]
    def profile(y):
        i=min(len(sections)-2,max(0,bisect_right(levels,y)-1))
        a,b=sections[i:i+2];left=sections[max(0,i-1)];right=sections[min(len(levels)-1,i+2)]
        h=b[0]-a[0];t=sat((y-a[0])/h)
        # Hermite interpolation keeps the brow and jaw transitions continuous.
        return tuple((2*t**3-3*t*t+1)*a[k]+(t**3-2*t*t+t)*h*(b[k]-left[k])/(b[0]-left[0])
                     +(-2*t**3+3*t*t)*b[k]+(t**3-t*t)*h*(right[k]-a[k])/(right[0]-a[0]) for k in (1,2,3))
    def mouth(z):
        k=z/.045
        return 1.706+.0028*k*k+.0019*exp(-((abs(k)-.34)/.24)**2)+.0010*k
    def relief(z,y):
        u=abs(z)
        # Bony brow, orbital cup, zygomatic volume and tapering cheek hollow.
        d=.012*gaussian(u,y,.063,1.864,.046,.014)-.014*gaussian(u,y,.064,1.832,.039,.021)
        d+=.016*gaussian(u,y,.084,1.783,.039,.032)-.010*gaussian(u,y,.102,1.737,.028,.037)
        d+=.006*gaussian(u,y,.041,1.748,.051,.025)+.010*gaussian(z,y,0,1.657,.056,.022)
        # One continuous bridge and tip with attached alae and paired nostril recesses.
        bridge=.010+.047*sat((1.858-y)/.081)
        d+=bridge*exp(-(z/(.013+.006*sat((1.851-y)/.072)))**2)*exp(-((y-1.804)/.054)**4)
        d+=.040*gaussian(z,y,0,1.776,.016,.013)+.021*gaussian(u,y,.0215,1.767,.010,.0095)
        d-=.015*gaussian(u,y,.0175,1.761,.007,.0043)
        d+=.0033*gaussian(u,y,.009,1.737,.004,.015)-.0031*gaussian(z,y,0,1.735,.005,.013)
        line=mouth(z);width=exp(-(z/.040)**4)
        d+=width*(.007*exp(-((y-line-.005)/.007)**2)+.008*exp(-((y-line+.007)/.007)**2)-.003*exp(-((y-line)/.0025)**2))
        return d
    def front(z,y):
        cx,rx,rz=profile(y);t=sqrt(max(0,1-(z/rz)**2))
        return cx+rx*t**.77+relief(z,y)*t**.67
    def pigment(z,y,frontness):
        u=abs(z);cheek=gaussian(u,y,.081,1.778,.044,.027)
        c=mix((178,121,94),(188,108,85),cheek*.52)
        c=mix(c,(134,87,81),gaussian(u,y,.062,1.826,.044,.014)*.47)
        c=mix(c,(126,86,78),gaussian(u,y,.065,1.852,.042,.012)*.32)
        c=mix(c,(211,147,109),gaussian(z,y,0,1.788,.018,.050)*.31)
        c=mix(c,(115,62,51),gaussian(u,y,.0172,1.761,.0073,.0032)*.85)
        c=mix(c,(165,87,82),exp(-(z/.041)**4)*exp(-((y-mouth(z))/.011)**4)*.86)
        c=mix(c,(107,63,64),exp(-(z/.041)**4)*exp(-((y-mouth(z))/.0024)**2)*.93)
        c=mix(c,(206,136,113),gaussian(z,y,0,1.696,.025,.004)*.6)
        c=mix(c,(180,116,89),gaussian(z,y,0,1.911,.11,.039)*.16)
        variation=2.2*sin(z*107+y*87)*cos(z*48-y*72)+.8*cos(y*1901+z*1411)
        return tuple(q+variation for q in mix((154,102,83),c,frontness))
    n,m=112,73;vs=[];cs=[]
    for j in range(m):
        y=levels[0]+(levels[-1]-levels[0])*j/(m-1);cx,rx,rz=profile(y)
        for i in range(n):
            raw=TAU*i/n; a=raw-.52*sin(raw);fr=cos(a);z=rz*sin(a)
            x=front(z,y) if fr>=0 else cx+rx*fr
            vs.append((x,y,z));cs.append(pigment(z,y,max(fr,0)**.22))
    faces=grid(n,m,True,True);faces.extend([tuple(range(n)),tuple(reversed(range((m-1)*n,m*n)))])
    face=mesh('Facial planes | joined cheek, nose, philtrum and jaw',vs,faces,cs)
    # A packed, seam-aware albedo pass carries subtle pigment and expression lines
    # below the vertex spacing. Import as a standard sRGB PNG for Blender and glTF.
    from tempfile import TemporaryDirectory
    from struct import pack
    import zlib
    local=random.Random(427)
    width,height=512,256
    pigment_rows=bytearray()
    az=[TAU*(i+.5)/width for i in range(width)]
    angles=[raw-.52*sin(raw) for raw in az]
    fr=[max(cos(a),0)**.22 for a in angles]
    for row in range(height):
        y=levels[0]+(levels[-1]-levels[0])*(1-(row+.5)/height)
        rz=profile(y)[2];pigment_rows.append(0)
        for i,a in enumerate(angles):
            z=rz*sin(a);u=abs(z);tone=pigment(z,y,fr[i])
            mottling=1.05*sin(197*y+2*cos(181*z))*sin(151*z+1.6*cos(171*y))
            pores=local.gauss(0,.72)
            # Subtle infraorbital and smile creases follow the cheek anatomy.
            crescent=gaussian(u,y,.064,1.810+.9*(u-.064)**2,.028,.0017)
            smile=gaussian(u,y,.032+(1.753-y)*.38,1.733,.0028,.021)
            dy=abs(u-.018)
            nostril=gaussian(u,y,.019,1.762+dy*.12,.0057,.0024)
            tone=mix(tone,(123,77,65),fr[i]*(.18*crescent+.21*smile+.89*nostril))
            for k in range(3):pigment_rows.append(round(min(255,max(0,tone[k]+mottling+pores))))
    def chunk(key,data):return pack('>I',len(data))+key+data+pack('>I',zlib.crc32(key+data)&0xffffffff)
    png=(b'\x89PNG\r\n\x1a\n'+chunk(b'IHDR',pack('>2I5B',width,height,8,2,0,0,0))+
         chunk(b'IDAT',zlib.compress(pigment_rows,7))+chunk(b'IEND',b''))
    with TemporaryDirectory() as work:
        path=Path(work)/'ione-complexion.png';path.write_bytes(png)
        img=bpy.data.images.load(str(path));img.name='Ione | complexion';img.pack()
    img.filepath='//ione-complexion.png'
    pigment_mat=skin.copy();pigment_mat.name='Ione | silver-process complexion'
    bs=pigment_mat.node_tree.nodes.get('Principled BSDF')
    tex=pigment_mat.node_tree.nodes.new('ShaderNodeTexImage');tex.image=img
    pigment_mat.node_tree.links.new(tex.outputs['Color'],bs.inputs['Base Color'])
    face.data.materials[0]=pigment_mat
    uv=face.data.uv_layers.new(name='Portrait')
    face_attr=face.data.color_attributes['Pigment']
    for poly in face.data.polygons:
        seam=max(face.data.loops[i].vertex_index%n for i in poly.loop_indices)==n-1
        for idx in poly.loop_indices:
            j,i=divmod(face.data.loops[idx].vertex_index,n)
            u=i/n if not(seam and i==0) else 1
            uv.data[idx].uv=(u,j/(m-1))
            face_attr.data[idx].color=(1,1,1,1)
    # The narrow tear-film surface is visible only inside the almond-shaped lids.
    for side in (-1,1):
        def rim(t,upper):
            z=(.027+.073*t)*side; bulge=max(0,sin(pi*t))**.79
            y=1.824+.006*t+.001*side+( .0094 if upper else -.0072)*bulge
            return z,y
        def eye_point(t,h):
            z,y0=rim(t,False);_,y1=rim(t,True)
            y=y0+(y1-y0)*h
            return (front(z,y)+.003+.0075*sin(pi*t)*sin(pi*h),y,z)
        vs=[];cs=[];nx,ny=39,12
        for j in range(ny):
            for i in range(nx):
                t=i/(nx-1);h=j/(ny-1);p=eye_point(t,h);vs.append(p);_,y,z=p
                r=sqrt(((z-side*.064-.002)/.0142)**2+((y-1.828-.0008*side)/.0145)**2)
                theta=atan2(y-1.828,z-side*.064)
                color=mix((173,143,134),(218,200,180),sin(pi*t)*sin(pi*h)**.6)
                if r<1:
                    color=mix((39,48,43),(106,105,72),sin(pi*r)**.8)
                    color=mix(color,(159,126,70),.32*(.5+.5*cos(theta*20+r*10)))
                    color=mix((24,31,29),color,sat((r-.44)*8))
                color=mix(color,(249,238,205),gaussian(z,y,side*.064+.002,1.8317,.0026,.0026))
                cs.append(color)
        mesh('Exposed cornea | hazel iris and lacrimal corners',vs,grid(nx,ny,reverse=side>0),cs,eye)
        for upper in [False,True]:
            vs=[];cs=[];nx=34;ny=5
            for j in range(ny):
                h=j/(ny-1)
                for i in range(nx):
                    t=i/(nx-1);z,y=rim(t,upper);bulge=max(0,sin(pi*t))**.6
                    y+=h*(.014 if upper else -.009)*bulge
                    x=front(z,y)+.003*(1-h)+.0016*sin(pi*h)*bulge-.0006*h
                    vs.append((x,y,z))
                    base=pigment(z,y,1)
                    cs.append(mix(base,(69,47,43) if upper else (157,101,88),(.87 if upper else .55)*exp(-h*7)*bulge))
            lid=mesh('Upper eyelid and lash line' if upper else 'Lower eyelid transition',vs,grid(nx,ny,reverse=(side>0)==upper),cs)
            lid.shape_key_add(name='Basis')
            blink=lid.shape_key_add(name='Blink')
            blink.value=0
            for j in range(ny):
                h=j/(ny-1)
                for i in range(nx):
                    t=i/(nx-1);z,y0=rim(t,False);_,y1=rim(t,True)
                    x,y,_=vs[j*nx+i]
                    closure=((y0+.16*(y1-y0))- (y1 if upper else y0))*(1-h)**.70
                    # The outside surface slides over (and occludes) the hidden corneal bulge.
                    y+=closure
                    raised=.0128*sin(pi*t)*max(0,1-h)**.7
                    blink.data[j*nx+i].co=pos((front(z,y)+.003*(1-h)+raised,y,z))

        vs=[];cs=[];n=26
        for j in range(4):
            h=j/3
            for i in range(n):
                t=i/(n-1);z=side*(.029+.078*t)
                y=1.858+.012*sin(t*pi*.95)-.004*t+.003*side*(1-t)+(.5-h)*(.0072*(1-t)**.55+.0012)*max(.08,sin(pi*t)**.30)
                vs.append((front(z,y)+.0007+.0008*sin(pi*h),y,z))
                cs.append(mix((69,51,47),(107,75,62),(.5+.5*sin(i*4.8+j*1.2))*.65))
        mesh('Tapered brow | individual pigment strokes',vs,grid(n,4,reverse=side<0),cs,hair)
        for k in range(13):
            t=.07+k*.066;z=side*(.03+.076*t);y=1.858+.012*sin(t*pi*.95)-.004*t+.003*side*(1-t)
            wire('Brow hair',[(front(z,y)+.0022,y-.001,z),(front(z+side*.002,y+.0021)+.002,y+.0021,z+side*.002)],.00054,'hair')
        # The ears have a joined helix, antihelix ridge and a recessed concha.
        vs=[];cs=[];n,m=28,9
        for j in range(m):
            rad=(j+.01)/(m-1+.01)
            for i in range(n):
                a=TAU*i/n;y=1.793+.046*rad*cos(a);x=-.025+.031*rad*sin(a)-.008*rad*cos(a)
                arch=.016*exp(-((rad-.82)/.15)**2)+.008*exp(-((rad-.36)/.22)**2)
                z=side*(.128+arch+.005*cos(a)*rad)
                vs.append((x,y,z));cs.append(mix((142,82,70),(192,124,98),sat(arch/.017)))
        mesh('Ear | rolled helix and concha',vs,grid(n,m,True,reverse=side<0),cs)
        egg('Hammered brass ear stud',(-.023,1.750,side*.137),(.007,.008,.005),'edge',True)
        # A handful of sun freckles is larger at the cheek and smaller near the nose.
        local=random.Random(91+side)
        for k in range(16):
            z=side*local.uniform(.032,.103);y=local.gauss(1.789,.007)
            r=local.uniform(.00075,.00155);v=[]
            for i in range(7):
                a=TAU*i/7;zz=z+r*cos(a);yy=y+r*.78*sin(a)
                v.append((front(zz,yy)+.00055,yy,zz))
            mesh('Sun freckle',v,[tuple(range(7))[::-1]],[(145,91,70)]*7)
    # Vermilion is a sculpted surface with a cupid's bow, two lower lobes, and a fine closed seam.
    for upper in (True,False):
        vs=[];cs=[];nx,ny=47,7
        for j in range(ny):
            t=j/(ny-1)
            for i in range(nx):
                k=2*i/(nx-1)-1;z=.046*k;line=mouth(z);edge=max(.002,(1-k*k))**.66
                amplitude=(.006+.004*exp(-((abs(k)-.31)/.22)**2) if upper else .0103)*edge
                y=line+(t*amplitude if upper else -t*amplitude)
                x=front(z,y)+.0006+edge*(.0038 if upper else .0045)*sin(pi*t)
                vs.append((x,y,z))
                col=mix((106,61,58),(173,100,89) if upper else (181,111,99),sat(t*3.5))
                col=mix(col,pigment(z,y,1),sat((t-.59)/.41))
                cs.append(mix(col,pigment(z,y,1),abs(k)**6))
        mesh('Sculpted upper lip' if upper else 'Sculpted lower lip',vs,grid(nx,ny,reverse=upper),cs)
    # Scalp coverage follows an irregular swept hairline from brow to nape.
    def lock_point(a,h):
        fr=cos(a);z=sin(a)
        bottom=1.814+.111*max(0,fr)**2-.110*max(0,-fr)**.7+.053*abs(z)**3
        bottom-=.036*exp(-((abs(a)-1.65)/.2)**2)
        bottom+=.014*sin(2*a+.4)+.009*sin(3*a-.8)-.008*exp(-((a-.2)/.16)**2)
        y=bottom+(2.025-bottom)*h;cx,rx,rz=profile(y)
        rr=.007+.009*sin(pi*h)
        x=cx+(rx+rr)*((fr**.77 if fr>0 else fr))
        if fr>0:x+=.003
        return V((x,y,(rz+rr)*z))
    vs=[];cs=[];n,m=76,13
    for j in range(m):
        for i in range(n):
            a=-pi+TAU*i/n;h=j/(m-1);vs.append(lock_point(a,h))
            cs.append(mix((49,37,36),(72,53,47),.15+.55*(.5+.5*sin(15*a-3*h))))
    mesh('Scalp | asymmetric swept hairline',vs,grid(n,m,True,True),cs,hair)
    for i in range(39):
        a=-pi+(i+.12*sin(i*2.2))*TAU/39
        vs=[];cs=[];nx,ny=5,12;drift=(.38 if a>.05 else -.27)
        for j in range(ny):
            h=j/(ny-1);aa=a+drift*h**.8
            for k in range(nx):
                w=(k/(nx-1)-.5)*.18*max(.06,sin(pi*h)**.42)
                p=lock_point(aa+w,.002+.98*h)
                push=(.0009+.0024*sin(pi*(k+.15)/(nx+.2)))*sin(pi*h)**.55
                p+=V((cos(aa)*push,0,sin(aa)*push));vs.append(p)
                cs.append(mix((46,35,35),(96,69,56),(.22+.15*cos(i*3.7)+.34*sin(pi*k/4))*sin(pi*h)**.23))
        mesh('Comb wave | broad strand',vs,grid(nx,ny,reverse=True),cs,hair)
    # Low braided bun: three intertwined tapered gathers.
    egg('Chignon foundation',(-.173,1.791,-.014),(.071,.078,.091),'hair')
    for side in [-1,1]:
        pts=[];rs=[]
        for j in range(27):
            t=j/26;a=side*pi+3.4*pi*t
            pts.append((-.157-.071*sin(pi*t),1.792+(.057+.009*cos(a*2))*cos(a),-.014+.072*sin(a)))
            rs.append(.007+.012*sin(pi*t)**.5)
        tube('Woven nape roll',pts,rs,'curl',10)
    # Hand-blocked felt hat; the welt lifts at one temple and pinches at the crown.
    def hat(a,ring):
        x0,y,rx,rz=ring
        brim=max(0,(rx-.151)/.108)
        pin=.011*exp(-((abs(abs(a)-.83))/.38)**2)*sat((y-1.973)/.07)
        return V((x0+(rx-pin)*cos(a), y+.018*cos(a)+.013*sin(a)+brim*(.016*cos(2*a-.8)-.011*sin(3*a+.3)),(rz-pin)*sin(a)))
    rings=[(-.018,1.957,.147,.140),(-.020,1.945,.201,.180),(-.025,1.947,.251,.220),
           (-.026,1.951,.269,.230),(-.026,1.956,.270,.230),(-.025,1.960,.251,.217),
           (-.019,1.957,.202,.180),(-.021,1.968,.165,.153),(-.022,1.978,.157,.149),
           (-.026,2.009,.152,.142),(-.033,2.057,.144,.132),(-.040,2.087,.131,.116),
           (-.045,2.103,.108,.097),(-.041,2.096,.077,.065),(-.038,2.081,.045,.039),
           (-.038,2.084,.002,.002)]
    vs=[];cs=[];n=64
    for j,r in enumerate(rings):
        for i in range(n):
            a=i*TAU/n;vs.append(hat(a,r))
            col=mix((40,57,72),(67,87,99),.38+.18*sin(3*a+.22*j)+.09*cos(a*19+3*j))
            if j in (3,4):col=mix(col,(117,110,92),.55)
            cs.append(col)
    mesh('Felt | dipped brim and pinched alpine crown',vs,grid(n,len(rings),True,True),cs,felt)
    for y,inch in [(1.976,.003),(1.980,.0025),(2.003,.002)]:
        vs=[];cs=[];n=64
        for j in (0,1):
            for i in range(n):
                a=TAU*i/n
                vs.append(hat(a,(-.022,y+j*inch,.160-(y-1.976)*.17,.150-(y-1.976)*.17)))
                cs.append(mix((97,69,53),(155,111,66),.47+.35*sin(i*.5)))
        mesh('Silk hatband | embroidered cord',vs,grid(n,2,True,True),cs,felt)
    # Teardrop brass brooch capped with a dark green stone.
    egg('Hat brooch | chased brass',(.041,1.995,.143),(.015,.023,.005),'edge',True)
    egg('Smoky cabochon',(.041,1.995,.148),(.010,.017,.003),'iris',True)

build_ione_portrait()
