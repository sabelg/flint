#version 300 es
precision highp float;
layout(location=0) in vec3 position;
layout(location=1) in vec3 normal;
layout(location=2) in vec3 centre;
layout(location=3) in vec3 size;
layout(location=4) in vec3 angles;
layout(location=5) in vec3 pigment;
layout(location=6) in vec3 surface;
uniform vec3 eye, rightV, upV, forwardV;
uniform vec2 lens;
uniform bool shadowPass,mirrorPass;
uniform vec3 handAngles;
uniform float platter,vu;
uniform vec4 sash;
// Time, opening fraction, gust pressure, lateral component.
uniform vec4 breeze;
out vec3 wp, wn, lp, unitPos;
flat out vec3 color, attrs, dims;
mat2 rot(float a){float s=sin(a),c=cos(a);return mat2(c,s,-s,c);}
vec3 turn(vec3 v){
    v.xy=rot(angles.z)*v.xy;
    v.yz=rot(angles.y)*v.yz;
    v.zx=rot(angles.x)*v.zx;
    return v;
}
// Folded cloth is pinned at the top. The free edge catches more air than
// the gathered outside edge. Delayed waves travel down and across the folds.
vec3 billow(float x,float drop,float pleat){
    // The gathered cloth fans towards the glass below the rail. The
    // innermost pleats flatten as the loose edge unfurls.
    float spread=smoothstep(0.,.36,drop);
    float inner=smoothstep(-.45,.51,x*surface.y);
    float fold=spread*(.043-.171*inner-(.12+.56*inner)*pleat);
    // Lower folds ride over the projecting wooden sill.
    float hem=smoothstep(.62,.855,drop);
    fold=mix(fold,.116-.038*inner-.69*pleat,hem);
    float side=surface.y,u=x*side;
    float edge=smoothstep(-.53,.51,u);
    float t=breeze.x+.33*side;
    float wave=sin(2.83*t-5.1*drop+1.8*u+.72*sin(1.64*t));
    float ripple=sin(5.3*t-9.2*drop-3.2*u+side);
    float load=breeze.y*(.22+.78*edge)*drop*(2.-drop);
    float swing=(.16+.27*breeze.z+.095*wave+.025*ripple+.065*side*breeze.w)*load;
    float bow=(.078+.246*breeze.z+.081*wave+.039*ripple)*load;
    bow*=(1.32-.62*smoothstep(.06,.57,u))*(1.-hem*(.72-.44*inner));
    // Keep fabric behind the speaker and above the floor as the hem lifts.
    float lift=(swing*swing+bow*bow)*.38+.027*load*(1.+ripple);
    return vec3(side*swing,lift,fold+bow);
}
void main(){
    lp=position*size;
    // Arc each leaf around the midrib and bend its tip under its own weight.
    vec3 N=normal;
    if(surface.x==17.){
        float f=position.y+.5;
        lp.z+=size.y*(.277*f*f-.101)+size.x*.248*abs(position.x);
        N=normalize(normal/size);
        N.xy-=N.z*vec2(.248*sign(position.x),.554*f);
        N*=size;
        if(breeze.y>0.){
            // Independent blade flex above the stem joint, with a faster,
            // smaller torsion about the central vein.
            float t=breeze.x*(4.3+2.1*surface.z)+12.*surface.z;
            float air=breeze.y*(1.-smoothstep(2.5,6.,length(centre.xz-sash.xz)));
            float tip=smoothstep(.16,1.,f)*air*(.36+.85*breeze.z);
            mat2 flutter=rot(tip*(.18*sin(t)+.066*sin(1.73*t)));
            mat2 twist=rot(.34*tip*sin(1.27*t+.9));
            vec2 joint=vec2(-.37*size.y,-.096*size.y);
            lp.yz=joint+flutter*(lp.yz-joint);
            lp.xz=twist*lp.xz;
            vec3 blade=N/size;
            blade.yz=flutter*blade.yz;blade.xz=twist*blade.xz;
            N=blade*size;
        }
    }
    wp=centre+turn(lp);
    wn=normalize(turn(N/size));
    bool drape=surface.x==16.&&surface.y!=0.;
    if(drape){
        float drop=.5-position.y;
        float slope=-size.z*normal.x/normal.z;
        vec3 offset=billow(position.x,drop,lp.z);
        // Differentiate the displaced weave so highlights follow each fold.
        vec3 across=vec3(size.x,0.,slope)
                    +100.*(billow(position.x+.01,drop,lp.z+.01*slope)-offset);
        vec3 along=vec3(0.,size.y,0.)+100.*(billow(position.x,drop-.01,lp.z)-offset);
        wn=normalize(cross(across,along));
        wp+=offset;
    }
    if(breeze.y>0.&&(surface.x==17.||surface.x==38.)){
        // One continuous field carries both the stalks and leaves. Bending
        // vanishes at the soil line and fades with distance into the room.
        float h=max(0.,wp.y-surface.y);
        float reach=1.-smoothstep(2.5,6.,length(wp.xz-sash.xz));
        float phase=breeze.x*3.57+wp.x*1.6-h*2.35;
        float strength=breeze.y*reach;
        vec2 slope=strength*vec2(.18*breeze.w+.078*sin(phase),
                                  .037+.155*breeze.z+.056*cos(phase));
        float bend=h*h/(h+.17);
        wp.xz+=bend*slope;
        wp.y-=.5*bend*dot(slope,slope);
        wn.y-=dot(wn.xz,slope)*(1.-.0289/((h+.17)*(h+.17)));
        wn=normalize(wn);
    }
    // The rest angle and pivot offset are part of each authored hand.
    if(surface.x>=22. && surface.x<=24.){
        mat2 rest=rot(angles.y),live=rot(handAngles[int(surface.x)-22]);
        vec2 offset=vec2(surface.y,0.);
        wp.yz=centre.yz-rest*offset+live*(lp.yz+offset);
        wn.yz=live*transpose(rest)*wn.yz;
    }
    if(surface.x==25. || surface.x==26.){
        wp.zx=centre.zx+rot(-platter)*lp.zx;
        wn.zx=rot(-platter)*wn.zx;
    }
    if(surface.x==28.)wp.x-=.0038*vu;
    if(surface.x>=35. && surface.x<=37.)wp.x+=surface.y*sash.w;
    unitPos=position;
    color=pigment;attrs=surface;dims=size;
    vec3 d=wp-eye;
    float z=dot(d,forwardV), n=shadowPass?0.07:0.035, f=24.;
    gl_Position=vec4(dot(d,rightV)/lens.x,dot(d,upV)/lens.y,((f+n)*z-2.*f*n)/(f-n),z);
    if(shadowPass && (drape || surface.x==17. || surface.x>=35. || ((surface.x>=22. && surface.x<=24.) || surface.x==5. || surface.x==4. || surface.x==9. || (distance(centre,eye)<.45 && size.y<.16))))gl_Position=vec4(0,0,-2,1);
    if(mirrorPass && surface.x==7.)gl_Position=vec4(0,0,-2,1);
}
