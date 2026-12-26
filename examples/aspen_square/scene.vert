#version 300 es
precision highp float;
invariant gl_Position;
layout(location=0) in vec3 position;
layout(location=1) in vec3 normal;
layout(location=2) in vec3 centre;
layout(location=3) in vec3 size;
layout(location=4) in vec3 angles;
layout(location=5) in vec3 pigment;
layout(location=6) in vec3 surface;
uniform vec3 eye, rightV, upV, forwardV;
uniform vec2 lens;
out vec3 wp, wn, lp, unitPos;
flat out vec3 color, attrs, dims;
mat2 rot(float a){float s=sin(a),c=cos(a);return mat2(c,s,-s,c);}
vec3 turn(vec3 v){
    v.xy=rot(angles.z)*v.xy;
    v.yz=rot(angles.y)*v.yz;
    v.zx=rot(angles.x)*v.zx;
    return v;
}
uniform vec3 viewer;
uniform bool shadowPass,mirrorPass,skipClip;
uniform vec2 vanityPlane;
uniform float plane,receiverTop;
uniform vec2 pixelOffset;
uniform float time;
out vec3 lc;
vec3 sun(vec3 p){
    return vec3((p.x-.56*p.y)/64.,(p.z-.44*p.y)/61.,(9.-p.y)*.044);
}
void main(){
    // Reject whole instances in the individual GPU view. The CPU list is
    // intentionally conservative because the primary and mirror share it.
    if(!shadowPass&&!skipClip&&surface.x!=15.&&surface.x!=25.&&surface.x!=27.){
        float radius=.81*length(size)+(surface.x==30.?.19:.024);
        vec3 c=centre-eye;
        float distanceZ=dot(c,forwardV);
        vec2 edge=abs(vec2(dot(c,rightV),dot(c,upV)))-distanceZ*lens;
        float mirrorDist=vanityPlane.y!=0.?(centre.x-vanityPlane.x)*vanityPlane.y:centre.y-plane;
        if(distanceZ+radius<.04||any(greaterThan(edge,radius*sqrt(1.+lens*lens)+.004*abs(distanceZ)))||
           (mirrorPass&&(mirrorDist+radius<.005||surface.x==13.||surface.x==21.||
            (receiverTop<lens.y&&dot(c,upV)-distanceZ*receiverTop>
              radius*sqrt(1.+receiverTop*receiverTop)+.005*abs(distanceZ))))){
            gl_Position=vec4(2.,2.,2.,1.);
            return;
        }
    }
    unitPos=position;
    lp=position*size;
    wp=centre+turn(lp);
    wn=normalize(turn(normal/size));
    if(surface.x==30.&&!shadowPass){
        float gust=sin(1.44*time+.62*centre.x+.54*centre.z)+.36*sin(3.21*time+centre.y);
        float tip=(position.y+.5)*min(size.y,1.416);
        wp.x+=tip*(.038*gust+.013*sin(4.23*time+centre.z*12.));
        wp.z+=tip*.022*cos(1.674*time+centre.x*.856);
    }
    if(surface.x==15.||surface.x==25.||(surface.x==27.&&abs(surface.y)>0.)){
        vec3 pivot=centre;
        if(surface.x!=27.){
            pivot.xz=(vec2(floor(surface.y/4096.),mod(surface.y,4096.))-2048.)/40.;
            pivot.y=floor(centre.y/3.2)*3.2+1.216;
        }
        float r=length((viewer-pivot)*vec3(surface.x==27.?.57:1.,1.1,1.));
        wp.x+=(surface.x==27.?sign(surface.y)*size.x:1.264)*(1.-smoothstep(.87,2.07,r));
    }
    color=pigment;attrs=surface;dims=size;
    lc=sun(wp)*.5+.5;
    vec3 d=wp-eye;
    float z=dot(d,forwardV), n=.046, f=169.;
    gl_Position=vec4(dot(d,rightV)/lens.x,dot(d,upV)/lens.y,((f+n)*z-2.*f*n)/(f-n),z);
    if(shadowPass)gl_Position=vec4(sun(wp),1.);
    else gl_Position.xy+=pixelOffset*gl_Position.w;
}
