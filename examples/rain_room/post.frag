#version 300 es
precision highp float;
precision highp sampler2D;
uniform sampler2D image,depthMap;
uniform vec2 screen,lens;
uniform float exposure;
uniform bool bloom;
out vec4 outColor;
float hash(vec2 p){return fract(52.982*fract(dot(p,vec2(.06711056,.00583715))));}
vec3 pos(vec2 uv){
    float d=.035*24./(24.-texture(depthMap,uv).r*(24.-.035));
    return vec3((uv*2.-1.)*lens,1.)*d;
}
void main(){
    vec2 q=gl_FragCoord.xy/screen;
    vec3 p=pos(q);
    vec3 norm=normalize(cross(dFdy(p),dFdx(p)));
    float ao=0.,ang=hash(gl_FragCoord.xy)*6.283;
    for(int i=0;i<16;i++){
        float t=(float(i)+.5)/16.;
        vec2 duv=vec2(cos(ang),sin(ang))*(.009+.15*t*t)/(lens*p.z);
        vec3 d=pos(q+duv)-p;
        ao+=max(0.,dot(norm,d)/(length(d)+.0001)-.09)*(1.-smoothstep(.02,.44,length(d)));
        ang+=2.39996;
    }
    vec4 mainSample=texture(image,q);
    vec3 col=mainSample.rgb*clamp(1.-ao*.134,.31,1.);
    if(mainSample.a<.5){
        vec3 outside=textureLod(image,q,1.62).rgb;
        col=mix(col,outside,.61);
    }
    if(bloom){
        vec3 light=vec3(0.);
        for(int i=1;i<=5;i++){
            vec2 o=exp2(float(i))*.83/screen;
            vec3 b=textureLod(image,q+o,float(i)).rgb+textureLod(image,q-o,float(i)).rgb;
            o.x=-o.x;
            b+=textureLod(image,q+o,float(i)).rgb+textureLod(image,q-o,float(i)).rgb;
            light+=max(b*.25-.39,vec3(0.));
        }
        col+=.121*light;
        vec3 halo=textureLod(image,q,5.45).rgb;
        col+=vec3(.113,.064,.026)*max(0.,halo.r-.52);
    }
    // Soften only high-contrast undersampled edges in the resolved frame.
    vec2 px=1./screen;
    vec3 a=texture(image,q+vec2(px.x,0.)).rgb;
    vec3 b=texture(image,q-vec2(px.x,0.)).rgb;
    vec3 c=texture(image,q+vec2(0.,px.y)).rgb;
    vec3 d=texture(image,q-vec2(0.,px.y)).rgb;
    float edge=smoothstep(.08,.51,length(a-b)+length(c-d));
    col+=edge*.395*clamp((a+b+c+d)*.25-mainSample.rgb,vec3(-.18),vec3(.22));
    col=max(col,vec3(0.))*exposure;col=pow(col,vec3(1.044,1.035,1.031));
    col=(col*(2.51*col+0.03))/(col*(2.43*col+0.59)+0.14);
    col=pow(clamp(col,0.,1.),vec3(.468));
    col=mix(vec3(dot(col,vec3(.22,.707,.073))),col,.901);
    col*=1.-.60*dot(q-.5,q-.5);
    col+=vec3(-.009,.002,.006)+.017*(hash(gl_FragCoord.xy)-.5);
    outColor=vec4(col,1.);
}
