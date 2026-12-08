// Perspective-correct CPU rasterization for reproducible held-out RGB tests.
#include <math.h>
#include <float.h>
#include <stdint.h>
void raster(int w,int h,int nt,const float *tri,const float *texuv,int tw,int th,
            const uint8_t *tex,uint8_t *rgb,uint8_t *mask,float *depth){
 for(int i=0;i<w*h;i++)depth[i]=FLT_MAX;
 for(int f=0;f<nt;f++){
  const float *p=tri+9*f,*uv=texuv+6*f;
  if(p[2]<=0.02f || p[5]<=0.02f || p[8]<=0.02f)continue;
  float x0=p[0],y0=p[1],x1=p[3],y1=p[4],x2=p[6],y2=p[7];
  float det=(y1-y2)*(x0-x2)+(x2-x1)*(y0-y2);
  if(fabsf(det)<1e-7f)continue;
  int left=fmaxf(0,floorf(fminf(x0,fminf(x1,x2)))),right=fminf(w-1,ceilf(fmaxf(x0,fmaxf(x1,x2))));
  int top=fmaxf(0,floorf(fminf(y0,fminf(y1,y2)))),bottom=fminf(h-1,ceilf(fmaxf(y0,fmaxf(y1,y2))));
  for(int y=top;y<=bottom;y++)for(int x=left;x<=right;x++){
   float a=((y1-y2)*(x-x2)+(x2-x1)*(y-y2))/det,b=((y2-y0)*(x-x2)+(x0-x2)*(y-y2))/det,c=1-a-b;
   if(a<0||b<0||c<0)continue;
   a/=p[2];b/=p[5];c/=p[8];float z=1/(a+b+c);int idx=y*w+x;
   if(depth[idx]<=z)continue;
   depth[idx]=z;mask[idx]=255;
   float u=(a*uv[0]+b*uv[2]+c*uv[4])*z,v=(a*uv[1]+b*uv[3]+c*uv[5])*z;
   int tx=fminf(tw-1,fmaxf(0,u*tw)),ty=fminf(th-1,fmaxf(0,(1-v)*th));
   for(int k=0;k<3;k++)rgb[idx*3+k]=tex[(ty*tw+tx)*3+k];
  }
 }
}
