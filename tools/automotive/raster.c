/* Reference renderer for calibrated RGB comparisons, no lighting or hole filling. */
#include <math.h>
#include <stdint.h>
void raster(const float* xy, const float* depth, const float* uv, const int* indices, int count,
 const uint8_t* texture, int tw, int th, uint8_t* rgb, float* zbuf,int w,int h) {
 for (int i=0;i<count*3;i+=3) {
  int a=indices[i], b=indices[i+1], c=indices[i+2];
  float ax=xy[2*a], ay=xy[2*a+1], bx=xy[2*b], by=xy[2*b+1],cx=xy[2*c], cy=xy[2*c+1];
  if(fminf(depth[a],fminf(depth[b],depth[c]))<=.05f)continue;
  float det=(by-cy)*(ax-cx)+(cx-bx)*(ay-cy);
  if(fabsf(det)<1e-6f)continue;
  int left=fmaxf(0,floorf(fminf(ax,fminf(bx,cx)))), right=fminf(w-1,ceilf(fmaxf(ax,fmaxf(bx,cx))));
  int top=fmaxf(0,floorf(fminf(ay,fminf(by,cy)))), bottom=fminf(h-1,ceilf(fmaxf(ay,fmaxf(by,cy))));
  for(int y=top;y<=bottom;y++)for(int x=left;x<=right;x++) {
   float s=((by-cy)*(x-cx)+(cx-bx)*(y-cy))/det;
   float t=((cy-ay)*(x-cx)+(ax-cx)*(y-cy))/det, k=1-s-t;
   if(s<0||t<0||k<0)continue;
   s/=depth[a];t/=depth[b];k/=depth[c];
   float z=1/(s+t+k); int idx=y*w+x;
   if(z>=zbuf[idx])continue;
   zbuf[idx]=z;
   float u=(uv[2*a]*s+uv[2*b]*t+uv[2*c]*k)*z;
   float v=(uv[2*a+1]*s+uv[2*b+1]*t+uv[2*c+1]*k)*z;
   float tx=fminf(tw-1,fmaxf(0,u*tw-.5f)),ty=fminf(th-1,fmaxf(0,(1-v)*th-.5f));
   int ix=tx,iy=ty,jx=ix+1<tw?ix+1:ix,jy=iy+1<th?iy+1:iy;
   float dx=tx-ix,dy=ty-iy;
   for(int ch=0;ch<3;ch++){
    float p=texture[(iy*tw+ix)*3+ch]*(1-dx)+texture[(iy*tw+jx)*3+ch]*dx;
    float q=texture[(jy*tw+ix)*3+ch]*(1-dx)+texture[(jy*tw+jx)*3+ch]*dx;
    rgb[idx*3+ch]=(uint8_t)(p*(1-dy)+q*dy+.5f);
   }
  }
 }
}
