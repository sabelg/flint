// Load the inference runtime only when the visitor starts tracking or requests a cutout.
const runtime='https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.22-rc.20250304';
export async function loadPoseModel(key,runningMode,outputSegmentationMasks=false){
  const variant='pose_landmarker_'+key;
  const modelAssetPath='https://storage.googleapis.com/mediapipe-models/pose_landmarker/'+variant+'/float16/1/'+variant+'.task';
  const {FilesetResolver,PoseLandmarker}=await import(runtime+'/vision_bundle.mjs');
  return PoseLandmarker.createFromOptions(await FilesetResolver.forVisionTasks(runtime+'/wasm'),{
    baseOptions:{modelAssetPath,delegate:'CPU'},runningMode,numPoses:1,outputSegmentationMasks
  });
}

export function personCutout(model,source){
  let mask=null;
  model.detect(source,result=>{
    const segmentation=result.segmentationMasks?.[0];
    if(!segmentation||!result.landmarks.length)return;
    const probability=segmentation.getAsFloat32Array();
    const w=source.width,h=source.height,sw=segmentation.width,sh=segmentation.height;
    const pixels=new Uint8Array(w*h);let count=0;
    for(let y=0;y<h;y++){
      const row=Math.floor((y+.5)*sh/h)*sw;
      for(let x=0;x<w;x++){
        const value=probability[row+Math.floor((x+.5)*sw/w)]>=.5?1:0;
        pixels[y*w+x]=value;count+=value;
      }
    }
    if(count>=48)mask=pixels;
  });
  return mask;
}
