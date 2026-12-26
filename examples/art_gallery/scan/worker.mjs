import {reconstructReviewed} from './reconstruct.mjs';
self.onmessage=({data})=>{
  try{
    const {issue,mesh}=reconstructReviewed(data.shots,data.metres,data.reviewed);
    if(issue){self.postMessage({issue});return}
    self.postMessage({mesh},Object.values(mesh).map(v=>v.buffer));
  }catch(e){self.postMessage({error:e.message})}
};
