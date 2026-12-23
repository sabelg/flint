// Runtime instances share the gallery's WebGL passes, picking and context restore.
function createFlintModels(meshes, images, scene, invalidate) {
  const instances=new Set(), sharedAssets=new WeakMap();
  let serial=0;
  const identity=flintModelMatrix();
  const finiteVector=(a,n)=>a && a.length===n && Array.from(a).every(Number.isFinite);

  async function loadModel(file, options={}) {
    const size=file?.size??file?.byteLength;
    if(!Number.isSafeInteger(size) || size<28 || size>128*1024*1024)
      throw Error("Choose a GLB file smaller than 128 MiB");
    const buffer=typeof file.arrayBuffer==="function"?await file.arrayBuffer():
      ArrayBuffer.isView(file)?file.buffer.slice(file.byteOffset,file.byteOffset+file.byteLength):file;
    const share=options.shareGeometry && !options.progressiveTextures;
    const asset=(share && sharedAssets.get(buffer)) || parseFlintGLB(buffer);
    if(share)sharedAssets.set(buffer,asset);
    const {doc,data,bytesAt}=asset,graph=flintModelGraph(asset);
    const name=options.name||"Imported model "+(++serial);
    if(typeof name!=="string" || !name.trim())throw Error("A model needs a name");
    const parts=[],textures=[],textureSlots=new Map(),bind=graph.pose(null,0);
    let registration=null,active=null,time=0,removed=false,scale=1,position=[0,0,0],pivot=[0,0,0],loop=true;
    let displayScale=1, orientation=[0,0,0,1];
    const low=[Infinity,Infinity,Infinity],high=[-Infinity,-Infinity,-Infinity];
    function updateBounds(m,p) {
      for(let i=0;i<p.length;i+=3)for(let k=0;k<3;k++){
        const v=m[k]*p[i]+m[4+k]*p[i+1]+m[8+k]*p[i+2]+m[12+k];
        low[k]=Math.min(low[k],v);high[k]=Math.max(high[k],v);
      }
    }
    const pendingMaterials=[],pendingGeometry=[];
    const nodeRotations=new Map();
    async function mapSlot(info){
      if(!info)return 0;
      const textureId=info.index, textureInfo=doc.textures?.[textureId];
      if(textureSlots.has(textureId))return textureSlots.get(textureId);
      const webp=textureInfo?.extensions?.EXT_texture_webp;
      const imageId=webp?.source ?? textureInfo?.source;
      const im=doc.images?.[imageId];
      if(webp && im?.mimeType!=="image/webp")throw Error("Invalid EXT_texture_webp image");
      if(!im || im.bufferView===undefined || !["image/png","image/jpeg","image/webp"].includes(im.mimeType))
        throw Error("Embed PNG, JPEG or WebP textures in the GLB");
      const bitmap=await createImageBitmap(new Blob([bytesAt(im.bufferView)],{type:im.mimeType}),
        {premultiplyAlpha:"none",colorSpaceConversion:"none"});
      try {
        if(removed)return 0;
        if(bitmap.width>4096 || bitmap.height>4096)throw Error("Texture exceeds 4096 pixels per side");
        const canvas=document.createElement("canvas");canvas.width=bitmap.width;canvas.height=bitmap.height;
        const ctx=canvas.getContext("2d",{willReadFrequently:true});ctx.drawImage(bitmap,0,0);
        const texture=images.importImage(canvas.width,canvas.height,ctx.getImageData(0,0,canvas.width,canvas.height).data,
          doc.samplers?.[textureInfo.sampler]);
        textures.push(texture);textureSlots.set(textureId,texture.slot);return texture.slot;
      } finally {bitmap.close()}
    }
    function release(){
      if(removed)return;
      removed=true;instances.delete(instance);registration?.();
      for(const part of parts)meshes.remove(part.draw.handle);
      for(const texture of textures)texture.remove();
      invalidate();
    }
    function checkAlive(){if(removed)throw Error("This model has been removed")}
    function externalMatrix() {
      const unit=scale*displayScale, m=flintModelMatrix(position,orientation,[unit,unit,unit]);
      for(let i=0;i<3;i++)m[12+i]-=m[i]*pivot[0]+m[4+i]*pivot[1]+m[8+i]*pivot[2];
      return m;
    }
    function updatePlacement(pose){
      const external=externalMatrix();
      for(const p of parts)p.draw.matrix=flintModelProduct(external,p.skin?identity:pose.world[p.node]);
    }
    function renderPose(pose) {
      updatePlacement(pose);
      for(const part of parts){
        const {draw,node,skin,influences,base,normals,targets,out}=part;
        if(!out)continue;
        const palette=skin?.joints.map((joint,k)=>flintModelProduct(pose.world[joint],part.inverse[k]));
        const morph=pose.local[node].weights||part.restWeights;
        for(let i=0;i<base.length;i+=3){
          let x=base[i],y=base[i+1],z=base[i+2],nx=normals[i],ny=normals[i+1],nz=normals[i+2];
          for(let k=0;k<targets.length;k++){
            const w=morph[k]||0;if(!w)continue;
            const {p,n}=targets[k];
            if(p){x+=w*p[i];y+=w*p[i+1];z+=w*p[i+2]}
            if(n){nx+=w*n[i];ny+=w*n[i+1];nz+=w*n[i+2]}
          }
          if(skin){
            let px=0,py=0,pz=0,ax=0,ay=0,az=0,sum=0;
            const first = i / 3 * 4;
            for (const {joints, weights} of influences) {
              for (let slot = first; slot < first + 4; slot++) {
                const w = weights[slot];
                if (!w) continue;
                const m = palette[joints[slot]];
                px += w * (m[0]*x + m[4]*y + m[8]*z + m[12]);
                py += w * (m[1]*x + m[5]*y + m[9]*z + m[13]);
                pz += w * (m[2]*x + m[6]*y + m[10]*z + m[14]);
                ax += w * (m[0]*nx + m[4]*ny + m[8]*nz);
                ay += w * (m[1]*nx + m[5]*ny + m[9]*nz);
                az += w * (m[2]*nx + m[6]*ny + m[10]*nz);
                sum += w;
              }
            }
            if(sum){x=px/sum;y=py/sum;z=pz/sum;nx=ax;ny=ay;nz=az}
          }
          const len=Math.hypot(nx,ny,nz)||1;
          out.positions[i]=x;out.positions[i+1]=y;out.positions[i+2]=z;
          out.normals[i]=nx/len;out.normals[i+1]=ny/len;out.normals[i+2]=nz/len;
        }
        out.commit();
      }
    }
    let current=bind;
    const clipLayers=new Map();
    function layeredPose(){return graph.pose(null,0,Array.from(clipLayers.values()),nodeRotations);}
    const instance={
      advance(dt) {
        if(!active || !dt)return;
        time+=dt;const t=active.duration?(loop?time%active.duration:Math.min(time,active.duration)):0;
        current=graph.pose(active,t,Array.from(clipLayers.values()),nodeRotations);renderPose(current);
        if(!loop && time>=active.duration)active=null;
      },
      get moving(){return Boolean(active)},
    };
    try {
      for(const node of graph.order){
        const owner=doc.nodes[node];if(owner.mesh===undefined)continue;
        const mesh=doc.meshes?.[owner.mesh];if(!mesh)throw Error("Invalid mesh reference");
        for(const primitive of mesh.primitives){
          if((primitive.mode??4)!==4)throw Error("Runtime GLB import supports triangle meshes");
          const attr=primitive.attributes,base=data(attr.POSITION,"VEC3"),count=base.length/3;
          function column(id,type,width){
            if(id===undefined)return null;const a=data(id,type);
            if(a.length!==count*width)throw Error("Mesh attribute vertex counts differ");
            return a;
          }
          const source={positions:base,normals:column(attr.NORMAL,"VEC3",3),
            uvs:column(attr.TEXCOORD_0,"VEC2",2),uvs1:column(attr.TEXCOORD_1,"VEC2",2)};
          const idx=primitive.indices===undefined?Uint32Array.from({length:count},(_,i)=>i):data(primitive.indices,"SCALAR");
          if(!idx.length || idx.length%3 || !idx.every(i=>Number.isInteger(i)&&i>=0&&i<count))throw Error("Invalid triangle indices");
          source.indices=Uint32Array.from(idx);
          if(attr.COLOR_0!==undefined){
            const type=doc.accessors[attr.COLOR_0].type,width=type==="VEC3"?3:4,colors=column(attr.COLOR_0,type,width);
            source.colors=Uint8Array.from({length:count*4},(_,i)=>i%4>=width?255:
              Math.round(255*Math.min(1,Math.max(0,colors[(i>>2)*width+i%4]))));
          }
          const mat=doc.materials?.[primitive.material]||{},pbr=mat.pbrMetallicRoughness||{},color=pbr.baseColorFactor||[1,1,1,1];
          const bindings=[pbr.baseColorTexture,mat.normalTexture,pbr.metallicRoughnessTexture,mat.emissiveTexture];
          if(mat.occlusionTexture)bindings.push(mat.occlusionTexture);
          const maps=bindings.map(()=>0);
          if(options.progressiveTextures)pendingMaterials.push({maps,bindings});
          else for(let i=0;i<bindings.length;i++)maps[i]=await mapSlot(bindings[i]);
          const preview=options.progressiveTextures && count>=4096 && owner.skin===undefined && !primitive.targets?.length
            ? flintDistantMesh({source,vertices:count}) : null;
          const draw=meshes.importMesh(preview?.source||source,share && owner.skin===undefined && !primitive.targets?.length ? primitive : null),part={draw,node,base,targets:[]};parts.push(part);
          if(preview)pendingGeometry.push({handle:draw.handle,source});
          const coat=mat.extensions?.KHR_materials_clearcoat;
          const nodePath=[];for(let n=node;n>=0;n=graph.parents[n])nodePath.unshift(doc.nodes[n].name||`Node ${n}`);
          part.nodePath=nodePath;
          Object.assign(draw,{names:[name],color:color.slice(0,3),emission:mat.emissiveFactor||[0,0,0],
            surface:[pbr.roughnessFactor??1,pbr.metallicFactor??1,(mat.alphaMode==="MASK" || mat.alphaMode==="BLEND")?color[3]:1,mat.alphaMode==="MASK"?(mat.alphaCutoff??.5):0],
            coat:[coat?.clearcoatFactor||0,coat?.clearcoatRoughnessFactor??.08],specular:mat.extensions?.KHR_materials_specular?.specularFactor??1,
            sheen:[...(mat.extensions?.KHR_materials_sheen?.sheenColorFactor||[0,0,0]),mat.extensions?.KHR_materials_sheen?.sheenRoughnessFactor??0],
            occlusionStrength:mat.occlusionTexture?(mat.occlusionTexture.strength??1):0,
            maps,uvMask:bindings.reduce((v,m,k)=>v|((m?.texCoord===1?1:0)<<k),0),blend:mat.alphaMode==="BLEND"?1:0});
          part.materialName=mat.name;
          part.authoredSurface=draw.surface.slice();
          if(owner.skin!==undefined){
            const skin=doc.skins?.[owner.skin];if(!skin?.joints.length||skin.joints.some(j=>!bind.world[j]))throw Error("Invalid skin skeleton");
            part.skin = skin;
            part.influences = [];
            const keys = Object.keys(attr);
            const jointSets = keys.filter(key => /^JOINTS_\d+$/.test(key)).length;
            const weightSets = keys.filter(key => /^WEIGHTS_\d+$/.test(key)).length;
            if (!jointSets || jointSets !== weightSets) throw Error("Invalid skin influences");
            for (let set = 0; set < jointSets; set++) {
              const joints = column(attr["JOINTS_" + set], "VEC4", 4);
              const weights = column(attr["WEIGHTS_" + set], "VEC4", 4);
              if (!joints || !weights || joints.some(j => !Number.isInteger(j) || j < 0 || j >= skin.joints.length) ||
                  weights.some(w => w < 0 || w > 1)) throw Error("Invalid skin influences");
              part.influences.push({joints, weights});
            }
            const ib=skin.inverseBindMatrices===undefined?null:data(skin.inverseBindMatrices,"MAT4");
            if(ib && ib.length!==16*skin.joints.length)throw Error("Invalid inverse bind matrices");
            part.inverse=skin.joints.map((_,k)=>ib?ib.subarray(16*k,16*k+16):identity);
          }
          part.targets=(primitive.targets||[]).map(t=>({p:column(t.POSITION,"VEC3",3),n:column(t.NORMAL,"VEC3",3)}));
          part.restWeights=mesh.weights||[];
          if(part.skin||part.targets.length){
            if(!source.normals)meshes.flush();
            part.out=meshes.skinTarget(draw.handle,count);part.normals=source.normals||part.out.normals.slice();
          }
        }
      }
      if(!parts.length)throw Error("No visible triangle mesh in this GLB scene");
      renderPose(bind);
      for(const p of parts)updateBounds(p.skin?identity:bind.world[p.node],p.out?.positions||p.base);
      if(options.fitSize!==undefined){
        if(!(options.fitSize>0)||!Number.isFinite(options.fitSize))throw Error("fitSize must be positive");
        scale=options.fitSize/Math.max(.00001,...high.map((v,i)=>v-low[i]));
        pivot=low.map((v,i)=>(v+high[i])/2);
      }
      let grip=null;
      for(const node of graph.order){
        const point=doc.nodes[node].extras?.flintGrip;
        if(!finiteVector(point,3))continue;
        const m=bind.world[node];
        grip=Object.freeze([0,1,2].map(k=>{
          const world=m[k]*point[0]+m[4+k]*point[1]+m[8+k]*point[2]+m[12+k];
          return (world-(low[k]+high[k])*.5)*scale;
        }));
        break;
      }
      if(options.position!==undefined){
        if(!finiteVector(options.position,3))throw Error("Invalid model position");
        position=Array.from(options.position);
      }
      registration=scene.registerModel(name,parts.map(p=>p.draw.handle));
      instances.add(instance);renderPose(bind);meshes.flush();images.flush();invalidate();
      async function refineMaterials(){
        if(!pendingMaterials.length && !pendingGeometry.length)return;
        // Let the initial placement, controls and geometry paint before decoding images.
        await new Promise(resolve=>{
          if(typeof requestAnimationFrame==="function" && !document.hidden)
            requestAnimationFrame(()=>setTimeout(resolve,0));
          else setTimeout(resolve,0);
        });
        for(const {handle,source} of pendingGeometry){
          if(removed)return;
          meshes.refineMesh(handle,source);meshes.flush();invalidate();
        }
        for(const {maps,bindings} of pendingMaterials){
          if(removed)return;
          for(let i=0;i<bindings.length;i++)maps[i]=await mapSlot(bindings[i]);
          if(!removed){images.flush();invalidate()}
        }
      }
      const detailReady=refineMaterials();
      detailReady.catch(()=>{}); // Consumers may choose to keep the usable mesh on a detail error.
      return Object.freeze({
        detailReady,grip,
        sourceSize:Object.freeze(high.map((v,i)=>v-low[i])),
        scannerAsset:doc.asset.generator==="Flint Studio Scanner",
        name,clips:Object.freeze(graph.clips.map(c=>c.name)),
        size:Object.freeze(high.map((v,i)=>(v-low[i])*scale)),
        handles:Object.freeze(parts.map(p=>p.draw.handle)),
        setFinish(material,finish=null){
          checkAlive();
          const matches=parts.filter(p=>p.materialName===material);
          if(!matches.length)throw Error("Unknown material: "+material);
          if(finish && ![finish.roughness,finish.metallic].every(v=>Number.isFinite(v)&&v>=0&&v<=1))
            throw Error("Finish values must lie between zero and one");
          for(const p of matches){
            p.draw.surface[0]=finish?.roughness??p.authoredSurface[0];
            p.draw.surface[1]=finish?.metallic??p.authoredSurface[1];
          }
          invalidate();
        },
        partForHandle(handle){const part=parts.find(p=>p.draw.handle===handle);return part?Object.freeze({node:part.node,names:[...part.nodePath],matrix:Array.from(part.draw.matrix)}):null},
        setNodeAxisAngle(nodeName,axis,angle){
          checkAlive();const index=graph.order.find(i=>doc.nodes[i].name===nodeName);
          if(index===undefined || doc.nodes[index].matrix)throw Error("Articulated node has no TRS pivot: "+nodeName);
          if(!finiteVector(axis,3)||!Number.isFinite(angle)||Math.abs(angle)>Math.PI*2)throw Error("Invalid node rotation");
          const length=Math.hypot(...axis);if(length<.00001)throw Error("Invalid rotation axis");
          const sine=Math.sin(angle/2)/length;
          nodeRotations.set(index,[axis[0]*sine,axis[1]*sine,axis[2]*sine,Math.cos(angle/2)]);
          current=layeredPose();renderPose(current);invalidate();
        },
        clearNodeRotation(nodeName){
          checkAlive();const index=graph.order.find(i=>doc.nodes[i].name===nodeName);
          if(index===undefined)throw Error("Unknown articulated node: "+nodeName);
          nodeRotations.delete(index);current=layeredPose();renderPose(current);invalidate();
        },
        setClipProgress(clipName,progress,{start,end}={}){
          checkAlive();if(!Number.isFinite(progress)||progress<0||progress>1)throw Error("Progress must be between 0 and 1");
          const clip=graph.clips.find(c=>c.name===clipName);if(!clip)throw Error("Unknown animation clip: "+clipName);
          const first=Math.min(...clip.tracks.map(t=>t.times[0]));
          const from=start??first,to=end??clip.duration;
          if(!Number.isFinite(from)||!Number.isFinite(to)||from<first||to>clip.duration||to<from)throw Error("Invalid clip interval");
          clipLayers.set(clipName,{clip,time:from+(to-from)*progress});
          current=layeredPose();renderPose(current);invalidate();
        },
        clearClipProgress(clipName){checkAlive();clipLayers.delete(clipName);current=layeredPose();renderPose(current);invalidate()},
        setPosition(x,y,z){
          checkAlive();if(!finiteVector([x,y,z],3))throw Error("Invalid model position");
          if(x===position[0] && y===position[1] && z===position[2])return;
          const d=[x-position[0],y-position[1],z-position[2]];position=[x,y,z];
          for(const {draw} of parts)for(let i=0;i<3;i++)draw.matrix[12+i]+=d[i];
          invalidate();
        },
        setScale(factor){
          checkAlive();if(!Number.isFinite(factor)||factor<=0)throw Error("Scale must be positive");
          displayScale=factor;updatePlacement(current);invalidate();
        },
        setOrientation(x,y,z,w){
          checkAlive();const length=Math.hypot(x,y,z,w);
          if(!Number.isFinite(length)||length<.00001)throw Error("Invalid model quaternion");
          orientation=[x/length,y/length,z/length,w/length];updatePlacement(current);invalidate();
        },
        play(clipName,{loop:repeat=true}={}){
          checkAlive();const clip=graph.clips.find(c=>c.name===clipName);
          if(!clip)throw Error("Unknown animation clip: "+clipName);
          active=clip;time=0;loop=repeat;current=graph.pose(clip,0,Array.from(clipLayers.values()),nodeRotations);renderPose(current);invalidate();
        },
        stop(){checkAlive();active=null},remove:release,
      });
    } catch(error){release();throw error}
  }
  return {loadModel,resources:()=>({modelInstances:instances.size,playingModels:Array.from(instances).filter(i=>i.moving).length}),advance(dt){for(const instance of instances)instance.advance(dt)},
    get moving(){for(const instance of instances)if(instance.moving)return true;return false}};
}
