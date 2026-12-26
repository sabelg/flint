// Person scans and their source photos share the scanner's Clear session lifecycle.
// Each destination has one handoff. A stale link cannot select a newer model.
export function openScanDatabase(){
  return new Promise((resolve,reject)=>{
    const request=indexedDB.open('flint-scanner',1);
    request.onupgradeneeded=()=>request.result.createObjectStore('session');
    request.onsuccess=()=>resolve(request.result);
    request.onerror=()=>reject(request.error);
  });
}

export const transferKey='acting-transfer';

const gladeKey='glade-transfer';

export async function openInGlade(file){
  const id=crypto.randomUUID();
  const db=await openScanDatabase();
  try{
    await new Promise((resolve,reject)=>{
      const transaction=db.transaction('session','readwrite');
      transaction.objectStore('session').put({id,file},gladeKey);
      transaction.oncomplete=resolve;
      transaction.onabort=()=>reject(transaction.error);
    });
  }finally{db.close()}
  location.assign('./maroon-glade.html#asset='+id);
}

export function transferredScan(id,remove=false){return readTransfer(transferKey,id,remove)}
export function consumeGladeModel(id){return readTransfer(gladeKey,id,true)}

async function readTransfer(key,id,remove){
  const db=await openScanDatabase();
  try{
    return await new Promise((resolve,reject)=>{
      const transaction=db.transaction('session',remove?'readwrite':'readonly');
      const store=transaction.objectStore('session'),request=store.get(key);
      let file=null;
      request.onsuccess=()=>{
        if(!request.result || request.result.id!==id)return;
        file=request.result.file;
        if(remove)store.delete(key);
      };
      transaction.oncomplete=()=>resolve(file);
      transaction.onabort=()=>reject(transaction.error);
      transaction.onerror=()=>reject(transaction.error);
    });
  }finally{db.close()}
}
