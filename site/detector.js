"use strict";

// Only fetch a published model from our own API. The digest, layout and a
// full WASM inference must all pass before a session can take over.
const DetectorHub=(()=>{
  const base={version:0,digest:null};
  const name="sortlab-detector-v1";
  let desired=base, checkPending=null;
  function valid(m){
    return m && Number.isInteger(m.version) && m.version>=0 &&
      (m.version===0 ? m.digest===null : /^[0-9a-f]{64}$/.test(m.digest));
  }
  function same(a,b){return a.version===b.version && a.digest===b.digest;}
  try{
    const saved=JSON.parse(localStorage.getItem(name));
    if(valid(saved)) desired=saved;
  }catch{}
  async function get(url,method){
    const controller=new AbortController(),timer=setTimeout(()=>controller.abort(),90000);
    try {
      const response=await fetch(url,{cache:"no-store",signal:controller.signal,redirect:"error"});
      if(!response.ok)throw Error("Chưa tải được bộ phát hiện.");
      return await response[method]();
    } finally {clearTimeout(timer);}
  }
  function check(){
    if(location.protocol!=="https:" && !sortlabAPI.startsWith("http://127.0.0.1"))return Promise.resolve(desired);
    if(!checkPending){
      checkPending=(async()=>{
        for(const delay of [0,4000,12000,20000]){
          if(delay)await new Promise(done=>setTimeout(done,delay));
          try{return await get(sortlabAPI+"/detector","json");}catch(error){if(delay===20000)throw error;}
        }
      })().then(info=>{
        if(!valid(info))throw Error("Phiên bản YOLO không hợp lệ.");
        desired={version:info.version,digest:info.digest};
        try{localStorage.setItem(name,JSON.stringify(desired));}catch{}
        return desired;
      }).finally(()=>{checkPending=null;});
    }
    return checkPending;
  }
  async function digest(bytes){
    const hash=new Uint8Array(await crypto.subtle.digest("SHA-256",bytes));
    return Array.from(hash,b=>b.toString(16).padStart(2,"0")).join("");
  }
  async function open(info,privateBlob=null){
    if(!valid(info))throw Error("Phiên bản YOLO không hợp lệ.");
    const url=info.version?sortlabAPI+"/detectors/"+info.version+".onnx":"assets/detector.onnx";
    let cache,bytes;
    if(privateBlob)bytes=await privateBlob.arrayBuffer();
    else if(info.version){
      try {
        cache=await caches.open(name);
        const cached=await cache.match(url);
        if(cached)bytes=await cached.arrayBuffer();
        if(bytes && await digest(bytes)!==info.digest){await cache.delete(url);bytes=null;}
      }catch{}
    }
    let fresh=false;
    if(!bytes){bytes=await get(url,"arrayBuffer");fresh=true;}
    if(info.version && await digest(bytes)!==info.digest)throw Error("Tệp YOLO không khớp với phiên bản.");
    const copy=cache && fresh ? new Response(bytes) : null;
    const session=await ort.InferenceSession.create(bytes,{executionProviders:["wasm"]});
    if(!info.version)return session;
    try{
      const size=session.inputMetadata[0].shape;
      if(size.join()!=="1,3,416,416")throw Error("Sai kích thước YOLO.");
      const probe=new ort.Tensor("float32",new Float32Array(3*416*416),size);
      const out=await session.run({[session.inputNames[0]]:probe});
      const tensor=out[session.outputNames[0]];
      if(tensor.dims.join()!=="1,11,3549" || !tensor.data.every(Number.isFinite))
        throw Error("YOLO không tương thích với thiết bị.");
      if(cache && fresh){
        try{
          await cache.put(url,copy);
          for(const item of await cache.keys())if(item.url!==url)await cache.delete(item);
        }catch{}
      }
      return session;
    }catch(e){await session.release();throw e;}
  }
  return {check,open,same,base,get desired(){return desired;}};
})();
