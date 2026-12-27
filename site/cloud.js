"use strict";
const sortlabAPI = "https://sortlab-training-9rbo.onrender.com/v1";
const SortCloud = (() => {
  const fixed = new URLSearchParams(location.search).get("base") === "1";
  const cache = "sortlab:" + SortHead.schema;
  let current = null, loading = false;
  function set(model) {
    if (model?.schema !== SortHead.schema || !Number.isInteger(model.version) ||
        (model.version===0 ? model.weights!==null : !SortHead.valid(model.weights))) throw Error("Sai định dạng mô hình.");
    const changed = (current?.version||0) !== model.version;
    current = model;
    return changed;
  }
  function render(offline=false) {
    const el=document.getElementById("shared-model");
    if (el && fixed) {el.textContent="Bản gốc cố định"; return;}
    if (el) el.textContent=(current?.version ? "Mô hình chung v"+current.version : "CNN thực địa v3") +
      (offline ? " · Chưa đồng bộ" : "");
  }
  try {
    const model=!fixed && localStorage.getItem(cache);
    if (model) set(JSON.parse(model));
  } catch {}
  render();
  async function sync(onChange) {
    if (fixed || loading || location.protocol !== "https:") return;
    loading=true;
    const controller=new AbortController();
    const timeout=setTimeout(()=>controller.abort(),90000);
    try {
      const res=await fetch(sortlabAPI+"/model",{cache:"no-store",signal:controller.signal});
      if (!res.ok) throw Error();
      const data=await res.json();
      const changed=set(data);
      render();
      try {localStorage.setItem(cache,JSON.stringify(data));} catch {}
      if (changed) onChange();
    } catch {render(true);}
    finally {clearTimeout(timeout); loading=false;}
  }
  return {sync, fixed, get weights(){return current?.weights;}, get version(){return current?.version||0;}};
})();
