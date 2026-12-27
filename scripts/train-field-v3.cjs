"use strict";

const fs=require("node:fs");
const path=require("node:path");
const {read,fit,report}=require("./train-field-v2.cjs");
const previous=require("../models/field-v2.json");
const rows=read(process.argv[2]);
const sources=new Set(rows.filter(b=>b.split==="train" && /^\d+$/.test(b.source)).map(b=>b.source));
for(const source of sources){
  const crops=JSON.parse(fs.readFileSync(path.join(process.argv[3],source+".json")));
  for(const b of crops){
    rows.push({...b,source,kind:"partial",split:"train",feature:Float64Array.from(b.feature),
      base:b.values.map(p=>Math.log(Math.max(p,1e-6)))});
  }
}
console.log("Partial views",rows.filter(a=>a.kind==="partial").length);
const {logScale,quality}=previous;
const weights=fit(rows,false,logScale,.00010,12,.85,previous.weights,
  (b,outdoor)=>({truth:outdoor?1:.4,flip:.6,hit:1.25,partial:.8})[b.kind]);
const blended=weights.map((v,i)=>+(.6*v+.4*previous.weights[i]).toFixed(6));
report(rows,{logScale,weights:blended,quality});
fs.writeFileSync(process.argv[4],JSON.stringify({weights:blended})+"\n",{flag:"wx"});
