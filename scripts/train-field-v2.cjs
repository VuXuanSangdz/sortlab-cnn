"use strict";

const fs = require("node:fs");
const path = require("node:path");
const assert = require("node:assert/strict");
const previous = require("../models/field-v1.json");
const {width, size} = require("../site/head.js");
const round = x => +x.toFixed(6);
const dot = (w,x,k=0) => {
  let s=0;
  for(let j=0;j<width;j++) s+=w[k+j]*x[j];
  return s;
};
function read(dir){
  const rows = [], seen = new Set();
  for(const line of fs.readFileSync("models/field-v2-sources.csv","utf8").trim().split(/\r?\n/).slice(1)){
    const [source,,split,sha] = line.split(",");
    assert(!seen.has(sha) && ["train","val"].includes(split));
    seen.add(sha);
    const crops = JSON.parse(fs.readFileSync(path.join(dir,sha+".json")));
    for(const b of crops){
      assert(b.feature.length===width && b.values.length===size && b.label>=-1 && b.label<size);
      const feature=Float64Array.from(b.feature);
      rows.push({...b,feature,source,split,base:b.values.map(p=>Math.log(Math.max(p,1e-6)))});
    }
  }
  return rows;
}

function scores(b,w,scale){
  const z=b.base.map((p,k)=>scale*p+Math.max(-10,Math.min(10,dot(w,b.feature,k*width))));
  const max=Math.max(...z);
  const ex=z.map(v=>Math.exp(v-max));
  const total=ex.reduce((s,x)=>s+x);
  return ex.map(x=>x/total);
}
function objectness(feature,w){
  return 1/(1+Math.exp(-dot(w,feature)-w[width]));
}

function fit(rows,quality,logScale,lambda,steps,balance,initial=previous.weights,weightFor=null){
  const count=quality?2:size;
  const totals=new Float64Array(count);
  const samples=[];
  for(const b of rows){
    if(b.split!=="train" || (!quality && b.label<0))continue;
    const outdoor=/^\d+$/.test(b.source);
    const target=quality?Number(b.label>=0):b.label;
    // Give the detector's own examples more influence than artificial views.
    const weight=weightFor ? weightFor(b,outdoor) : quality ? ({truth:outdoor?1:.5,flip:.25,hit:2,miss:3,background:1})[b.kind]
      : ({truth:outdoor?1:.70,flip:.55,hit:1.30})[b.kind];
    totals[target]+=weight;
    samples.push({b,target,weight});
  }
  assert(totals.every(x=>x>0));
  const norm=totals.reduce((s,x)=>s+x**(1-balance),0);
  for(const s of samples)s.weight/=norm*totals[s.target]**balance;
  const w=quality ? new Float64Array(width+1) : Float64Array.from(initial);
  const velocity=new Float64Array(w.length);
  const g=new Float64Array(w.length);
  for(let t=1;t<=steps;t++){
    // Full batch momentum, L2 on kernels only. No augmented views of validation photos.
    for(let j=0;j<w.length;j++){
      w[j]+=.88*velocity[j];
      g[j]=(quality && j===width)?0:lambda*w[j];
    }
    for(const {b,target,weight} of samples){
      const x=b.feature;
      if(quality){
        const e=(objectness(x,w)-target)*weight;
        for(let i=0;i<width;i++)g[i]+=e*x[i];
        g[width]+=e;
      }else{
        const p=scores(b,w,logScale);
        for(let k=0;k<size;k++){
          const e=(p[k]-Number(k===target))*weight;
          for(let i=0,j=k*width;i<width;i++)g[j+i]+=e*x[i];
        }
      }
    }
    const rate=(quality?2.2:14)/(1+t/steps);
    for(let j=0;j<w.length;j++){
      velocity[j]=.88*velocity[j]-rate*g[j];
      w[j]-=rate*g[j];
    }
  }
  return Array.from(w,round);
}

function report(data,model){
  const val=data.filter(b=>b.split==="val");
  for(const kind of ["truth","hit"]){
    let loss=0,correct=0;
    const totals=new Array(size).fill(0),hits=totals.slice();
    const part=val.filter(b=>b.kind===kind);
    for(const b of part){
      const p=scores(b,model.weights,model.logScale);
      totals[b.label]++;
      loss-=Math.log(p[b.label]);
      if(p.indexOf(Math.max(...p))===b.label){correct++;hits[b.label]++;}
    }
    console.log(kind,correct,part.length,round(loss/part.length),hits.join("/"),totals.join("/"));
  }
  if(model.quality){
    for(const kind of ["hit","miss"]){
      const q=val.filter(b=>b.kind===kind).map(b=>objectness(b.feature,model.quality));
      console.log(kind,q.length,[.2,.3,.4,.5,.6,.7,.8].map(t=>q.filter(p=>p<t).length).join("/"));
    }
  }
}
if(require.main===module){
  const data=read(process.argv[2]);
  const logScale=0.10;
  const lambda=0.00016;
  const steps=68;
  const balance=0.87;
  console.log("v1");
  report(data,previous);
  const quality=fit(data,true,0,.00028,140,1);
  const weights=fit(data,false,logScale,lambda,steps,balance);
  // Average checkpoints to retain knowledge from the smaller, balanced v1 set.
  const blend=(newValue,oldValue)=>round(.6*newValue+.4*oldValue);
  const model={logScale:blend(logScale,previous.logScale),
    weights:weights.map((v,i)=>blend(v,previous.weights[i])),quality};
  console.log("v2",logScale,lambda,steps,balance);
  report(data,model);
  fs.writeFileSync(process.argv[3],JSON.stringify(model)+"\n",{flag:"wx"});
}
module.exports={read,fit,report,scores,objectness};
