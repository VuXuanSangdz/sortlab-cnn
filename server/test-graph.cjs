"use strict";
// Tiny ONNX graph for transport and browser compatibility tests. No training.
const {onnx}=require("onnx-proto");
const {classes}=require("./yolo.cjs");
const {sha}=require("./store.cjs");
const value=(name,dims)=>({name,type:{tensorType:{elemType:1,shape:{dim:dims.map(dimValue=>({dimValue}))}}}});
module.exports=function fixture(counts){
  const shape=[1,11,3549];
  const model={irVersion:8,opsetImport:[{version:17}],metadataProps:[{key:"sortlab_classes",value:JSON.stringify(classes)}],
    graph:{name:"sortlab-test",input:[value("images",[1,3,416,416])],output:[value("output",shape)],
      initializer:[
        {name:"w",dims:[1,3,1,1],dataType:1,floatData:[0,0,0]},
        {name:"flat",dims:[1],dataType:7,int64Data:[1]},
        {name:"scores",dims:shape,dataType:1,rawData:Buffer.alloc(11*3549*4)}
      ],
      node:[
        {opType:"Conv",input:["images","w"],output:["zero"],attribute:[{name:"strides",type:7,ints:[416,416]}]},
        {opType:"Reshape",input:["zero","flat"],output:["scalar"]},
        {opType:"Add",input:["scalar","scores"],output:["output"]}
      ]}};
  const bytes=Buffer.from(onnx.ModelProto.encode(onnx.ModelProto.fromObject(model)).finish());
  const report={classes,shape,counts,sha256:sha(bytes),mAP50:0,mAP50_95:0,precision:0,recall:0};
  return {bytes,report};
};
