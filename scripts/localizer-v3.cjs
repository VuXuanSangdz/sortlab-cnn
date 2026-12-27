"use strict";

// Append a trainable spatial score to the pinned Mobile Object Localizer.
// The original NMS, four outputs, and pretrained convolution weights stay intact.
const fs=require("node:fs");
const assert=require("node:assert/strict");
const {onnx}=require("onnx-proto");
function localizer(file,field){
  const bytes=fs.readFileSync(file);
  assert.equal(require("node:crypto").createHash("sha256").update(bytes).digest("hex"),
    "4f6f761beb78e4c2aac0033e4792564cf4d2e00cd8c866878c74ee236b51c837");
  const model=onnx.ModelProto.decode(bytes);
  const g=model.graph;
  const feature="FeatureExtractor/MobilenetV2/expanded_conv_13/expand/Relu6_1:0";
  assert(g.node.some(n=>n.opType==="Clip"&&n.output[0]===feature));
  let name=feature,channels=432;
  if(field){
    const {kernel,bias}=field;
    assert(kernel.length===432 && bias.length===1 && [...kernel,...bias].every(v=>Number.isFinite(v)&&Math.abs(v)<50));
    g.initializer.push(
      onnx.TensorProto.create({name:"region_kernel",dims:[1,432,1,1],dataType:1,floatData:kernel}),
      onnx.TensorProto.create({name:"region_bias",dims:[1],dataType:1,floatData:bias})
    );
    channels=1;
    name="region_logits";
    g.node.push(onnx.NodeProto.create({name,opType:"Conv",
      input:[feature,"region_kernel","region_bias"],output:[name]}));
  }
  g.output.push(onnx.ValueInfoProto.create({name,type:{tensorType:{elemType:1,
    shape:{dim:[1,channels,12,12].map(dimValue=>({dimValue}))}}}}));
  return onnx.ModelProto.encode(model).finish();
}
if(require.main===module){
  fs.writeFileSync(process.argv[3],localizer(process.argv[2],require("../models/region-v3.json")));
}
module.exports={localizer};
