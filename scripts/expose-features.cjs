"use strict";

// Expose the input to iAny's seven-way classification head without changing its weights.
const fs = require("node:fs");
const { onnx } = require("onnx-proto");
const model = onnx.ModelProto.decode(fs.readFileSync(process.argv[2]));
const graph = model.graph;
const weights = new Map(graph.initializer.map(tensor => [tensor.name, tensor]));
const head = [...graph.node].reverse().find(node => {
  const dims = weights.get(node.input[1])?.dims.map(Number);
  if (!dims) return false;
  if (node.opType === "MatMul") return dims.length === 2 && dims[1] === 7;
  if (node.opType === "Gemm") return dims.length === 2 && dims.includes(7);
  return node.opType === "Conv" && dims[0] === 7 && dims.slice(2).every(n => n === 1);
});
if (!head) throw Error("Missing seven-class head: " + graph.node.slice(-12).map(n => n.opType).join(", "));
// The optional trainable Dense branch is part of the same CNN graph.
// Its only external input is a matrix of 7 x 1280 weights, never labels.
if (head.opType !== "MatMul" || weights.get(head.input[1]).dims.map(Number).join() !== "1280,7" ||
    graph.output.length !== 1 || graph.node.at(-1).opType !== "Softmax") throw Error("Unexpected CNN");
const tensorInfo = (name, shape) => onnx.ValueInfoProto.create({
  name, type: { tensorType: { elemType: 1, shape: { dim: shape.map(dimValue => ({dimValue})) } } }
});
function op(opType, input, name) {
  graph.node.push(onnx.NodeProto.create({name,opType,input,output:[name]}));
  return name;
}
for (const [name,value] of [["eps",1e-6],["lower",-10],["upper",10]]) {
  graph.initializer.push(onnx.TensorProto.create({name,dataType:1,dims:[],floatData:[value]}));
}
const softmax = graph.output[0].name;
graph.input.push(tensorInfo("sortlab_weights",[7,1280]));
const features = op("Flatten",[head.input[0]],"sortlab_features");
const norm = op("ReduceL2",[features],"sortlab_norm");
const normalized = op("Div",[features,op("Max",[norm,"eps"],"sortlab_safe_norm")],"sortlab_unit");
const matrix = op("Transpose",["sortlab_weights"],"sortlab_matrix");
const dense = op("MatMul",[normalized,matrix],"sortlab_delta");
const bounded = op("Clip",[dense,"lower","upper"],"sortlab_bounded");
const base = op("Log",[op("Max",[softmax,"eps"],"sortlab_safe_p")],"sortlab_base");
op("Softmax",[op("Add",[base,bounded],"sortlab_logits")],"sortlab_prob");
graph.output.push(tensorInfo(features,[1,1280]), tensorInfo("sortlab_prob",[1,7]));
// A second, frozen CNN head calibrated with public outdoor and household
// waste crops. Preserve both the original output and the private Studio head.
const field = require("../models/field-v2.json");
if (!require("../site/head.js").valid(field.weights) || !Number.isFinite(field.logScale) ||
    field.logScale<0 || field.logScale>1 || field.quality?.length!==1281 ||
    !field.quality.every(v=>Number.isFinite(v) && Math.abs(v)<=50))
  throw Error("Invalid field weights");
graph.initializer.push(
  onnx.TensorProto.create({name:"field_scale",dataType:1,dims:[],floatData:[field.logScale]}),
  onnx.TensorProto.create({name:"field_dense",dataType:1,dims:[7,1280],floatData:field.weights})
);
const kernel = op("Transpose",["field_dense"],"field_kernel");
const delta = op("MatMul",[normalized,kernel],"field_delta");
const correction = op("Clip",[delta,"lower","upper"],"field_correction");
const prior = op("Mul",[base,"field_scale"],"field_prior");
op("Softmax",[op("Add",[prior,correction],"field_logits")],"field_prob");
graph.output.push(tensorInfo("field_prob",[1,7]));
// Keep the v2 output for single-object and close-up scans. Use this
// occlusion-trained head only for the smaller multi-object proposals.
const scene = require("../models/field-v3.json");
if (!require("../site/head.js").valid(scene.weights)) throw Error("Invalid scene weights");
graph.initializer.push(onnx.TensorProto.create({name:"scene_dense",dataType:1,
  dims:[7,1280],floatData:scene.weights}));
const sceneMatrix=op("Transpose",["scene_dense"],"scene_kernel");
const sceneLogits=op("MatMul",[normalized,sceneMatrix],"scene_delta");
const sceneClip=op("Clip",[sceneLogits,"lower","upper"],"scene_correction");
op("Softmax",[op("Add",[prior,sceneClip],"scene_logits")],"scene_prob");
graph.output.push(tensorInfo("scene_prob",[1,7]));
// A binary head rejects background crops without another pass of the backbone.
graph.initializer.push(
  onnx.TensorProto.create({name:"quality_kernel",dataType:1,dims:[1280,1],floatData:field.quality.slice(0,-1)}),
  onnx.TensorProto.create({name:"quality_bias",dataType:1,dims:[],floatData:[field.quality.at(-1)]})
);
const q=op("MatMul",[normalized,"quality_kernel"],"quality_dot");
op("Sigmoid",[op("Add",[q,"quality_bias"],"quality_logit")],"field_quality");
graph.output.push(tensorInfo("field_quality",[1,1]));
const localizer = onnx.ModelProto.decode(fs.readFileSync(process.argv[4]));
function checkCNN(g, allowed, count) {
  const nodes = g.node;
  if (nodes.some(n => n.domain && n.domain !== "ai.onnx" || !allowed.includes(n.opType)) ||
      nodes.filter(n => n.opType === "Conv").length !== count) throw Error("Unexpected operator or CNN depth");
  console.log(count, "Conv nodes", [...new Set(nodes.map(n => n.opType))].join(", "));
}
checkCNN(graph, "Transpose Conv Clip Mul Add Pad GlobalAveragePool Squeeze MatMul Softmax Flatten ReduceL2 Div Max Log Sigmoid".split(" "), 52);
checkCNN(localizer.graph, ("Mul Sub Conv Clip Add Relu Reshape Transpose Concat Sigmoid Slice Squeeze " +
  "ReduceMax Unsqueeze Exp NonMaxSuppression Shape Cast ReduceSum Pad Gather ArgMax").split(" "), 88);
const shape = tensor => tensor.type.tensorType.shape.dim.map(d=>Number(d.dimValue)).join();
if (shape(localizer.graph.input[0]) !== "1,3,192,192" ||
    localizer.graph.output.map(shape).join(";") !== "1,100,4;1,100;1,100;1")
  throw Error("Unexpected localizer layout");
fs.writeFileSync(process.argv[3], onnx.ModelProto.encode(model).finish());
