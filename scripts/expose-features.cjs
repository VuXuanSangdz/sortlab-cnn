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
const foreground = onnx.ModelProto.decode(fs.readFileSync(process.argv[4]));
function checkCNN(g, allowed, count) {
  const nodes = g.node;
  if (nodes.some(n => n.domain && n.domain !== "ai.onnx" || !allowed.includes(n.opType)) ||
      nodes.filter(n => n.opType === "Conv").length !== count) throw Error("Unexpected operator or CNN depth");
  console.log(count, "Conv nodes", [...new Set(nodes.map(n => n.opType))].join(", "));
}
checkCNN(graph, "Transpose Conv Clip Mul Add Pad GlobalAveragePool Squeeze MatMul Softmax Flatten ReduceL2 Div Max Log".split(" "), 52);
checkCNN(foreground.graph, "Conv Relu MaxPool Concat Shape Constant Gather Unsqueeze Slice Cast Resize Add Sigmoid".split(" "), 119);
fs.writeFileSync(process.argv[3], onnx.ModelProto.encode(model).finish());

// Reuse the fully convolutional weights at 160² to lower mobile WASM work.
// U²-NetP derives internal resize targets from its feature shapes.
for (const io of [...foreground.graph.input,...foreground.graph.output]) {
  for (const dim of io.type.tensorType.shape.dim.slice(-2)) dim.dimValue=160;
}
foreground.graph.output.splice(1);
fs.writeFileSync(process.argv[5],onnx.ModelProto.encode(foreground).finish());
