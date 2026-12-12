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
graph.node.push(onnx.NodeProto.create({
  name: "SortLabFeatures", opType: "Flatten", input: [head.input[0]], output: ["sortlab_features"]
}));
graph.output.push(onnx.ValueInfoProto.create({
  name: "sortlab_features", type: { tensorType: { elemType: 1,
    shape: { dim: [{dimValue: 1}, {dimParam: "feature_count"}] } } }
}));
fs.writeFileSync(process.argv[3], onnx.ModelProto.encode(model).finish());
console.log("CNN features exposed from", head.opType, head.name);
