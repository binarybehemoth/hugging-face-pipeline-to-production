// Exercise 2: the float32 graph, read in place from Chapter 54's folder
// (model id "ch54/ticket-router-onnx" under localModelPath "../../work/").
import fs from "node:fs";
import { pipeline, env } from "@huggingface/transformers";

env.allowRemoteModels = false;
env.localModelPath = "../../work/";
const file = "../../work/ch54/ticket-router-onnx/onnx/model.onnx";
console.log(`model.onnx: ${(fs.statSync(file).size / 1e6).toFixed(1)} MB`);
const t0 = performance.now();
const route = await pipeline("text-classification",
  "ch54/ticket-router-onnx", { dtype: "fp32" });
console.log(`loaded in ${((performance.now() - t0) / 1000).toFixed(1)} s`);

const rows = fs.readFileSync(
  "../../lantern/files/tickets/test.jsonl", "utf8")
  .trim().split("\n").map((line) => JSON.parse(line));
const texts = rows.map((r) => r.text);
async function routeAll(size) {
  const labels = [];
  const t = performance.now();
  for (let i = 0; i < texts.length; i += size) {
    const out = await route(texts.slice(i, i + size));
    labels.push(...out.map((o) => o.label));
  }
  return [labels, (performance.now() - t) / texts.length];
}
const same = (a, b) => a.filter((x, i) => x === b[i]).length;
await routeAll(32);
const seen = {};
for (const size of [1, 32]) {
  const [labels, ms] = await routeAll(size);
  seen[size] = labels;
  const acc = same(labels, rows.map((r) => r.label)) / 600;
  console.log(`fp32 batch ${size}: ${ms.toFixed(1)} ms a ticket, ` +
    `accuracy ${acc.toFixed(4)}`);
}
console.log(`batch 32 against batch 1: ${same(seen[32], seen[1])}/600`);
