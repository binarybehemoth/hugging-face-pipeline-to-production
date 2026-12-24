import fs from "node:fs";
import { pipeline, env } from "@huggingface/transformers";

env.allowRemoteModels = false;
env.localModelPath = "../../work/ch73/ticket-router-demo/models/";
const route = await pipeline("text-classification",
  "your-name/ticket-router-onnx", { dtype: "q8" });

const rows = fs.readFileSync(
  "../../lantern/files/tickets/test.jsonl", "utf8")
  .trim().split("\n").map((line) => JSON.parse(line));
const python = JSON.parse(
  fs.readFileSync("../../work/ch73/python_int8.json", "utf8"));
const texts = rows.map((r) => r.text);

async function routeAll(size) {          // labels, ms per ticket
  const labels = [];
  const t0 = performance.now();
  for (let i = 0; i < texts.length; i += size) {
    const out = await route(texts.slice(i, i + size));
    labels.push(...out.map((o) => o.label));
  }
  return [labels, (performance.now() - t0) / texts.length];
}

const same = (a, b) => a.filter((x, i) => x === b[i]).length;
const pad = (x, n) => String(x).padStart(n);
const gold = rows.map((r) => r.label);
await routeAll(32);                                 // warm-up
console.log("batch  ms a ticket  accuracy  same as Python");
const seen = {};
for (const size of [1, 32]) {
  const [labels, ms] = await routeAll(size);
  seen[size] = labels;
  console.log(pad(size, 5) + pad(ms.toFixed(1), 13) +
    pad((same(labels, gold) / 600).toFixed(4), 10) +
    pad(`${same(labels, python[size])}/600`, 16));
}
const kept = same(seen[32], seen[1]);
console.log(`batch 32 against batch 1: ${kept}/600 the same`);
