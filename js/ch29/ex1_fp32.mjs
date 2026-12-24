import { pipeline } from "@huggingface/transformers";

const t0 = performance.now();
const classify = await pipeline(
  "text-classification",
  "Xenova/distilbert-base-uncased-finetuned-sst-2-english",
  { dtype: "fp32" });
const ms = (performance.now() - t0).toFixed(0);
console.log("loaded in", ms, "ms");
const tickets = ["The zipper broke on the first night.",
                 "Where is my order LL-48213?",
                 "Thanks, the replacement arrived today."];
const results = await classify(tickets);
results.forEach((r, i) =>
  console.log(r.label.padEnd(8), r.score.toFixed(4), tickets[i]));
