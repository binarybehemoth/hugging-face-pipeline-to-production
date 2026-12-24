import path from "node:path";
import { pipeline, env } from "@huggingface/transformers";

env.allowRemoteModels = false;    // never ask the Hub
env.useFSCache = false;           // nor fall back to the cache
env.localModelPath = path.resolve("../../work/ch29/models");

const t0 = performance.now();
const classify = await pipeline("text-classification",
  "Xenova/distilbert-base-uncased-finetuned-sst-2-english",
  { dtype: "q8" });
const ticket = "The zipper broke on the first night.";
const [top] = await classify(ticket);
console.log("offline:", top.label, top.score.toFixed(4),
            `after ${(performance.now() - t0).toFixed(0)} ms`);
try {
  await pipeline("feature-extraction", "Xenova/all-MiniLM-L6-v2");
} catch (e) {
  console.log(e.name + ":",
              e.message.split(" and ")[1].split(" at ")[0]);
}
