import { writeFileSync } from "node:fs";
import { pipeline } from "@huggingface/transformers";

const text = "Can I swap my boots for a bigger size?";
const out = {};
for (const dtype of ["fp32", "q8"]) {
  const embed = await pipeline("feature-extraction",
    "Xenova/all-MiniLM-L6-v2", { dtype });
  const v = await embed(text, { pooling: "mean", normalize: true });
  out[dtype] = Array.from(v.data);
}
writeFileSync("../../work/ch29/ex2_js.json", JSON.stringify(out));
console.log("wrote", Object.keys(out).join(", "));
