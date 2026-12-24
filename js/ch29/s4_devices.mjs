import { readFileSync } from "node:fs";
import { pipeline, env } from "@huggingface/transformers";

const file = "../../lantern/files/tickets/test.jsonl";
const rows = readFileSync(file, "utf8").trim().split("\n");
const tickets = rows.slice(0, 32).map((r) => JSON.parse(r).text);
const id = "Xenova/all-MiniLM-L6-v2";
const opts = { pooling: "mean", normalize: true };
console.log("supported:",
            env.backends.onnx.getSupportedDevices());
for (const device of ["cpu", "dml", "webgpu"]) {
  for (const dtype of ["fp32", "q8"]) {
    const embed = await pipeline("feature-extraction", id,
                                 { device, dtype });
    await embed(tickets, opts);                  // warm-up run
    const t = performance.now();
    for (let r = 0; r < 5; r++) await embed(tickets, opts);
    const ms = ((performance.now() - t) / 5).toFixed(0);
    console.log(device.padEnd(6), dtype.padEnd(4), ms, "ms");
    await embed.dispose();
  }
}
await pipeline("feature-extraction", id, { device: "cuda" })
  .catch((e) => console.log(e.message.split(".")[0]));
