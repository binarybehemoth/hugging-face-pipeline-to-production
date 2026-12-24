// The page's logic: route a ticket on the visitor's machine.
import { pipeline, env } from "@huggingface/transformers";

env.allowRemoteModels = false;     // never ask the Hub
env.allowLocalModels = true;       // false by default in browsers
env.localModelPath = "./models/";  // this site's own folder
env.backends.onnx.wasm.wasmPaths = {   // the engine, also local
  mjs: "./lib/ort-wasm-simd-threaded.mjs",
  wasm: "./lib/ort-wasm-simd-threaded.wasm" };

export async function start(page = document) {
  const $ = (id) => page.getElementById(id);
  const t0 = performance.now();
  const route = await pipeline("text-classification",
    "your-name/ticket-router-onnx", { dtype: "q8" });
  const secs = ((performance.now() - t0) / 1000).toFixed(1);
  $("status").textContent = `Router ready in ${secs} s ` +
    `(Transformers.js ${env.version}).`;
  $("route").disabled = false;
  $("route").onclick = async () => {
    const t = performance.now();
    const top = await route($("ticket").value, { top_k: 3 });
    const ms = (performance.now() - t).toFixed(0);
    $("result").textContent = top.map((p) =>
      `${p.label.padEnd(16)} ${p.score.toFixed(3)}`).join("\n");
    if (top[0].score < 0.8)              // 69.3's threshold
      $("result").textContent += "\nA person will check this ticket.";
    $("timing").textContent = `Routed in ${ms} ms on this ` +
      "device. The text never left it.";
  };
}
