// Runs the page's own app.js in Node: a stand-in for the five
// elements it touches, the site folder as working directory, and
// four clicks on the button.
import { env } from "@huggingface/transformers";
import { start } from "./web/app.js";

const ids = ["status", "ticket", "route", "result", "timing"];
const el = Object.fromEntries(ids.map((id) => [id, {}]));
const page = { getElementById: (id) => el[id] };

process.chdir("../../work/ch73/ticket-router-demo");  // the site
env.useWasmCache = false;    // Node runs ONNX Runtime natively
await start(page);
console.log("status:", el.status.textContent);
for (const ticket of ["where is my stuff??",
    "the zipper on my tent snapped on the first night",
    "can i swap the boots for a size 10?",
    "I was charged twice for order LL-48213"]) {
  el.ticket.value = ticket;
  await el.route.onclick();
  const top = el.result.textContent.replace(/ +/g, " ");
  console.log(`${ticket}\n  ${top.split("\n").join(" | ")}`);
}
console.log("timing:", el.timing.textContent);
