// Exercise 1: web/ex1_app.js (app.js plus a threshold line), run in Node
import { env } from "@huggingface/transformers";
import { start } from "./web/ex1_app.js";

const ids = ["status", "ticket", "route", "result", "timing"];
const el = Object.fromEntries(ids.map((id) => [id, {}]));
process.chdir("../../work/ch73/ticket-router-demo");
env.useWasmCache = false;
await start({ getElementById: (id) => el[id] });
for (const ticket of ["I was charged twice for order LL-48213",
    "can i swap the boots for a size 10?",
    "where is my stuff??"]) {
  el.ticket.value = ticket;
  await el.route.onclick();
  console.log(`${ticket}\n${el.result.textContent}\n`);
}
