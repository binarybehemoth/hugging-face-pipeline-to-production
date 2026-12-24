import { readFileSync, writeFileSync } from "node:fs";

// Cut the page's module script out of index.html, unchanged.
const html = readFileSync("web/index.html", "utf8");
const code = html.split('<script type="module">')[1]
                 .split("</script>")[0];
writeFileSync("page_script.mjs", code);

// A stand-in for the four elements the script touches.
const ticket = "i'm planning muddy spring hikes. i'd like to " +
  "compliment the agent who sorted out my order ll-44750.";
const els = {};
globalThis.document = {
  getElementById: (id) => (els[id] ??=
    { value: ticket, textContent: "", disabled: true }),
};
await import("./page_script.mjs");  // runs the page's script
for (const s of els.status.textContent.split(". "))
  console.log("status:", s);
console.log("button disabled:", els.go.disabled);
await els.go.onclick();             // what a click does
console.log("result:", els.result.textContent);
