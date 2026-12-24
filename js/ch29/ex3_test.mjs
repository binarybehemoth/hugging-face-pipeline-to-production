import { readFileSync, writeFileSync } from "node:fs";

// Run ex3.html's module script in Node with three pairs of tickets.
const html = readFileSync("web/ex3.html", "utf8");
writeFileSync("ex3_script.mjs",
  html.split('<script type="module">')[1].split("</script>")[0]);
const els = {};
globalThis.document = {
  getElementById: (id) => (els[id] ??= { value: "", textContent: "" }),
};
await import("./ex3_script.mjs");
const pairs = [
  ["Where is my order LL-48213?", "My parcel has not arrived yet."],
  ["Where is my order LL-48213?", "Can I return boots that pinch?"],
  ["The tent pole snapped.", "The zipper broke on the first night."],
];
for (const [a, b] of pairs) {
  document.getElementById("a").value = a;
  document.getElementById("b").value = b;
  await els.go.onclick();
  console.log(els.result.textContent, "|", a, "|", b);
}
