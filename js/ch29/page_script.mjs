
    import { pipeline, env } from "@huggingface/transformers";

    const $ = (id) => document.getElementById(id);
    const since = (t) => performance.now() - t;
    const t0 = performance.now();
    const classify = await pipeline("text-classification",
      "Xenova/distilbert-base-uncased-finetuned-sst-2-english",
      { dtype: "q8" });
    $("status").textContent = "Model ready in " +
      `${(since(t0) / 1000).toFixed(1)} s (Transformers.js ` +
      `${env.version}). No ticket text leaves this page.`;
    $("go").disabled = false;
    $("go").onclick = async () => {
      const t = performance.now();
      const [top] = await classify($("ticket").value);
      $("result").textContent = `${top.label} ` +
        `${top.score.toFixed(4)} in ${since(t).toFixed(0)} ms`;
    };
  