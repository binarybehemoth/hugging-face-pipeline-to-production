import { pipeline, ModelRegistry, cos_sim }
  from "@huggingface/transformers";

const id = "Xenova/all-MiniLM-L6-v2";
const dtypes = await ModelRegistry.get_available_dtypes(id);
console.log("offered:", dtypes.join(" "));
const text = "Can I swap my boots for a bigger size?";
const opts = { pooling: "mean", normalize: true };
let ref;
for (const dtype of ["fp32", "q8", "q4"]) {
  const files = await ModelRegistry.get_model_files(id, {dtype});
  const onnx = files.find((f) => f.endsWith(".onnx"));
  const meta = await ModelRegistry.get_file_metadata(id, onnx);
  const embed = await pipeline("feature-extraction", id, {dtype});
  const vec = Array.from((await embed(text, opts)).data);
  ref ??= vec;
  console.log(dtype.padEnd(4), onnx.padEnd(25),
              `${(meta.size / 1e6).toFixed(1)} MB`.padStart(7),
              "cos", cos_sim(ref, vec).toFixed(4));
}
