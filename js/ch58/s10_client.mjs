// node s10_client.mjs [BASE_URL MODEL]
import { InferenceClient } from "@huggingface/inference";

const [base, model = "openai/gpt-oss-120b"] =
  process.argv.slice(2);
const client = base
  ? new InferenceClient(undefined, { endpointUrl: base })
  : new InferenceClient(process.env.HF_TOKEN);
const question = "Name one thing to pack for a winter hike.";
const request = { model, max_tokens: 60, temperature: 0,
  messages: [{ role: "user", content: question }] };
try {
  const out = await client.chatCompletion(request);
  const reply = out.choices[0].message.content;
  console.log(reply.replace(/(.{1,60})(\s+|$)/g, "$1\n").trim());
  let text = "";
  const stream = client.chatCompletionStream(request);
  for await (const chunk of stream) {
    text += chunk.choices[0]?.delta?.content ?? "";
  }
  console.log("streamed the same text:", text === reply);
} catch (e) {
  console.log(`${e.constructor.name}:`);
  console.log(e.message.split("\n")[0]);
}
