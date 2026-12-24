from transformers import AutoModelForCausalLM, AutoTokenizer

from ch44.lora import replies, test_chats
from ch46.assistant import MODEL_ID, ensure_assistant
from ch50.metrics import bootstrap_ci
from ch51.judge import style_and_content, token_f1
from lantern import show

prompts, refs = test_chats()          # the 100 held-out chats
folder = ensure_assistant()           # Chapter 46's merged model
tok = AutoTokenizer.from_pretrained(folder)
scores, f1 = {}, {}
for name, path in (("base", MODEL_ID), ("assistant", folder)):
    model = AutoModelForCausalLM.from_pretrained(
        path, device_map="auto")
    texts = replies(model, tok, prompts)   # greedy, batches of 16
    scores[name] = style_and_content(texts, refs)
    f1[name] = [token_f1(t, r) for t, r in zip(texts, refs)]
show.table([[k, scores["base"][k], scores["assistant"][k]]
            for k in scores["base"]], floats=2,
           headers=["100 test chats", "base", "assistant"])
gain = bootstrap_ci([0] * 100, f1["assistant"],
                    y_pred_b=f1["base"],     # the same 100 chats
                    metric=lambda t, p: float(p.mean()))
print(f"token F1 gain {gain['diff']:+.3f}, 95% CI "
      f"{gain['low']:+.3f} to {gain['high']:+.3f}")
