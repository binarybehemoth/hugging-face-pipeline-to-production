"""Answer 3 (GPU): the router with optim="adamw_8bit"; test accuracy and macro-F1, peak memory."""
import shutil
import transformers
from transformers import AutoTokenizer
import lantern
from lantern import hw
from ch38.router import MODEL_ID, ticket_splits, train_router

transformers.logging.set_verbosity_error()
out = lantern.work("ch42/r8")
with hw.peak() as p:
    trainer = train_router(out, optim="adamw_8bit", save_strategy="no", load_best_model_at_end=False)
splits = ticket_splits(AutoTokenizer.from_pretrained(MODEL_ID))
m = trainer.predict(splits["test"]).metrics
print(f"adamw_8bit: test accuracy {m['test_accuracy']:.3f}, macro-F1 {m['test_macro_f1']:.3f}; {p}")
st = sum(v.numel() * v.element_size() for s in trainer.optimizer.state.values() for v in s.values() if hasattr(v, "numel"))
print(f"optimizer state {st / 2**20:,.0f} MB")
shutil.rmtree(out, ignore_errors=True)
