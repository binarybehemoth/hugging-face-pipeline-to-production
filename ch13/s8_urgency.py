from transformers import (AutoModelForSequenceClassification,
                          Pipeline, pipeline)
from transformers.pipelines import PIPELINE_REGISTRY


class UrgencyPipeline(Pipeline):
    def _sanitize_parameters(self, threshold=None, **kwargs):
        if threshold is None:
            return {}, {}, {}
        return {}, {}, {"threshold": threshold}

    def preprocess(self, text):
        return self.tokenizer(text, truncation=True,
                              return_tensors="pt")

    def _forward(self, model_inputs):
        return self.model(**model_inputs)

    def postprocess(self, model_outputs, threshold=0.9):
        probs = model_outputs.logits.softmax(-1)[0]
        neg = probs[self.model.config.label2id["NEGATIVE"]].item()
        return {"negative": round(neg, 3),
                "urgent": neg >= threshold}


PIPELINE_REGISTRY.register_pipeline(
    "ticket-urgency", pipeline_class=UrgencyPipeline,
    pt_model=AutoModelForSequenceClassification, type="text")
urgency = pipeline(
    "ticket-urgency",
    "distilbert/distilbert-base-uncased-finetuned-sst-2-english",
    device="cpu")
fire = "The stove leaked gas and caught fire!"
print(type(urgency).__name__, urgency.task, urgency(fire))
late = "The parcel is a day late."
for text, kw in (("Thanks, the boots fit perfectly.", {}),
                 (late, {}), (late, {"threshold": 0.999}),
                 (late, {"treshold": 0.999})):
    r = urgency(text, **kw)
    print(f"{r['negative']:.3f} {r['urgent']!s:5} {text} {kw}")
