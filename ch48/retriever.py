"""Chapter 48: the handbook retriever, bge-small tuned on qa.

ensure_retriever() -> Path of the tuned model (Chapter 70).
"""
from pathlib import Path

from datasets import Dataset
from sentence_transformers import (
    SentenceTransformer, SentenceTransformerTrainer,
    SentenceTransformerTrainingArguments)
from sentence_transformers.sentence_transformer import evaluation
from sentence_transformers.sentence_transformer.losses import (
    MultipleNegativesRankingLoss)
from transformers import PrinterCallback, set_seed

import lantern
from ch25.index import score_run, search
from lantern import data

BASE = "BAAI/bge-small-en-v1.5"
ARTIFACT = lantern.work("ch48/bge-small-handbook")


def corpus() -> dict:
    """The 416 handbook passages, id -> text."""
    return {p["id"]: p["text"] for p in data.passages()}


def train_pairs(split="train") -> Dataset:
    """(anchor, positive): a question and its passage's text."""
    text = corpus()
    rows = [{"anchor": r["question"],
             "positive": text[r["passage_id"]]}
            for r in data.qa(split)]
    return Dataset.from_list(rows)


def ir_evaluator(split="gold"):
    """Retrieval metrics over the 416 passages: the 72 answerable
    gold questions ("gold") or a split of qa ("validation")."""
    if split == "gold":
        rows = [(q["id"], q["question"], q["passage_ids"])
                for q in data.questions() if q["passage_ids"]]
    else:
        rows = [(r["id"], r["question"], [r["passage_id"]])
                for r in data.qa(split)]
    return evaluation.InformationRetrievalEvaluator(
        queries={i: q for i, q, _ in rows}, corpus=corpus(),
        relevant_docs={i: set(g) for i, _, g in rows},
        accuracy_at_k=[1, 5, 10], precision_recall_at_k=[10],
        mrr_at_k=[10], ndcg_at_k=[10], map_at_k=[10],
        name="gold" if split == "gold" else "val",
        write_csv=False)


def gold_evaluator():
    """The test evaluator: never use it to choose a run."""
    return ir_evaluator("gold")


def fit(dataset=None, make_loss=MultipleNegativesRankingLoss,
        epochs=3, batch_size=16, learning_rate=2e-5, seed=0):
    """Fine-tune bge-small; return the model and the trainer."""
    set_seed(seed)                      # before loading
    model = SentenceTransformer(BASE)   # float32
    model.max_seq_length = 256          # longest passage: 308
    args = SentenceTransformerTrainingArguments(
        output_dir=str(lantern.work("ch48/runs")),
        num_train_epochs=epochs,
        per_device_train_batch_size=batch_size,
        learning_rate=learning_rate, warmup_steps=0.1,
        batch_sampler="no_duplicates", eval_strategy="epoch",
        save_strategy="no", logging_steps=10, report_to="none",
        disable_tqdm=True, seed=seed)
    trainer = SentenceTransformerTrainer(
        model=model, args=args,
        train_dataset=dataset or train_pairs(),
        loss=make_loss(model),
        evaluator=ir_evaluator("validation"))  # once an epoch
    trainer.remove_callback(PrinterCallback)
    trainer.train()
    return model, trainer


def train_retriever(out_dir=ARTIFACT, **kwargs) -> Path:
    """fit(), then save the model and the trainer's log."""
    out_dir = Path(out_dir)
    model, trainer = fit(**kwargs)
    model.save_pretrained(str(out_dir))    # a model folder
    trainer.state.save_to_json(out_dir / "trainer_state.json")
    return out_dir


def ensure_retriever() -> Path:
    """The tuned model's folder; trains it if it is missing."""
    if not (ARTIFACT / "model.safetensors").exists():
        print("building ch48/bge-small-handbook: about 90 s on a"
              " 4 GB GPU")
        train_retriever(ARTIFACT)
    return ARTIFACT


def gold_scores(model, truncate_dim=None) -> dict:
    """score_run (Chapter 25) of a model on the gold questions."""
    text = corpus()
    qs = data.questions()
    docs = model.encode_document(list(text.values()),
                                 normalize_embeddings=True,
                                 truncate_dim=truncate_dim)
    vecs = model.encode_query([q["question"] for q in qs],
                              normalize_embeddings=True,
                              truncate_dim=truncate_dim)
    ranked = search(vecs, docs, list(text), k=10)
    return score_run(ranked, [q["passage_ids"] for q in qs])
