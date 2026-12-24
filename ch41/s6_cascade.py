from datasets import Audio, load_dataset
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from sklearn.pipeline import make_pipeline
from transformers import pipeline

from lantern import hw, show

minds = load_dataset("PolyAI/minds14", "en-US", split="train")
minds = minds.cast_column("audio", Audio(sampling_rate=16000))
splits = minds.train_test_split(test_size=100, seed=0,
                                stratify_by_column="intent_class")
train, test = splits["train"], splits["test"]
words = make_pipeline(TfidfVectorizer(ngram_range=(1, 2),
                                      sublinear_tf=True),
                      LogisticRegression(max_iter=2000))
words.fit(train["transcription"][:], train["intent_class"][:])

asr = pipeline("automatic-speech-recognition",
               model="openai/whisper-tiny")
with hw.Timer() as t:
    heard = [o["text"] for o in asr(
        [a["array"] for a in test["audio"]], batch_size=8,
        generate_kwargs={"language": "english",
                         "task": "transcribe"})]
print(f"{len(heard)} clips transcribed on {asr.device}"
      f" in {t.seconds:.0f} s")
said, truth = test["transcription"][:], test["intent_class"][:]
by_human, by_ear = words.predict(said), words.predict(heard)
print(f"intent from the human transcripts: "
      f"{accuracy_score(truth, by_human):.3f}")
print(f"intent from what Whisper heard:    "
      f"{accuracy_score(truth, by_ear):.3f}")
for s, h, a, b, y in zip(said, heard, by_human, by_ear, truth):
    if a != y and b == y:            # Whisper's text did better
        print("said: ", show.cut(s, 58))
        print("heard:", show.cut(h.strip(), 58))
