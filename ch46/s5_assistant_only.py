from transformers import AutoTokenizer
from trl import SFTConfig, SFTTrainer, get_training_chat_template

import lantern
from ch36.build import chat_dataset
from lantern import show

tok = AutoTokenizer.from_pretrained(
    "HuggingFaceTB/SmolLM2-135M-Instruct")
own = tok.chat_template
training = get_training_chat_template(tok)
print("markers in the model's template:", "{% generation" in own)
print(f"TRL's training template: {len(training)} characters,"
      f" markers: {'{% generation' in training}")
chats = chat_dataset()["train"].select(range(16))
for only in (False, True):
    args = SFTConfig(output_dir=str(lantern.work("ch46/masks")),
                     use_cpu=True, bf16=False, report_to="none",
                     assistant_only_loss=only)
    trainer = SFTTrainer(
        model="HuggingFaceTB/SmolLM2-135M-Instruct", args=args,
        train_dataset=chats, processing_class=tok)
    rows = [trainer.train_dataset[i] for i in range(4)]
    batch = trainer.data_collator(rows)
    labels, mask = batch["labels"], batch["attention_mask"]
    print(f"assistant_only_loss={only}: {(labels != -100).sum()}"
          f" of {mask.sum()} tokens in the loss")
kept = batch["input_ids"][0][labels[0] != -100]
show.say("trained on: " + repr(tok.decode(kept)))
print("the tokenizer's template is unchanged:",
      tok.chat_template == own)
