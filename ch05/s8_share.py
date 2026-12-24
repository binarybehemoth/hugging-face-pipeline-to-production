from huggingface_hub import upload_file
from transformers import (AutoModelForSequenceClassification,
                          AutoTokenizer)

import lantern

repo_id = "your-name/ticket-router"
router = lantern.work("ch05/router")
model = AutoModelForSequenceClassification.from_pretrained(router)
tok = AutoTokenizer.from_pretrained(router)
model.push_to_hub(repo_id, private=True,
                  commit_message="Tour fine-tune, 3 epochs")
tok.push_to_hub(repo_id, commit_message="Add the tokenizer")
onnx_file = lantern.work("ch05/onnx") / "router.int8.onnx"
upload_file(path_or_fileobj=onnx_file,
            path_in_repo="onnx/model_int8.onnx", repo_id=repo_id,
            commit_message="Add the int8 ONNX copy")
