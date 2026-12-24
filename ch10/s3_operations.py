from huggingface_hub import (CommitOperationAdd,
                             CommitOperationCopy,
                             CommitOperationDelete, HfApi)

from ch10.wire import dry

ops = [CommitOperationAdd("labels.json", b'{"0": "shipping"}\n'),
       CommitOperationDelete("checkpoint-10/"),
       CommitOperationCopy("config.json", "v1/config.json")]
info = ops[0].upload_info
print("add:", info.size, "bytes, sha256", info.sha256.hex()[:12],
      "| delete is_folder:", ops[1].is_folder)
dry(HfApi().create_commit, "your-name/ticket-router",
    [CommitOperationDelete("training_args.bin"),
     CommitOperationDelete("runs/")],
    commit_message="Remove leftovers", parent_commit="3f2a9c1")
