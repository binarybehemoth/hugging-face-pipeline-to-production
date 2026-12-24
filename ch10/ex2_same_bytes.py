from huggingface_hub import CommitOperationAdd

labels = b'{"0": "shipping"}\n'
a = CommitOperationAdd("labels.json", labels)
b = CommitOperationAdd("backup/labels.json", labels)
print(a.upload_info.sha256.hex()[:12], b.upload_info.sha256.hex()[:12])
print("same content:", a.upload_info.sha256 == b.upload_info.sha256)
