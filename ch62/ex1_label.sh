hf jobs uv run --dry-run --label run=week-52 --secrets HF_TOKEN \
  -v ./chats:/input train_sft_job.py
