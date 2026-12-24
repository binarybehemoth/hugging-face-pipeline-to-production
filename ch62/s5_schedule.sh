hf jobs scheduled uv run --dry-run "0 3 * * 1" \
  -v hf://buckets/your-name/runs/chats:/input:ro \
  -v hf://buckets/your-name/runs/out:/out train_sft_job.py
