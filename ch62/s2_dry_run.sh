hf jobs uv run --dry-run --secrets HF_TOKEN -v ./chats:/input \
  train_sft_job.py --push-to your-name/lantern-assistant
