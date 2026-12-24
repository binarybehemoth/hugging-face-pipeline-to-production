hf models ls --author HuggingFaceTB --search SmolLM2-135M \
  --limit 2 --expand likes --format agent
hf models ls --author HuggingFaceTB --search SmolLM2-135M \
  --limit 2 --expand likes --json | python -m json.tool
