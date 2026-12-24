export HF_HUB_CACHE=../work/ch08/cache
hf download hf-internal-testing/tiny-random-bert config.json
hf download hf-internal-testing/tiny-random-bert --dry-run
hf download hf-internal-testing/tiny-random-bert --dry-run \
  --include "*.json" --include "*.txt"
