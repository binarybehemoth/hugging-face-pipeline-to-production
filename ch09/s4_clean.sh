export HF_HUB_CACHE=../work/ch09/cache/clean
hf download hf-internal-testing/tiny-random-bert -q \
  --include "*.json"
hf download hf-internal-testing/tiny-random-bert config.json -q \
  --revision 8fc97e155588266e09c9f37d4a9608e1a65a279e
hf cache prune -y
hf cache rm model/hf-internal-testing/tiny-random-bert -y
