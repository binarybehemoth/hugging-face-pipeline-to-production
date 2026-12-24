export HF_HUB_CACHE=../work/ch08/cache
hf download hf-internal-testing/tiny-random-bert config.json \
  --force-download --quiet
hf cache ls
hf cache verify hf-internal-testing/tiny-random-bert
hf cache rm model/hf-internal-testing/tiny-random-bert --dry-run
