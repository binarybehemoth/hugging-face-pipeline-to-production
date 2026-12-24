hf models ls --author HuggingFaceTB --search SmolLM2 \
  --sort downloads --limit 4 --expand downloads,likes
hf datasets parquet cornell-movie-review-data/rotten_tomatoes
hf datasets sql "SELECT label, COUNT(*) AS n
  FROM hf_dataset('cornell-movie-review-data/rotten_tomatoes')
  GROUP BY label"
