hf datasets sql "SELECT label, COUNT(*) AS n
  FROM hf_dataset('cornell-movie-review-data/rotten_tomatoes',
                  split:='test')
  GROUP BY label ORDER BY label"
