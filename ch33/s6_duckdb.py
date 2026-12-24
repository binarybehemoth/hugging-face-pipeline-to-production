import re

import duckdb

wiki = ("hf://datasets/wikimedia/wikipedia/20231101.simple/"
        "*.parquet")


def run(sql):
    plan = duckdb.sql("explain analyze " + sql).fetchall()[0][1]
    got = re.search(r"in: ([\d.]+ \w+)", plan).group(1)
    gets = re.search(r"#GET: (\d+)", plan).group(1)
    print(duckdb.sql(sql).fetchall(), "read", got, "in", gets,
          "GETs")


run(f"select count(*) from '{wiki}'")
run(f"""select title, length(text) as chars from '{wiki}'
        where title = 'Lantern'""")
