from ch74.release import PLAN, stage

for item in PLAN:                   # 1.86 GB; re-run to resume
    stage(item)
    print(item["name"], "uploaded, private, tagged v1.0")
