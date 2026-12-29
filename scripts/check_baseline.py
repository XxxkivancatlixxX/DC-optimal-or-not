"""Self-check: the 6-criterion rerun must reproduce the national numbers printed in the original report."""
import json, sys
r = json.load(open(sys.argv[1]))["national"]
assert r["eligible"] == 809365 and r["cells_with_data"] == 1171405 and r["excluded_total"] == 362040, r
assert round(r["score_min"], 1) == 41.3 and round(r["score_max"], 1) == 82.0 and round(r["score_mean"], 1) == 61.8, r
assert round(r["score_p90"], 1) == 69.9 and round(r["score_p60"], 1) == 62.4, r
print("baseline OK: 6-criterion model matches the original report")
