#!/usr/bin/env python3
"""Two report numbers analyze.py does not produce (usage: check_extra.py <project_dir> <out_dir>).

1. Writes <out_dir>/criteria_v1_plus_connectivity.json: the 6-criteria model plus the connectivity
   criterion only. Run analyze.py on it to get "only connectivity added -> N records below 60%".
2. Prints the H2 figure: share of eligible cells within 50 km of an İstanbul/Bursa/Kocaeli facility
   that are in the national top 10% of the 6-criteria model.
"""
import json
import os
import sys

import numpy as np
import pandas as pd

root, out = sys.argv[1], sys.argv[2]
repo = os.path.join(root, "repo")

# 1. config: criteria.json + the connectivity criterion from criteria_v2.json, absolute layer paths
v1 = json.load(open(os.path.join(repo, "criteria.json"), encoding="utf-8"))
v2 = json.load(open(os.path.join(repo, "criteria_v2.json"), encoding="utf-8"))
conn = next(c for c in v2["criteria"] if c["id"] == "connectivity")
cfg = dict(v1, criteria=v1["criteria"] + [conn])
for c in cfg["criteria"] + cfg.get("hard_constraints", []):
    c["layer"] = os.path.join(repo, c["layer"])
cfg.pop("_note", None)
with open(os.path.join(out, "criteria_v1_plus_connectivity.json"), "w", encoding="utf-8") as f:
    json.dump(cfg, f, ensure_ascii=False, indent=1)
assert len(cfg["criteria"]) == 7

# 2. H2: eligible cells near Marmara facilities that are in the national top 10% (6-criteria model)
g = np.load(os.path.join(out, "v1", "score_grid.npy"))  # NaN = not eligible
NR, NC, XLL, YLL, CS = 840, 2340, 25.5, 35.5, 1 / 120
p90 = np.nanpercentile(g, 90)
r, c = np.nonzero(~np.isnan(g))
lat = np.radians(YLL + (NR - r - 0.5) * CS); lon = np.radians(XLL + (c + 0.5) * CS)
F = pd.read_csv(os.path.join(out, "v1", "facilities.csv"))
F = F[F.province.isin(["İstanbul", "Bursa", "Kocaeli"])]
near = np.zeros(r.size, bool)
for fl, fo in zip(np.radians(F.lat), np.radians(F.lon)):
    a = np.sin((lat - fl) / 2) ** 2 + np.cos(lat) * np.cos(fl) * np.sin((lon - fo) / 2) ** 2
    near |= 2 * 6371.0 * np.arcsin(np.sqrt(a)) <= 50
top = g[r, c] >= p90
print(f"H2: {near.sum()} eligible cells within 50 km of {len(F)} Marmara facilities; "
      f"{top[near].mean() * 100:.1f}% are in the national top 10% (p90 = {p90:.2f})")
