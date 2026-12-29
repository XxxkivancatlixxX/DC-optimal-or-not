#!/usr/bin/env python3
"""
Share of each 1 km model cell that lies inside the JRC 100-year flood zone (depth > 0),
from the 90 m grid inside repo/layers/turkey_flood_100y.zip. Writes layers/flood_fraction.asc.

    .venv/bin/python -I scripts/flood_fraction.py <project_dir>
"""
import io
import os
import sys
import zipfile

import numpy as np

ROOT = sys.argv[1]
LAY = os.path.join(ROOT, "repo", "layers")
NC, NR, CS, X0, Y1 = 2340, 840, 1 / 120, 25.5, 42.5

zf = zipfile.ZipFile(os.path.join(LAY, "turkey_flood_100y.zip"))
f = io.TextIOWrapper(zf.open("turkey_flood_100y.asc"))
hdr = {}
for _ in range(6):
    k, v = f.readline().split()
    hdr[k.lower()] = float(v)
nc, nr, cs = int(hdr["ncols"]), int(hdr["nrows"]), hdr["cellsize"]
top = hdr["yllcorner"] + nr * cs
col = np.floor((hdr["xllcorner"] + (np.arange(nc) + 0.5) * cs - X0) / CS).astype(int)
inside = (col >= 0) & (col < NC)
flooded = np.zeros((NR, NC))
total = np.zeros((NR, NC))
for i in range(nr):
    row = np.array(f.readline().split(), dtype=np.float32)
    assert row.size == nc, (i, row.size)
    R = int(np.floor((Y1 - (top - (i + 0.5) * cs)) / CS))
    if not 0 <= R < NR:
        continue
    np.add.at(total[R], col[inside], 1)
    np.add.at(flooded[R], col[inside], (row[inside] > 0) & (row[inside] != hdr["nodata_value"]))
frac = np.where(total > 0, flooded / np.maximum(total, 1), 0.0)
land = np.loadtxt(os.path.join(LAY, "slope_deg.asc"), skiprows=6) != -9999
frac[~land] = np.nan
out = np.where(np.isnan(frac), -9999, frac)
np.savetxt(os.path.join(LAY, "flood_fraction.asc"), out, comments="", fmt="%.4f",
           header=f"ncols {NC}\nnrows {NR}\nxllcorner {X0}\nyllcorner {Y1 - NR * CS}\ncellsize {CS}\nNODATA_value -9999")
v = frac[land]
print("land cells", land.sum(), "any flood", (v > 0).sum(), ">=25%", (v >= .25).sum(), ">=50%", (v >= .5).sum())
