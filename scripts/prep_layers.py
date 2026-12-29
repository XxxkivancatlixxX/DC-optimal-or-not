#!/usr/bin/env python3
"""
Builds the v2 criterion layers on the model's grid (2340 x 840 cells, 30 arc-seconds,
25.5-45.0 E, 35.5-42.5 N) from the files in data/raw, and writes them as ESRI ASCII grids
into repo/layers so site_scorer.py can read them.

    .venv/bin/python -I scripts/prep_layers.py <project_dir>

Every combined layer (connectivity, cooling, access) is the mean of its sub-indicators,
each min-max scaled to 0..1 over land cells, so the group shares ONE weight in the model.
"""
import csv
import json
import os
import sys
import zipfile

import numpy as np
import rasterio
from rasterio import features
from rasterio.enums import Resampling
from rasterio.transform import from_origin
from rasterio.warp import reproject
from rasterio.windows import from_bounds
from scipy.signal import fftconvolve
from scipy.spatial import cKDTree

ROOT = sys.argv[1]
RAW = os.path.join(ROOT, "data", "raw")
OUT = os.path.join(ROOT, "repo", "layers")
NC, NR, CS, X0, Y1 = 2340, 840, 1 / 120, 25.5, 42.5
T = from_origin(X0, Y1, CS, CS)
LAT = Y1 - (np.arange(NR) + 0.5) * CS
LON = X0 + (np.arange(NC) + 0.5) * CS
LON2, LAT2 = np.meshgrid(LON, LAT)
R_EARTH = 6371.0088


def read_asc(name):
    a = np.loadtxt(os.path.join(OUT, name), skiprows=6)
    a[a == -9999] = np.nan
    return a


def write_asc(name, a):
    hdr = (f"ncols {NC}\nnrows {NR}\nxllcorner {X0}\nyllcorner {Y1 - NR * CS}\n"
           f"cellsize {CS}\nNODATA_value -9999")
    np.savetxt(os.path.join(OUT, name), np.where(np.isnan(a), -9999, a), header=hdr, comments="", fmt="%.5f")
    ok = ~np.isnan(a)
    print(f"  wrote {name}: {ok.sum()} cells, {np.nanmin(a):.4g}..{np.nanmax(a):.4g}")


def xyz(lat, lon):
    la, lo = np.radians(lat), np.radians(lon)
    return np.column_stack([np.cos(la) * np.cos(lo), np.cos(la) * np.sin(lo), np.sin(la)])


def dist_km(lats, lons):
    """Great-circle distance (km) from every grid cell to the nearest of the given points."""
    tree = cKDTree(xyz(np.asarray(lats), np.asarray(lons)))
    chord, _ = tree.query(xyz(LAT2.ravel(), LON2.ravel()))
    return (2 * R_EARTH * np.arcsin(np.clip(chord / 2, 0, 1))).reshape(NR, NC)


def scale01(a, land, benefit):
    lo, hi = np.nanmin(a[land]), np.nanmax(a[land])
    n = (a - lo) / (hi - lo)
    return n if benefit else 1 - n


def disk_kernel(radius_km, lat=39.0):
    # shortcut: one kernel shape for the mean latitude (39 N); cell width changes ~10% across
    # Türkiye. Upgrade to per-row kernels if radius results ever need to be exact.
    ry = radius_km / (111.32 * CS)
    rx = radius_km / (111.32 * np.cos(np.radians(lat)) * CS)
    y, x = np.mgrid[-int(ry):int(ry) + 1, -int(rx):int(rx) + 1]
    return ((y / ry) ** 2 + (x / rx) ** 2 <= 1).astype(float)


def onto_grid(src_path, band=1, resampling=Resampling.bilinear):
    dst = np.full((NR, NC), np.nan, dtype="float64")
    with rasterio.open(src_path) as r:
        reproject(rasterio.band(r, band), dst, dst_transform=T, dst_crs="EPSG:4326",
                  dst_nodata=np.nan, resampling=resampling)
    return dst


# ------------------------------------------------------------------ land mask
temp = read_asc("mean_annual_temp.asc")
land = ~np.isnan(read_asc("slope_deg.asc"))
print("land cells:", land.sum())

# ------------------------------------------------------------------ grid: >=154 kV substations
osm = json.load(open(os.path.join(RAW, "osm_substations.json")))["elements"]
pts = {"all": [], "ge154": []}
for e in osm:
    lat = e.get("lat", e.get("center", {}).get("lat"))
    lon = e.get("lon", e.get("center", {}).get("lon"))
    if lat is None:
        continue
    pts["all"].append((lat, lon))
    volts = [float(v) for v in str(e.get("tags", {}).get("voltage", "")).split(";") if v.strip().replace(".", "").isdigit()]
    if volts and max(volts) >= 154000:
        pts["ge154"].append((lat, lon))
print(f"OSM substations: {len(pts['all'])}, >=154 kV tagged: {len(pts['ge154'])}")
d154 = dist_km(*zip(*pts["ge154"]))
d154[~land] = np.nan
write_asc("dist_substation154_km.asc", d154)

# ------------------------------------------------------------------ grid reliability (EPDK OKSURE 2025)
adm1 = json.load(open(os.path.join(RAW, "boundaries", "tur_admin1.geojson")))
adm2 = json.load(open(os.path.join(RAW, "boundaries", "tur_admin2.geojson")))
anadolu = {"Adalar", "Atasehir", "Beykoz", "Cekmekoy", "Kadikoy", "Kartal", "Maltepe", "Pendik",
           "Sancaktepe", "Sultanbeyli", "Sile", "Tuzla", "Umraniye", "Uskudar"}
saidi = {}
with open(os.path.join(ROOT, "data", "dagitim_bolgeleri.csv")) as f:
    for row in csv.DictReader(f):
        for p in row["provinces"].split(";"):
            saidi[p] = float(row["oksure_2025_dk"])
shapes = [(ft["geometry"], saidi[ft["properties"]["adm1_name"]]) for ft in adm1["features"]
          if ft["properties"]["adm1_name"] != "Istanbul"]
ist = [ft for ft in adm2["features"] if ft["properties"]["adm1_name"] == "Istanbul"]
assert len(ist) == 39 and anadolu <= {ft["properties"]["adm2_name"] for ft in ist}
shapes += [(ft["geometry"], saidi["Istanbul-Anadolu" if ft["properties"]["adm2_name"] in anadolu
                                    else "Istanbul-Avrupa"]) for ft in ist]
missing = {ft["properties"]["adm1_name"] for ft in adm1["features"]} - set(saidi) - {"Istanbul"}
assert not missing, missing
rel = features.rasterize(shapes, out_shape=(NR, NC), transform=T, fill=np.nan, dtype="float64")
# coastal land cells whose centre falls just outside the polygons take the nearest province value
gap = land & np.isnan(rel)
if gap.any():
    have = ~np.isnan(rel)
    tree = cKDTree(np.column_stack(np.nonzero(have)))
    _, idx = tree.query(np.column_stack(np.nonzero(gap)))
    rel[gap] = rel[have][idx]
rel[~land] = np.nan
write_asc("grid_outage_min.asc", rel)

# province id raster, for the analysis tables
names = sorted({ft["properties"]["adm1_name"] for ft in adm1["features"]})
pid = features.rasterize([(ft["geometry"], names.index(ft["properties"]["adm1_name"]) + 1) for ft in adm1["features"]],
                         out_shape=(NR, NC), transform=T, fill=0, dtype="int32")
np.save(os.path.join(ROOT, "data", "province_id.npy"), pid)
json.dump(names, open(os.path.join(ROOT, "data", "province_names.json"), "w"))

# ------------------------------------------------------------------ connectivity (one criterion)
itu = json.load(open(os.path.join(RAW, "itu_fiber.geojson")))["features"]
nodes = set()
for ft in itu:
    g = ft["geometry"]
    lines = [g["coordinates"]] if g["type"] == "LineString" else g["coordinates"]
    for ln in lines:
        nodes.add((round(ln[0][1], 4), round(ln[0][0], 4)))
        nodes.add((round(ln[-1][1], 4), round(ln[-1][0], 4)))
nodes = [(la, lo) for la, lo in nodes if 35 <= la <= 43 and 25 <= lo <= 45.5]
print("ITU fiber end points in box:", len(nodes))
d_fiber = dist_km(*zip(*nodes))

fac = {f["id"]: f for f in json.load(open(os.path.join(RAW, "peeringdb_fac.json")))["data"]}
ixfac = json.load(open(os.path.join(RAW, "peeringdb_ixfac.json")))["data"]
ix_pts = {(round(fac[x["fac_id"]]["latitude"], 3), round(fac[x["fac_id"]]["longitude"], 3))
          for x in ixfac if x["fac_id"] in fac and fac[x["fac_id"]].get("latitude")}
no_coord = {x["fac_id"] for x in ixfac if x["fac_id"] not in fac or not fac[x["fac_id"]].get("latitude")}
print(f"PeeringDB: {len(fac)} TR facilities, {len({x['fac_id'] for x in ixfac})} host an exchange, "
      f"{len(no_coord)} of those lack coordinates, {len(ix_pts)} distinct exchange locations")
d_ix = dist_km(*zip(*ix_pts))

pop = onto_grid(os.path.join(RAW, "worldpop_2025_1km.tif"), resampling=Resampling.nearest)
pop = np.nan_to_num(np.where(pop < 0, 0, pop))
pop100 = fftconvolve(pop, disk_kernel(100), mode="same")
pop100 = np.log10(np.clip(pop100, 1, None))   # market reach: diminishing returns, log scale
print(f"WorldPop total {pop.sum():,.0f}")

conn = np.nanmean(np.stack([scale01(d_fiber, land, False), scale01(d_ix, land, False),
                            scale01(pop100, land, True)]), axis=0)
conn[~land] = np.nan
write_asc("connectivity_index.asc", conn)
for nm, a in [("dist_fiber_km", d_fiber), ("dist_ix_km", d_ix), ("pop100km_log10", pop100)]:
    a = a.copy(); a[~land] = np.nan
    np.save(os.path.join(ROOT, "data", nm + ".npy"), a.astype("float32"))

# ------------------------------------------------------------------ cooling climate (one criterion)
bio5 = onto_grid(os.path.join(RAW, "worldclim_bio_TUR.tif"), band=5, resampling=Resampling.nearest)
url = "/vsicurl/https://os.zhdk.cloud.switch.ch/chelsav2/GLOBAL/climatologies/1981-2010/hurs/CHELSA_hurs_07_1981-2010_V.2.1.tif"
with rasterio.open(url) as r:
    # shortcut: CHELSA's grid is offset by 1/60 of a cell from ours; read as-is (no resampling)
    w = from_bounds(X0, Y1 - NR * CS, X0 + NC * CS, Y1, r.transform).round_offsets().round_lengths()
    hurs = r.read(1, window=w).astype("float64")
assert hurs.shape == (NR, NC), hurs.shape
hurs = np.where(hurs == 65535, np.nan, hurs * 0.01)
cool = np.mean(np.stack([scale01(temp, land, False), scale01(bio5, land, False), scale01(hurs, land, False)]), axis=0)
cool[~land] = np.nan
write_asc("cooling_index.asc", cool)
np.save(os.path.join(ROOT, "data", "bio5.npy"), bio5.astype("float32"))
np.save(os.path.join(ROOT, "data", "hurs_jul.npy"), hurs.astype("float32"))

# ------------------------------------------------------------------ access (one criterion)
tt = onto_grid(os.path.join(RAW, "travel_time_cities.tif"), resampling=Resampling.nearest)
tt[tt < 0] = np.nan
air = []
with open(os.path.join(RAW, "airports_TR.csv"), encoding="utf-8") as f:
    for row in csv.DictReader(f):
        if row["type"] in ("large_airport", "medium_airport"):
            air.append((float(row["latitude_deg"]), float(row["longitude_deg"])))
print("large/medium airports:", len(air))
d_air = dist_km(*zip(*air))
acc = np.nanmean(np.stack([scale01(tt, land, False), scale01(d_air, land, False)]), axis=0)
acc[~land | np.isnan(tt)] = np.nan
write_asc("access_index.asc", acc)

# ------------------------------------------------------------------ wildfire (EFFIS 2016-2025)
burn = np.zeros((NR, NC))
kept = dropped = 0
for y in range(2016, 2026):
    for ft in json.load(open(os.path.join(RAW, f"effis_{y}.geojson")))["features"]:
        p = ft["properties"]
        if float(p.get("AGRIAREAS") or 0) > 50:   # stubble burning, not wildfire
            dropped += 1
            continue
        kept += 1
        burn += features.rasterize([(ft["geometry"], 1)], out_shape=(NR, NC), transform=T,
                                   fill=0, all_touched=True, dtype="uint8")
print(f"EFFIS polygons kept {kept}, dropped as cropland {dropped}")
cell_km2 = (111.32 * CS) ** 2 * np.cos(np.radians(LAT2))
fire = fftconvolve((burn > 0) * cell_km2, disk_kernel(10), mode="same")   # burnt km2 within 10 km
fire = np.clip(fire, 0, None)
fire[~land] = np.nan
write_asc("wildfire_burnt_km2_10km.asc", fire)

# ------------------------------------------------------------------ landslide (NASA, classes 1-5)
with rasterio.open(os.path.join(RAW, "nasa_landslide.tif")) as r:
    ls = r.read(1, window=from_bounds(X0, Y1 - NR * CS, X0 + NC * CS, Y1, r.transform).round_offsets().round_lengths()).astype("float64")
assert ls.shape == (NR, NC)
ls[(ls < 1) | (ls > 5)] = np.nan     # 0 = water / unlabelled, 127 = nodata
gap = land & np.isnan(ls)
print(f"landslide: land cells without class 1-5: {gap.sum()} (filled from nearest classified cell)")
have = ~np.isnan(ls)
_, idx = cKDTree(np.column_stack(np.nonzero(have))).query(np.column_stack(np.nonzero(gap)))
ls[gap] = ls[have][idx]
ls[~land] = np.nan
write_asc("landslide_class.asc", ls)

# ------------------------------------------------------------------ protected areas, WDPA Dec 2026
import geopandas as gpd
z = zipfile.ZipFile(os.path.join(RAW, "wdpa_dec2026_TUR.zip"))
tmp = os.path.join(ROOT, "data", "wdpa")
os.makedirs(tmp, exist_ok=True)
polys = []
for part in [n for n in z.namelist() if n.endswith(".zip")]:
    z.extract(part, tmp)
    for layer in zipfile.ZipFile(os.path.join(tmp, part)).namelist():
        if layer.endswith("polygons.shp"):
            g = gpd.read_file(f"zip://{os.path.join(tmp, part)}!{layer}")
            polys.append(g)
import pandas as pd
assert polys, "no polygon layer found in the WDPA zip"
wdpa = gpd.GeoDataFrame(pd.concat(polys, ignore_index=True), crs=polys[0].crs)
wdpa = wdpa[wdpa["STATUS"].isin(["Designated", "Inscribed", "Established"])]
print(f"WDPA Dec 2026 polygons used: {len(wdpa)}")
prot = features.rasterize([(g, 1) for g in wdpa.geometry.to_crs(4326)], out_shape=(NR, NC),
                          transform=T, fill=0, dtype="uint8").astype("float64")
prot[~land] = np.nan
write_asc("protected_area_2026_12.asc", prot)
print("done")
