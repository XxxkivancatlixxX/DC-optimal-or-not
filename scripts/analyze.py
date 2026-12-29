#!/usr/bin/env python3
"""
Produces every number, table and figure the report needs, for one criteria file.

    .venv/bin/python -I scripts/analyze.py <project_dir> <criteria.json> <out_dir> [--snap-km 2]

Writes out_dir/results.json, facilities.csv, top10.csv and the figures. Uses the team's
Scorer from repo/site_scorer.py unchanged, so the numbers match what the map tool shows.
"""
import argparse
import json
import os
import sys

import numpy as np
import pandas as pd
from scipy import ndimage

ap = argparse.ArgumentParser()
ap.add_argument("root"); ap.add_argument("config"); ap.add_argument("out")
ap.add_argument("--snap-km", type=float, default=2.0)
ap.add_argument("--runs", type=int, default=200)
ap.add_argument("--seed", type=int, default=42, help="seed for the fully random weight test")
A = ap.parse_args()
sys.path.insert(0, os.path.join(A.root, "repo"))
from site_scorer import Scorer, haversine_km, read_asc  # noqa: E402

os.makedirs(A.out, exist_ok=True)
s = Scorer(A.config)
base_dir = os.path.dirname(os.path.abspath(A.config))
cfg = s.cfg
m = s.meta
NR, NC = m["nrows"], m["ncols"]
R = {"config": os.path.basename(A.config), "criteria": s.names, "labels": s.labels, "warnings": s.warnings}

# ------------------------------------------------------------------ national surface
data_mask = np.ones((NR, NC), bool)
for c in cfg["criteria"]:
    data_mask &= ~np.isnan(read_asc(os.path.join(base_dir, c["layer"]))[0])
excl = {}
for hc, arr in s.constraint_layers:
    from site_scorer import OPS
    with np.errstate(invalid="ignore"):
        excl[hc["reason"]] = int((OPS[hc["op"]](arr, hc["value"]) & data_mask).sum())
sc = s.base
p90, p60 = np.percentile(sc, [90, 60])
R["national"] = dict(cells_total=NR * NC, cells_with_data=int(data_mask.sum()), excluded_by=excl,
                     excluded_total=int((s.excluded & data_mask).sum()), eligible=int(sc.size),
                     eligible_share=sc.size / data_mask.sum(), score_min=float(sc.min()), score_max=float(sc.max()),
                     score_mean=float(sc.mean()), score_p90=float(p90), score_p60=float(p60))
score_grid = np.full(NR * NC, np.nan); score_grid[s.valid_idx] = sc; score_grid = score_grid.reshape(NR, NC)

# ------------------------------------------------------------------ provinces / districts
import geopandas as gpd
from shapely.geometry import Point
adm2 = gpd.read_file(os.path.join(A.root, "data", "raw", "boundaries", "tur_admin2.geojson"))
TR = {"Istanbul": "İstanbul", "Izmir": "İzmir", "Corlu": "Çorlu", "Korfez": "Körfez", "Cekmekoy": "Çekmeköy",
      "Agri": "Ağrı", "Bingol": "Bingöl", "Canakkale": "Çanakkale", "Cankiri": "Çankırı", "Corum": "Çorum",
      "Diyarbakir": "Diyarbakır", "Elazig": "Elazığ", "Eskisehir": "Eskişehir", "Gumushane": "Gümüşhane",
      "Kirklareli": "Kırklareli", "Kirsehir": "Kırşehir", "Kutahya": "Kütahya", "Mugla": "Muğla", "Mus": "Muş",
      "Nevsehir": "Nevşehir", "Nigde": "Niğde", "Sanliurfa": "Şanlıurfa", "Usak": "Uşak", "Tekirdag": "Tekirdağ",
      "Kirikkale": "Kırıkkale", "Sirnak": "Şırnak", "Bartin": "Bartın", "Igdir": "Iğdır", "Karabuk": "Karabük",
      "Duzce": "Düzce", "Aydin": "Aydın", "Balikesir": "Balıkesir", "Adiyaman": "Adıyaman", "Mugla ": "Muğla"}


def where(lat, lon):
    hit = adm2[adm2.contains(Point(lon, lat))]
    if hit.empty:
        d = adm2.distance(Point(lon, lat))
        hit = adm2.loc[[d.idxmin()]]
    p, dname = hit.iloc[0]["adm1_name"], hit.iloc[0]["adm2_name"]
    return TR.get(p, p), TR.get(dname, dname)


# ------------------------------------------------------------------ facilities
df = pd.read_csv(os.path.join(A.root, "repo", "datacenters.csv"))
df = df[df.status == "listed"].reset_index(drop=True)
R["facilities_operational"] = len(df)
valid_flat = s.valid_idx
data_rc = np.argwhere(data_mask)


def snap(lat, lon):
    """Coastal NO DATA points: move to the nearest cell centre with data within snap_km."""
    r = int((m["yll"] + NR * m["cs"] - lat) // m["cs"]); c = int((lon - m["xll"]) // m["cs"])
    k = int(np.ceil(A.snap_km / 0.7)) + 1
    best = None
    for rr in range(max(r - k, 0), min(r + k + 1, NR)):
        for cc in range(max(c - k, 0), min(c + k + 1, NC)):
            if data_mask[rr, cc]:
                la, lo = s._center(rr, cc)
                d = float(haversine_km(lat, lon, la, lo))
                if d <= A.snap_km and (best is None or d < best[0]):
                    best = (d, la, lo)
    return best


rows, res_list = [], []
for i, f in df.iterrows():
    lat, lon = f.lat, f.lon
    res = s.score_point(lat, lon, sens=A.runs)
    snapped = None
    if res["verdict"] == "NO DATA":
        b = snap(lat, lon)
        if b:
            snapped = round(b[0], 2)
            lat, lon = b[1], b[2]
            res = s.score_point(lat, lon, sens=A.runs)
    prov, dist = where(f.lat, f.lon)
    res_list.append(res)
    rows.append(dict(name=f["name"], market=f.market, province=prov, district=dist, precision=f.precision,
                     lat=f.lat, lon=f.lon, snapped_km=snapped, verdict=res["verdict"], score=res["score"],
                     percentile=res["percentile"], gap=res["gap"],
                     same_verdict=(res["robustness"] or {}).get("same_class"),
                     weak="; ".join(c["label"] for c in res.get("criteria", []) if c["rating"] == "weak"),
                     reason=res.get("reason", "; ".join(res.get("reasons", [])))))
F = pd.DataFrame(rows)
scored = F[F.score.notna()].copy()
pos = []
for r_ in res_list:
    if r_["score"] is not None:
        rc = s._rc(r_["lat"], r_["lon"]); flat = rc[0] * NC + rc[1]
        pos.append(int(np.searchsorted(valid_flat, flat)))
pos = np.array(pos)
nbs = [s._neighbors(r_["lat"], r_["lon"], *s._rc(r_["lat"], r_["lon"])) for r_ in res_list if r_["score"] is not None]

vc = F.verdict.value_counts().to_dict()
R["facility_verdicts"] = vc
R["snapped"] = int(F.snapped_km.notna().sum())
R["scored"] = len(scored)
R["scored_medians"] = dict(score=float(scored.score.median()), percentile=float(scored.percentile.median()),
                           gap=float(scored.gap.median()))
R["median_minus_p60"] = float(scored.score.median() - p60)
R["robust_80"] = int((scored.same_verdict >= 0.8).sum())
R["robust_median_by_class"] = scored.groupby("verdict").same_verdict.median().to_dict()
uniq = scored.drop_duplicates(["lat", "lon"])
R["unique_locations"] = dict(n=int(F.drop_duplicates(["lat", "lon"]).shape[0]), scored=len(uniq),
                             verdicts=uniq.verdict.value_counts().to_dict())
good_loc = scored[scored.precision.isin(["address", "area"])]
R["precise_subset"] = dict(n=int(F.precision.isin(["address", "area"]).sum()), scored=len(good_loc),
                           verdicts=good_loc.verdict.value_counts().to_dict(),
                           median_score=float(good_loc.score.median()) if len(good_loc) else None)
R["by_province"] = (F.assign(v=F.verdict).pivot_table(index="province", columns="v", values="name",
                                                       aggfunc="count", fill_value=0)).to_dict(orient="index")
weak_counts = {lab: 0 for lab in s.labels}
for r_ in res_list:
    for c in r_.get("criteria", []):
        if c["rating"] == "weak":
            weak_counts[c["label"]] += 1
R["weak_criteria"] = weak_counts

# ------------------------------------------------------------------ robustness: fully random weights
k = len(s.names)
rng = np.random.default_rng(A.seed)
base_v = scored.verdict.values
same = np.zeros(len(pos))
for _ in range(A.runs):
    wp = rng.dirichlet(np.ones(k))
    scx = wp @ s.S * 100
    srt = np.sort(scx)
    pct = np.searchsorted(srt, scx[pos], side="left") / srt.size * 100
    gap = np.array([scx[nb].max() for nb in nbs]) - scx[pos]
    same += np.array([s._classify(p, g) for p, g in zip(pct, gap)]) == base_v
R["robust_uniform"] = dict(robust_80=int((same / A.runs >= 0.8).sum()), median_same=float(np.median(same / A.runs)))

# ------------------------------------------------------------------ drop one criterion at a time
w0 = s.w.copy()
drop = {}
for i, n in enumerate(s.names):
    w = w0.copy(); w[i] = 0
    s.set_weights(list(w))
    srt = np.sort(s.base)
    pct = np.searchsorted(srt, s.base[pos], side="left") / srt.size * 100
    gap = np.array([s.base[nb].max() for nb in nbs]) - s.base[pos]
    v = np.array([s._classify(p, g) for p, g in zip(pct, gap)])
    drop[s.labels[i]] = dict(changed=int((v != base_v).sum()), suboptimal=int((v == "SUBOPTIMAL").sum()),
                             acceptable=int((v == "ACCEPTABLE").sum()), optimal=int((v == "OPTIMAL").sum()))
s.set_weights(list(w0))
R["drop_one"] = drop

# ------------------------------------------------------------------ class thresholds
thr = []
for op, ac, g in [(90, 60, 5), (85, 50, 5), (95, 70, 5), (90, 60, 10)]:
    s.opt = dict(cfg["verdict"], optimal_percentile=op, acceptable_percentile=ac, optimal_gap=g)
    v = [s._classify(p, gg) for p, gg in zip(scored.percentile, scored.gap)]
    thr.append(dict(opt=op, acc=ac, gap=g, optimal=v.count("OPTIMAL"), acceptable=v.count("ACCEPTABLE"),
                    suboptimal=v.count("SUBOPTIMAL")))
s.opt = cfg["verdict"]
R["thresholds"] = thr

# ------------------------------------------------------------------ top candidates (usable land only)
eligible = s.valid_grid
core = ndimage.binary_erosion(eligible, structure=np.ones((3, 3), bool), border_value=0)
R["core_cells"] = int(core.sum())


def top_sites(mask, n=10, sep=60):
    sg = np.where(mask, score_grid, -np.inf).ravel()
    order = np.argsort(-sg)
    picked = []
    for idx in order:
        if not np.isfinite(sg[idx]):
            break
        la, lo = s._center(*divmod(int(idx), NC))
        if all(haversine_km(la, lo, a, b) >= sep for a, b, _ in picked):
            picked.append((la, lo, float(sg[idx])))
            if len(picked) == n:
                break
    return picked


raw_layers = {c["id"]: read_asc(os.path.join(base_dir, c["layer"]))[0] for c in cfg["criteria"]}
extra = {}
for nm in ["dist_ix_km", "dist_fiber_km", "bio5", "hurs_jul"]:
    p = os.path.join(A.root, "data", nm + ".npy")
    if os.path.exists(p):
        extra[nm] = np.load(p)
temp = read_asc(os.path.join(A.root, "repo", "layers", "mean_annual_temp.asc"))[0]
d154 = read_asc(os.path.join(A.root, "repo", "layers", "dist_substation154_km.asc"))[0]
top_rows = []
plain = top_sites(eligible)
R["plain_top10_in_core"] = sum(bool(core[s._rc(la, lo)]) for la, lo, _ in plain)
for rank, (la, lo, scv) in enumerate(top_sites(core), 1):
    r, c = s._rc(la, lo)
    res = s.score_point(la, lo, sens=A.runs)
    prov, dist = where(la, lo)
    row = dict(rank=rank, province=prov, district=dist, lat=round(la, 3), lon=round(lo, 3), score=round(scv, 1),
               verdict=res["verdict"], same=res["robustness"]["same_class"], temp_c=round(float(temp[r, c]), 1),
               d154_km=round(float(d154[r, c]), 1), seismic_g=round(float(raw_layers["seismic_hazard"][r, c]), 2),
               water=round(float(raw_layers["water_stress"][r, c]), 1))
    for nm, a in extra.items():
        row[nm] = round(float(a[r, c]), 1)
    top_rows.append(row)
pd.DataFrame(top_rows).to_csv(os.path.join(A.out, "top10.csv"), index=False)
R["top10"] = top_rows
F.to_csv(os.path.join(A.out, "facilities.csv"), index=False)
json.dump(R, open(os.path.join(A.out, "results.json"), "w"), ensure_ascii=False, indent=1, default=float)
np.save(os.path.join(A.out, "score_grid.npy"), score_grid.astype("float32"))
np.save(os.path.join(A.out, "excluded.npy"), (s.excluded & data_mask))
print(json.dumps({k_: R[k_] for k_ in ["national", "facility_verdicts", "snapped", "scored", "scored_medians",
                                       "median_minus_p60", "robust_80", "robust_uniform", "precise_subset",
                                       "unique_locations", "weak_criteria", "drop_one", "thresholds",
                                       "core_cells", "plain_top10_in_core"]}, ensure_ascii=False, indent=1, default=float))
print(pd.DataFrame(top_rows).to_string())
