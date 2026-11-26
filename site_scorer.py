#!/usr/bin/env python3
"""
site_scorer.py - give it a location, get an MCDM score and a verdict.

    python3 site_scorer.py 41.02 29.18                  # one point (lat lon)
    python3 site_scorer.py --csv datacenters.csv --out scored.csv   # many points
    python3 site_scorer.py 41.02 29.18 --sens 200       # + weight-robustness test
    python3 site_scorer.py --selftest                   # code check on SYNTHETIC data

How it works
  1. Every criterion is a raster layer (ESRI ASCII grid, .asc, EPSG:4326, same grid for all).
     Export from QGIS: Raster > Conversion > Translate, format "Arc/Info ASCII Grid".
  2. Each layer is normalised to 0..1 (benefit: high is good, cost: low is good).
  3. Score = weighted sum x 100. Hard constraints remove cells entirely (EXCLUDED).
  4. Verdict compares the point with (a) all eligible cells in the country (percentile)
     and (b) the best eligible cell within search_radius_km (the "gap").
        OPTIMAL     percentile >= optimal_percentile and gap <= optimal_gap
        ACCEPTABLE  percentile >= acceptable_percentile
        SUBOPTIMAL  below that
        EXCLUDED    a hard constraint is violated at the point
  5. --sens N perturbs the weights N times and reports how often the verdict class holds,
     so a "suboptimal" finding can be shown to not depend on one weight choice.

Criteria, weights and thresholds live in criteria.json. The shipped values are PLACEHOLDERS.
A criterion whose layer file is missing is skipped with a warning and the remaining weights
are renormalised, and the report says the result is provisional.
"""
import argparse
import json
import math
import os
import sys
import tempfile
from typing import Any, Dict

import numpy as np

R_EARTH = 6371.0088


# ---------------------------------------------------------------- grid I/O
def read_asc(path):
    with open(path) as f:
        hdr, n_hdr = {}, 0
        for line in f:
            parts = line.split()
            if not parts or not parts[0][0].isalpha():
                break
            hdr[parts[0].lower()] = float(parts[1])
            n_hdr += 1
    cs = hdr["cellsize"]
    ncols, nrows = int(hdr["ncols"]), int(hdr["nrows"])
    xll = hdr["xllcorner"] if "xllcorner" in hdr else hdr["xllcenter"] - cs / 2
    yll = hdr["yllcorner"] if "yllcorner" in hdr else hdr["yllcenter"] - cs / 2
    nodata = hdr.get("nodata_value", -9999.0)
    data = np.loadtxt(path, skiprows=n_hdr, dtype=np.float64).reshape(nrows, ncols)
    data[data == nodata] = np.nan
    return data, dict(ncols=ncols, nrows=nrows, xll=xll, yll=yll, cs=cs)


def write_asc(path, data, meta, nodata=-9999.0):
    out = np.where(np.isnan(data), nodata, data)
    hdr = (f"ncols {meta['ncols']}\nnrows {meta['nrows']}\nxllcorner {meta['xll']}\n"
           f"yllcorner {meta['yll']}\ncellsize {meta['cs']}\nNODATA_value {nodata}")
    np.savetxt(path, out, header=hdr, comments="", fmt="%.5f")


def ordinal(n):
    n = int(round(n))
    suf = "th" if 10 <= n % 100 <= 20 else {1: "st", 2: "nd", 3: "rd"}.get(n % 10, "th")
    return f"{n}{suf}"


def haversine_km(lat1, lon1, lat2, lon2):
    p1, p2 = np.radians(lat1), np.radians(lat2)
    dphi = p2 - p1
    dl = np.radians(lon2) - np.radians(lon1)
    a = np.sin(dphi / 2) ** 2 + np.cos(p1) * np.cos(p2) * np.sin(dl / 2) ** 2
    return 2 * R_EARTH * np.arcsin(np.sqrt(a))


OPS = {">": np.greater, ">=": np.greater_equal, "<": np.less,
       "<=": np.less_equal, "==": np.equal}


def rate(beats, better):
    """beats / better: % of eligible cells strictly worse / strictly better than the site."""
    if better == 0 and beats > 0:      # joint best: ties must not make it look weak
        return "strong"
    if beats < 25 and better > beats:
        return "weak"
    return "strong" if beats >= 75 else "average"


# ---------------------------------------------------------------- scorer
class Scorer:
    def __init__(self, cfg_path):
        with open(cfg_path) as f:
            self.cfg = json.load(f)
        base = os.path.dirname(os.path.abspath(cfg_path))
        self.warnings = []
        self.meta = None

        names, weights, norms, raws, units, labels = [], [], [], [], [], []
        for c in self.cfg["criteria"]:
            p = os.path.join(base, c["layer"])
            if not os.path.exists(p):
                self.warnings.append(f"layer missing for '{c['id']}' ({c['layer']}): criterion skipped")
                continue
            arr, meta = read_asc(p)
            self._same_grid(meta, p)
            lo = c.get("min", np.nanmin(arr))
            hi = c.get("max", np.nanmax(arr))
            n = np.clip((arr - lo) / (hi - lo), 0, 1) if hi > lo else np.zeros_like(arr)
            if c["direction"] == "cost":
                n = 1 - n
            names.append(c["id"])
            weights.append(float(c["weight"]))
            norms.append(n)
            raws.append(arr)
            units.append(c.get("unit", ""))
            labels.append(c.get("label", c["id"].replace("_", " ")))
        if not norms:
            expected = "\n".join(f"  {os.path.join(base, c['layer'])}" for c in self.cfg["criteria"])
            sys.exit("No criterion layers found, so there is nothing to score yet.\n"
                     "Put these .asc files in place (or edit the paths in criteria.json):\n"
                     f"{expected}\nSee README.md, section 'Preparing the layers'.\n"
                     "To check that the code itself works, run:  python3 site_scorer.py --selftest")

        self.total_criteria = len(self.cfg["criteria"])
        self.names, self.units, self.labels = names, units, labels
        self.w = np.array(weights) / np.sum(weights)
        N = np.stack(norms)                                   # (k, rows, cols)
        Rw = np.stack(raws)                                   # raw values, for the report

        self.excluded = np.zeros(N.shape[1:], dtype=bool)
        self.constraint_layers = []
        for hc in self.cfg.get("hard_constraints", []):
            p = os.path.join(base, hc["layer"])
            if not os.path.exists(p):
                self.warnings.append(f"constraint layer missing ({hc['layer']}): '{hc['reason']}' NOT enforced")
                continue
            arr, meta = read_asc(p)
            self._same_grid(meta, p)
            with np.errstate(invalid="ignore"):
                bad = OPS[hc["op"]](arr, hc["value"]) & ~np.isnan(arr)
            self.excluded |= bad
            self.constraint_layers.append((hc, arr))

        valid = ~np.isnan(N).any(axis=0) & ~self.excluded
        self.valid_idx = np.flatnonzero(valid.ravel())
        self.S = N.reshape(len(names), -1)[:, self.valid_idx]  # (k, n_valid)
        self.R = Rw.reshape(len(names), -1)[:, self.valid_idx]
        self.base = (self.w @ self.S) * 100
        self.valid_grid = valid
        self.opt = self.cfg["verdict"]

    def set_weights(self, weights):
        """Replace the weights (dict id->value or list in criteria order) and recompute scores."""
        if isinstance(weights, dict):
            weights = [float(weights.get(n, 0)) for n in self.names]
        w = np.array(weights, dtype=float)
        if w.sum() <= 0:
            raise ValueError("weights must sum to more than 0")
        self.w = w / w.sum()
        self.base = (self.w @ self.S) * 100

    def _same_grid(self, meta, path):
        if self.meta is None:
            self.meta = meta
        elif any(abs(self.meta[k] - meta[k]) > 1e-9 for k in meta):
            sys.exit(f"{path}: grid differs from the first layer. Resample all layers to one grid.")

    # -- helpers
    def _rc(self, lat, lon):
        m = self.meta
        top = m["yll"] + m["nrows"] * m["cs"]
        r = int(math.floor((top - lat) / m["cs"]))
        c = int(math.floor((lon - m["xll"]) / m["cs"]))
        if 0 <= r < m["nrows"] and 0 <= c < m["ncols"]:
            return r, c
        return None

    def _center(self, r, c):
        m = self.meta
        top = m["yll"] + m["nrows"] * m["cs"]
        return top - (r + 0.5) * m["cs"], m["xll"] + (c + 0.5) * m["cs"]

    def _classify(self, pct, gap):
        o = self.opt
        if pct >= o["optimal_percentile"] and gap <= o["optimal_gap"]:
            return "OPTIMAL"
        if pct >= o["acceptable_percentile"]:
            return "ACCEPTABLE"
        return "SUBOPTIMAL"

    def _reason(self, res):
        """Plain-language explanation of the verdict."""
        o, v = self.opt, res["verdict"]
        pct, gap, rad = res["percentile"], res["gap"], o["search_radius_km"]

        def fmt(c):
            unit = f" {c['unit']}" if c["unit"] else ""
            return f"{c['label']} ({c['raw']:.3g}{unit}; better than only {c['beats_pct']:.0f}% of Turkey)"

        weak = sorted([c for c in res["criteria"] if c["rating"] == "weak"], key=lambda c: -c["lost"])
        strong = sorted([c for c in res["criteria"] if c["rating"] == "strong"], key=lambda c: -c["points"])
        s = []
        if v == "OPTIMAL":
            s.append(f"Scores {res['score']:.1f}/100, in the top {100 - pct:.0f}% of eligible cells, and no cell "
                     f"within {rad:.0f} km beats it by more than {gap:.1f} points.")
        elif v == "ACCEPTABLE":
            why = []
            if pct < o["optimal_percentile"]:
                why.append(f"it ranks at the {ordinal(pct)} percentile (optimal needs {ordinal(o['optimal_percentile'])})")
            if gap > o["optimal_gap"]:
                why.append(f"a cell {gap:.1f} points better exists within {rad:.0f} km (tolerance {o['optimal_gap']})")
            s.append(f"Not optimal because {' and '.join(why)}. It still clears the acceptable line "
                     f"({ordinal(o['acceptable_percentile'])} percentile).")
        else:
            s.append(f"Ranks at the {ordinal(pct)} percentile of eligible cells, below the "
                     f"{ordinal(o['acceptable_percentile'])} needed to count as acceptable "
                     f"(score {res['score']:.1f}/100).")
        if v != "OPTIMAL":
            if weak:
                s.append("Main weaknesses: " + "; ".join(fmt(c) for c in weak[:3]) + ".")
            else:
                top = sorted(res["criteria"], key=lambda c: -c["lost"])[:2]
                s.append("No single criterion is very weak; the shortfall is spread across "
                         + ", ".join(c["label"] for c in top) + ".")
            if res["drivers"] and gap > 0.5:
                gains = ", ".join(f"{n.replace('_', ' ')} (+{x:.1f})" for n, x in res["drivers"][:2])
                s.append(f"A better cell {gap:.1f} points higher lies within {rad:.0f} km at "
                         f"{res['best_lat']:.3f}, {res['best_lon']:.3f}, gaining mostly on {gains}.")
        if strong:
            s.append("In its favour: " + ", ".join(c["label"] for c in strong[:3]) + ".")
        return " ".join(s)

    def _neighbors(self, lat, lon, r, c):
        m, rad = self.meta, self.opt["search_radius_km"]
        dr = int(math.ceil(rad / 111.32 / m["cs"]))
        dc = int(math.ceil(rad / (111.32 * max(math.cos(math.radians(lat)), 0.2)) / m["cs"]))
        rs = np.arange(max(r - dr, 0), min(r + dr + 1, m["nrows"]))
        cs_ = np.arange(max(c - dc, 0), min(c + dc + 1, m["ncols"]))
        rr, cc = np.meshgrid(rs, cs_, indexing="ij")
        top = m["yll"] + m["nrows"] * m["cs"]
        la = top - (rr + 0.5) * m["cs"]
        lo = m["xll"] + (cc + 0.5) * m["cs"]
        inside = haversine_km(lat, lon, la, lo) <= rad
        flat = (rr * m["ncols"] + cc)[inside]
        pos = np.searchsorted(self.valid_idx, flat)
        keep = pos < len(self.valid_idx)
        pos, flat = pos[keep], flat[keep]
        return pos[self.valid_idx[pos] == flat]

    # -- main entry
    def score_point(self, lat, lon, sens=0, seed=1):
        res: Dict[str, Any] = dict(lat=lat, lon=lon, verdict=None, score=None, percentile=None,
                   best_nearby_score=None, gap=None, best_lat=None, best_lon=None,
                   drivers=[], breakdown={}, reasons=[], robustness=None)
        rc = self._rc(lat, lon)
        if rc is None:
            res["verdict"] = "OUTSIDE GRID"
            return res
        r, c = rc
        if self.excluded[r, c]:
            res["verdict"] = "EXCLUDED"
            for hc, arr in self.constraint_layers:
                with np.errstate(invalid="ignore"):
                    if OPS[hc["op"]](arr[r, c], hc["value"]):
                        res["reasons"].append(f"{hc['reason']} (value {arr[r, c]:.3g} {hc['op']} {hc['value']})")
            return res
        flat = r * self.meta["ncols"] + c
        pos = int(np.searchsorted(self.valid_idx, flat))
        if pos >= len(self.valid_idx) or self.valid_idx[pos] != flat:
            res["verdict"] = "NO DATA"
            return res

        nb = self._neighbors(lat, lon, r, c)
        score = float(self.base[pos])
        pct = float((self.base < score).mean() * 100)
        best = nb[np.argmax(self.base[nb])]
        gap = float(self.base[best] - score)
        bl, bo = self._center(*divmod(int(self.valid_idx[best]), self.meta["ncols"]))

        res.update(score=score, percentile=pct, best_nearby_score=float(self.base[best]),
                   gap=gap, best_lat=bl, best_lon=bo,
                   verdict=self._classify(pct, gap))
        res["breakdown"] = {n: float(self.w[i] * self.S[i, pos] * 100) for i, n in enumerate(self.names)}
        loss = (self.S[:, best] - self.S[:, pos]) * self.w * 100
        order = np.argsort(-loss)
        res["drivers"] = [(self.names[i], float(loss[i])) for i in order if loss[i] > 0.05]
        crit = []
        for i, n in enumerate(self.names):
            beats = float((self.S[i] < self.S[i, pos]).mean() * 100)
            better = float((self.S[i] > self.S[i, pos]).mean() * 100)
            crit.append(dict(
                id=n, label=self.labels[i], unit=self.units[i], raw=float(self.R[i, pos]),
                norm=float(self.S[i, pos]), weight=float(self.w[i]), beats_pct=beats,
                points=float(self.w[i] * self.S[i, pos] * 100), points_max=float(self.w[i] * 100),
                lost=float(self.w[i] * (1 - self.S[i, pos]) * 100),
                rating=rate(beats, better)))
        res["criteria"] = crit
        res["reason"] = self._reason(res)

        if sens:
            rng = np.random.default_rng(seed)
            same = below = 0
            for _ in range(sens):
                wp = rng.dirichlet(self.w * 50 + 1e-6)
                sc = wp @ self.S * 100
                p = float((sc < sc[pos]).mean() * 100)
                g = float(sc[nb].max() - sc[pos])
                same += self._classify(p, g) == res["verdict"]
                below += p < self.opt["acceptable_percentile"]
            res["robustness"] = dict(runs=sens, same_class=same / sens, suboptimal_share=below / sens)
        return res

    def provisional_note(self):
        used = len(self.names)
        if used < self.total_criteria or self.warnings:
            return f"PROVISIONAL: {used} of {self.total_criteria} criteria used."
        return None


# ---------------------------------------------------------------- output
def report(res, scorer):
    L = [f"Location        {res['lat']:.5f}, {res['lon']:.5f}", f"Verdict         {res['verdict']}"]
    if res["verdict"] == "EXCLUDED":
        L.append("Reason          hard constraint violated:")
        L += [f"  - {x}" for x in res["reasons"]]
    elif res["score"] is not None:
        o = scorer.opt
        L += [f"Score           {res['score']:.1f} / 100",
              f"Percentile      {res['percentile']:.1f} (of eligible cells; optimal >= {o['optimal_percentile']}, acceptable >= {o['acceptable_percentile']})",
              f"Best within {o['search_radius_km']:.0f} km {res['best_nearby_score']:.1f} at {res['best_lat']:.4f}, {res['best_lon']:.4f}  (gap {res['gap']:.1f})",
              "", "Reason          " + res["reason"], "",
              f"{'Criterion':<26}{'Value':>12}{'Beats':>8}{'Points':>14}  Rating"]
        for c in sorted(res["criteria"], key=lambda c: c["beats_pct"]):
            val = f"{c['raw']:.3g} {c['unit']}".strip()
            L.append(f"{c['label']:<26}{val:>12}{c['beats_pct']:>7.0f}%{c['points']:>8.1f}/{c['points_max']:<5.1f}  {c['rating']}")
        L.append("('Beats' = share of Turkey's eligible cells this site is better than on that criterion)")
        if res["robustness"]:
            rb = res["robustness"]
            L.append(f"Robustness      verdict unchanged in {rb['same_class']*100:.0f}% of {rb['runs']} weight perturbations; "
                     f"below 'acceptable' in {rb['suboptimal_share']*100:.0f}%")
    note = scorer.provisional_note()
    if note:
        L.append(note)
    L += [f"WARNING: {w}" for w in scorer.warnings]
    return "\n".join(L)


def sorted_weak(criteria):
    """Criteria rated weak, most points lost first."""
    return sorted((c for c in criteria if c["rating"] == "weak"), key=lambda c: -c["lost"])


def run_batch(scorer, csv_path, out_path, sens):
    import pandas as pd
    df = pd.read_csv(csv_path)
    cols = {c.lower(): c for c in df.columns}
    la = cols.get("lat") or cols.get("latitude")
    lo = cols.get("lon") or cols.get("lng") or cols.get("longitude")
    if not la or not lo:
        sys.exit("CSV needs lat/lon columns (lat,lon or latitude,longitude).")
    rows = []
    for _, row in df.iterrows():
        r = scorer.score_point(float(row[la]), float(row[lo]), sens=sens)
        rows.append(dict(verdict=r["verdict"], score=r["score"], percentile=r["percentile"],
                         best_nearby_score=r["best_nearby_score"], gap=r["gap"],
                         best_lat=r["best_lat"], best_lon=r["best_lon"],
                         reason=r["reason"] if "reason" in r else "; ".join(r["reasons"]),
                         weakest_criteria="; ".join(c["label"] for c in sorted_weak(r.get("criteria", []))[:3]),
                         main_drivers="; ".join(f"{n} (-{v:.1f})" for n, v in r["drivers"][:3]),
                         same_verdict_share=(r["robustness"] or {}).get("same_class")))
    out = pd.concat([df, pd.DataFrame(rows)], axis=1)
    out.to_csv(out_path, index=False)
    print(out["verdict"].value_counts().to_string())
    print(f"written {out_path}")
    note = scorer.provisional_note()
    if note:
        print(note)
    for w in scorer.warnings:
        print("WARNING:", w)


# ---------------------------------------------------------------- self test
def make_synthetic(tmp):
    """Writes SYNTHETIC layers + criteria.json into tmp. The numbers mean nothing."""
    os.makedirs(os.path.join(tmp, "layers"), exist_ok=True)
    here = os.path.dirname(os.path.abspath(__file__))
    with open(os.path.join(here, "criteria.json")) as f:
        cfg = json.load(f)
    meta = dict(ncols=190, nrows=60, xll=26.0, yll=36.0, cs=0.1)
    rng = np.random.default_rng(7)
    yy, xx = np.mgrid[0:meta["nrows"], 0:meta["ncols"]]

    def field():
        z = np.sum([rng.uniform(0.5, 1.5) * np.sin(xx / rng.uniform(8, 30) + rng.uniform(0, 6))
                    * np.cos(yy / rng.uniform(5, 15) + rng.uniform(0, 6)) for _ in range(4)], axis=0)
        return (z - z.min()) / (z.max() - z.min())

    sea = (yy > 40) & (xx < 20)
    for c in cfg["criteria"]:
        f = field() * (c.get("max", 100) - c.get("min", 0)) + c.get("min", 0)
        f[sea] = np.nan
        write_asc(os.path.join(tmp, c["layer"]), f, meta)
    for hc in cfg["hard_constraints"]:
        f = field() * (30 if "slope" in hc["layer"] else 1)
        if "protected" in hc["layer"]:
            f = (f > 0.8).astype(float)
        write_asc(os.path.join(tmp, hc["layer"]), f, meta)
    with open(os.path.join(tmp, "criteria.json"), "w") as f:
        json.dump(cfg, f)
    return os.path.join(tmp, "criteria.json")


def selftest():
    """Builds SYNTHETIC layers to prove the code runs. The numbers mean nothing."""
    tmp = tempfile.mkdtemp(prefix="scorer_selftest_")
    s = Scorer(make_synthetic(tmp))
    print("SYNTHETIC DATA - code check only, results are meaningless\n")
    for lat, lon in [(39.0, 32.0), (38.0, 40.0), (41.0, 29.0)]:
        print(report(s.score_point(lat, lon, sens=50), s), "\n")
    print("selftest finished OK")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("lat", nargs="?", type=float)
    ap.add_argument("lon", nargs="?", type=float)
    ap.add_argument("--config", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "criteria.json"))
    ap.add_argument("--csv")
    ap.add_argument("--out", default="scored.csv")
    ap.add_argument("--sens", type=int, default=0, help="weight-perturbation runs")
    ap.add_argument("--selftest", action="store_true")
    a = ap.parse_args()
    if a.selftest:
        return selftest()
    s = Scorer(a.config)
    if a.csv:
        return run_batch(s, a.csv, a.out, a.sens)
    if a.lat is None or a.lon is None:
        ap.error("give lat lon, or --csv FILE")
    print(report(s.score_point(a.lat, a.lon, sens=a.sens), s))


if __name__ == "__main__":
    main()