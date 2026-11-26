#!/usr/bin/env python3
"""
geocode_datacenters.py - add lat/lon to the data center list using OpenStreetMap's Nominatim.

    python3 geocode_datacenters.py --email you@example.com
    python3 geocode_datacenters.py --email you@example.com --in turkey_datacenters_datacentermap.csv --out datacenters.csv

Reads the CSV from datacentermap.com (needs an `address` column, `market` helps) and writes
datacenters.csv, which scorer_app.py picks up automatically.

Each address is tried from most to least precise. The `precision` column says which one matched:
    address   the full street address was found
    area      only the industrial zone / campus (for example "Dudullu OSB") was found
    postcode  only the postcode and district were found
    city      only the city centre was found (a rough position, check it by hand)
Rows that are not "address" are approximate. Open the file, fix lat/lon by hand where it matters,
and set precision to "address" (or leave it) once you have checked the spot on the map.

Nominatim's usage policy applies: at most 1 request per second, and a real contact address in the
request. Pass yours with --email. It is only sent to Nominatim as part of the User-Agent.
Results are cached in geocode_cache.json, so you can stop and re-run.

Uses only the Python standard library. Needs internet access.
"""
import argparse
import csv
import json
import os
import re
import sys
import time
import urllib.parse
import urllib.request

TR_BOX = (35.5, 42.5, 25.3, 45.0)  # south, north, west, east: anything outside is rejected
NOT_LISTED = ("not listed", "no street address", "street address not")


def in_turkey(lat, lon):
    return TR_BOX[0] <= lat <= TR_BOX[1] and TR_BOX[2] <= lon <= TR_BOX[3]


def candidates(row):
    """(precision, query) pairs from most to least precise."""
    addr = (row.get("address") or "").strip()
    market = (row.get("market") or "").strip()
    clean = re.sub(r"\(.*?\)", "", addr).strip(" ,")
    out = []
    if clean and not any(t in addr.lower() for t in NOT_LISTED):
        out.append(("address", f"{clean}, Turkey"))
    m = re.search(r"\b(\d{5})\b\s+([^\d,()]+)", clean)
    postal = m.group(1) if m else None
    district = m.group(2).strip() if m else None
    osb = re.search(r"([^,\d]*?(?:OSB|Organize Sanayi|Teknokent|Teknopark)[^,\d]*)", clean, re.I)
    place = district or market
    if osb and place:
        out.append(("area", f"{osb.group(1).strip()}, {place}, Turkey"))
    elif osb:
        out.append(("area", f"{osb.group(1).strip()}, Turkey"))
    if postal and district:
        out.append(("postcode", f"{postal} {district}, Turkey"))
    if market:
        out.append(("city", f"{market}, Turkey"))
    seen, uniq = set(), []
    for p, q in out:
        if q not in seen:
            seen.add(q)
            uniq.append((p, q))
    return uniq


def query_nominatim(q, email):
    url = "https://nominatim.openstreetmap.org/search?" + urllib.parse.urlencode(
        {"q": q, "format": "jsonv2", "limit": 1, "countrycodes": "tr"})
    req = urllib.request.Request(url, headers={"User-Agent": f"datacenter-siting-student-project ({email})"})
    with urllib.request.urlopen(req, timeout=30) as r:
        data = json.loads(r.read().decode("utf-8"))
    if not data:
        return None
    return float(data[0]["lat"]), float(data[0]["lon"])


def run(rows, email, cache_path, lookup=query_nominatim, pause=1.1):
    cache = {}
    if cache_path and os.path.exists(cache_path):
        with open(cache_path, encoding="utf-8") as f:
            cache = json.load(f)
    out, stats = [], {}
    for i, row in enumerate(rows, 1):
        hit = None
        for prec, q in candidates(row):
            if q in cache:
                res = cache[q]
            else:
                try:
                    res = lookup(q, email)
                except Exception as e:
                    print(f"  lookup failed for {q!r}: {e}", file=sys.stderr)
                    res = "error"
                if res != "error":
                    cache[q] = res
                    if cache_path:
                        with open(cache_path, "w", encoding="utf-8") as f:
                            json.dump(cache, f, ensure_ascii=False)
                time.sleep(pause)
            if res and res != "error" and in_turkey(*res):
                hit = (prec, q, res)
                break
        r2 = dict(row)
        if hit:
            r2.update(lat=round(hit[2][0], 6), lon=round(hit[2][1], 6), precision=hit[0], matched_query=hit[1])
        else:
            r2.update(lat="", lon="", precision="not found", matched_query="")
        stats[r2["precision"]] = stats.get(r2["precision"], 0) + 1
        out.append(r2)
        print(f"[{i}/{len(rows)}] {row.get('name', '')[:38]:<38} {r2['precision']}")
    return out, stats


def main():
    here = os.path.dirname(os.path.abspath(__file__))
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--email", required=True, help="your contact email, sent to Nominatim as required by its policy")
    ap.add_argument("--in", dest="inp", default=os.path.join(here, "turkey_datacenters_datacentermap.csv"))
    ap.add_argument("--out", default=os.path.join(here, "datacenters.csv"))
    ap.add_argument("--cache", default=os.path.join(here, "geocode_cache.json"))
    a = ap.parse_args()
    with open(a.inp, newline="", encoding="utf-8-sig") as f:
        rd = csv.DictReader(f)
        rows, fields = list(rd), list(rd.fieldnames or [])
    out, stats = run(rows, a.email, a.cache)
    for extra in ("lat", "lon", "precision", "matched_query"):
        if extra not in fields:
            fields.append(extra)
    with open(a.out, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(out)
    print("\nwritten", a.out)
    for k, v in sorted(stats.items(), key=lambda kv: -kv[1]):
        print(f"  {k:<10} {v}")
    print("Rows that are not 'address' are approximate: check them on the map and correct lat/lon by hand.")


if __name__ == "__main__":
    main()
