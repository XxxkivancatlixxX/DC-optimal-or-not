# Site scorer

Give it a latitude and longitude. It returns an MCDM score out of 100, a verdict
(OPTIMAL, ACCEPTABLE, SUBOPTIMAL or EXCLUDED), and a written reason.

It has two files:

| File | Purpose |
|---|---|
| `site_scorer.py` | The program. You should not need to edit it. |
| `criteria.json` | Your criteria, weights, constraints and verdict thresholds. You edit this. |

Needs Python 3.9+ and `numpy`. `pandas` is needed only for batch mode (`--csv`).

## Quick start

1. Check the code works (uses synthetic data, results are meaningless):

       python3 site_scorer.py --selftest

2. Prepare your layers (next section) and put them in a `layers/` folder next to `criteria.json`.
3. Score a location:

       python3 site_scorer.py 41.02 29.18

4. Score many locations:

       python3 site_scorer.py --csv datacenters.csv --out scored.csv

## Preparing the layers

Every criterion is one raster layer. All layers must be:

- **ESRI ASCII grid files** (`.asc`)
- **In EPSG:4326** (plain latitude/longitude, degrees)
- **On exactly the same grid**: same extent, same cell size, same number of rows and columns.
  The program stops with an error if they differ.
- Cell size for 1 km: about 0.009 degrees (0.00833 is the usual 30 arc-second grid).

The easiest way in QGIS:

1. Set the project CRS to EPSG:4326.
2. Use **Raster > Projections > Warp (Reproject)** on each layer. Set the target CRS to EPSG:4326, the output resolution to 0.00833 degrees, and the output extent to the same box for every layer (for example, a layer covering Turkey). Use the same extent for all.
3. Use **Raster > Conversion > Translate (Convert Format)**, and under the extra options add `-of AAIGrid`, or just export as `Arc/Info ASCII Grid`.
4. Save each file under the name that `criteria.json` expects.

Vector data (substations, protected areas, flood polygons) must be turned into rasters first:
- Distance to substations: **Proximity (Raster Distance)** in kilometres, on your grid.
- Protected areas: **Rasterize**, with value 1 inside and 0 outside.

Cells with no data (sea, outside Turkey) should use the NODATA value `-9999`. They are ignored.

### Layers the shipped config expects

| Layer file | What it holds | Direction |
|---|---|---|
| `layers/seismic_pga.asc` | Seismic hazard (for example peak ground acceleration) | cost: lower is better |
| `layers/water_stress.asc` | Water stress index | cost |
| `layers/mean_annual_temp.asc` | Mean annual temperature | cost |
| `layers/dist_substation_km.asc` | Distance to the nearest substation, km | cost |
| `layers/renewable_potential.asc` | Solar and/or wind potential index | benefit: higher is better |
| `layers/flood_susceptibility.asc` | Flood susceptibility | cost |
| `layers/slope_deg.asc` | Slope in degrees (hard constraint) | |
| `layers/protected_area.asc` | 1 inside a protected area, 0 outside (hard constraint) | |

These are placeholders. Replace them with your team's final criteria.

Places to look for data (check licences and versions yourself): Turkey's national earthquake hazard
map from AFAD, WorldClim or ERA5 for temperature, WRI Aqueduct for water stress, JRC flood hazard
maps, Global Solar Atlas and Global Wind Atlas for renewables, a DEM such as SRTM or Copernicus for
slope, Protected Planet (WDPA) for protected areas, and OpenStreetMap power data or TEİAŞ for substations.

## Editing `criteria.json`

### criteria

    {"id": "water_stress", "label": "Water stress", "unit": "index",
     "layer": "layers/water_stress.asc", "direction": "cost", "weight": 1}

| Field | Meaning |
|---|---|
| `id` | Short name, no spaces. |
| `label`, `unit` | Used in the written reasons. Optional. |
| `layer` | Path to the `.asc` file, relative to `criteria.json`. |
| `direction` | `"benefit"` if higher values are better, `"cost"` if lower values are better. |
| `weight` | Any positive number. Weights are rescaled to sum to 1 automatically. |
| `min`, `max` | Optional. Values at or below `min` score 0 (or 1 for cost), at or above `max` score 1 (or 0). If left out, the layer's own national minimum and maximum are used. Set these when you have a meaningful limit. |

To add a criterion, add another entry. To drop one, delete it. The program rescales the weights.

### hard_constraints

Cells that break a rule are removed from the analysis entirely, and a point inside one gets the verdict EXCLUDED.

    {"layer": "layers/slope_deg.asc", "op": ">", "value": 15, "reason": "slope too steep to build"}

`op` can be `>`, `>=`, `<`, `<=` or `==`. The `reason` text appears in the output.

### verdict

| Field | Meaning | Shipped value |
|---|---|---|
| `optimal_percentile` | Needed (with the gap rule) for OPTIMAL | 90 |
| `acceptable_percentile` | Needed for ACCEPTABLE | 60 |
| `optimal_gap` | Largest allowed score gap to the best cell nearby, for OPTIMAL | 5 points |
| `search_radius_km` | How far to look for a better nearby site | 50 |

These values are placeholders. Choose them with your team and state them in your report.

## Reading the output

    Location        41.00000, 29.00000
    Verdict         SUBOPTIMAL
    Score           52.8 / 100
    Percentile      59.1
    Best within 50 km 56.8 at 40.6500, 28.8500  (gap 4.0)
    Reason          Ranks at the 59th percentile ... Main weaknesses: ...
    Criterion table ...
    Robustness      ...

- **Score**: weighted sum of the normalised criteria, 0 to 100.
- **Percentile**: the share of eligible cells in the whole grid that score lower.
- **Best within N km / gap**: the best eligible cell nearby, and how many points better it is.
- **Reason**: why the verdict was given, which criteria are weak, and where a better cell lies.
- **Criterion table**: raw value, share of Turkey the site beats on that criterion, points earned out of points possible, and a rating (weak below 25%, strong at 75% or above).
- **Robustness** (only with `--sens`): see below.

### Robustness check

    python3 site_scorer.py 41.02 29.18 --sens 200

This re-scores the site 200 times with the weights randomly perturbed around yours, and reports how
often the verdict stays the same. Report it alongside any SUBOPTIMAL finding. A verdict that holds in
nearly all runs does not depend on your exact weights. One that flips often does, and should be described that way.

## Batch mode

Make a CSV with a `lat` and a `lon` column (or `latitude` and `longitude`). Other columns are kept.

    name,lat,lon
    Equinix IL2,41.0212,29.1802

Run:

    python3 site_scorer.py --csv datacenters.csv --out scored.csv

The output keeps your columns and adds `verdict`, `score`, `percentile`, `best_nearby_score`, `gap`,
`best_lat`, `best_lon`, `reason`, `weakest_criteria`, `main_drivers`, and (with `--sens`)
`same_verdict_share`. The data center list from datacentermap.com has addresses only, so it needs
coordinates added first.

## Map app (graphical version)

`scorer_app.py` puts the same scorer on a map. Keep it in the same folder as `site_scorer.py` and `criteria.json`.

    python3 scorer_app.py --demo                 # try it with synthetic data first
    python3 scorer_app.py --datacenters my.csv   # real run

It opens a page in your browser (address `http://127.0.0.1:8000`). The page loads the map library and the street
map from the internet, so your browser must be online. Your layers and the scoring stay on your computer.

What you can do:

- **Click anywhere on the map** to score that spot: verdict, score, percentile, gap to the best cell within 50 km,
  the written reason, and the per-criterion table. A dashed line points to the better cell nearby.
- **Colour overlay** of the score for every cell (red low, green high). Grey cells are ruled out by a hard constraint.
- **Data centers tab:** every data center from your CSV as a coloured pin (green optimal, amber acceptable, red
  suboptimal, grey excluded), listed lowest ranked first. Click one to see why.
- **Best sites tab:** the highest scoring cells in the whole area, kept apart by a minimum spacing you choose.
- **Weights tab:** move the sliders and press Apply. The overlay, the pins and every verdict update.
- **Test against weight changes** on any site shows how often its verdict survives random weight changes.

The data center CSV needs `name`, `lat` and `lon` columns (`operator` and `market` are optional). The list from
datacentermap.com has addresses only, so add the coordinates first.

## Putting the existing data centers on the map

The list from datacentermap.com has addresses but no coordinates. `geocode_datacenters.py` adds them
using OpenStreetMap's free Nominatim service. Run it on your own computer (it needs internet):

    python3 geocode_datacenters.py --email you@example.com

It reads `turkey_datacenters_datacentermap.csv` and writes `datacenters.csv`, which `scorer_app.py` loads by
default. It takes a few minutes, because Nominatim allows one request per second. Pass your own email with
`--email`; it is only sent to Nominatim, as its usage policy requires. Results are cached, so you can stop and re-run.

Each address is tried from most to least precise, and the new `precision` column records what matched:

| precision | meaning |
|---|---|
| address | the full street address was found |
| area | only the industrial zone or campus (for example Dudullu OSB) was found |
| postcode | only the postcode and district were found |
| city | only the city centre was found, so the position is rough |
| not found | nothing matched, so the site is left off the map |

In the app, anything that is not `address` gets a dashed outline and "approximate location" in its panel.
Check those by hand: open `datacenters.csv`, correct `lat` and `lon` from a map, and set `precision` to `address`.
This matters most for the sites that matched only at city level, because a pin in the centre of a city can fall
in the wrong 1 km cell and give the wrong verdict. Sites marked "planned" in the list are left out of the map,
since they do not exist yet.

## Things to know

- **Missing layers.** If a criterion's file is missing, it is skipped with a warning, the remaining weights are rescaled, and the result is labelled PROVISIONAL. If every layer is missing, the program stops and lists the files it expected.
- **Outside the grid or no data.** A point outside your grid prints OUTSIDE GRID. A point on a no-data cell prints NO DATA.
- **The score is only as good as the layers.** The verdict depends on your criteria, weights and thresholds. Say that plainly in your report.
- **What the score leaves out.** If your criteria do not include latency, fiber and customer proximity, the score measures physical and resource suitability only. Operators choose Istanbul largely for those reasons, so state this limit.
- **Facilities on the same site.** Facilities that share a campus have the same score. Treat them as one decision.
- **Coordinates for the scorer.** The point is matched to the 1 km cell that contains it, so a geocoding error of a few hundred metres usually does not matter.
