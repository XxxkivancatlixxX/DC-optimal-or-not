#!/usr/bin/env python3
"""
scorer_app.py - map interface for site_scorer.py

    python3 scorer_app.py                       # uses criteria.json and datacenters.csv
    python3 scorer_app.py --datacenters my.csv  # CSV with name, lat, lon columns
    python3 scorer_app.py --demo                # SYNTHETIC data, to see how the app works

Opens http://127.0.0.1:8000 in your browser. Click anywhere on the map to score that spot.
The page loads the map library and the street map from the internet, so your browser needs
to be online. Your layer files and the scoring stay on your computer.

Needs: Python 3.9+, numpy. Keep this file next to site_scorer.py and criteria.json.
"""
import argparse
import csv
import json
import math
import os
import struct
import sys
import tempfile
import threading
import webbrowser
import zlib
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlparse

import numpy as np

import site_scorer as ss

LOCK = threading.RLock()


# ------------------------------------------------------------------ helpers
def conv(o):
    if isinstance(o, np.floating):
        return float(o)
    if isinstance(o, np.integer):
        return int(o)
    if isinstance(o, np.bool_):
        return bool(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    raise TypeError(f"not JSON serialisable: {type(o)}")


def png_bytes(rgba):
    h, w, _ = rgba.shape
    raw = b"".join(b"\x00" + rgba[y].tobytes() for y in range(h))

    def chunk(tag, data):
        body = tag + data
        return struct.pack(">I", len(data)) + body + struct.pack(">I", zlib.crc32(body) & 0xFFFFFFFF)

    return (b"\x89PNG\r\n\x1a\n"
            + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 6, 0, 0, 0))
            + chunk(b"IDAT", zlib.compress(raw, 6))
            + chunk(b"IEND", b""))


def merc(lat):
    return np.log(np.tan(np.pi / 4 + np.radians(lat) / 2))


# ------------------------------------------------------------------ state
class App:
    def __init__(self, scorer, dc_path, demo):
        self.s = scorer
        self.demo = demo
        self.dc_path = dc_path
        self.dc_note = None
        self.dc_rows = self._read_dc(dc_path)
        self.initial_w = {n: float(w) for n, w in zip(scorer.names, scorer.w)}
        self.version = 0
        self._png = None
        self._dc_cache = None
        self._scale = (0.0, 100.0)

    # ---- data centers
    def _read_dc(self, path):
        if not path or not os.path.exists(path):
            self.dc_note = "No data center file found. Use --datacenters FILE.csv (columns: name, lat, lon)."
            return []
        rows = []
        with open(path, newline="", encoding="utf-8-sig") as f:
            rd = csv.DictReader(f)
            cols = {c.lower().strip(): c for c in (rd.fieldnames or [])}
            la = cols.get("lat") or cols.get("latitude")
            lo = cols.get("lon") or cols.get("lng") or cols.get("longitude")
            if not la or not lo:
                self.dc_note = (f"{os.path.basename(path)} has no lat/lon columns yet. Run "
                                "geocode_datacenters.py to add them (see the README), or add them by hand.")
                return []
            nm = cols.get("name")
            op = cols.get("operator")
            mk = cols.get("market")
            st = cols.get("status")
            pr = cols.get("precision")
            skipped = planned = approx = 0
            for r in rd:
                if st and str(r.get(st) or "").strip().lower().startswith("planned"):
                    planned += 1
                    continue
                try:
                    lat, lon = float(r[la]), float(r[lo])
                except (TypeError, ValueError):
                    skipped += 1
                    continue
                prec = (str(r.get(pr) or "").strip().lower() if pr else "")
                if prec and prec != "address":
                    approx += 1
                rows.append(dict(name=(r.get(nm) if nm else "") or f"Site {len(rows) + 1}",
                                 operator=(r.get(op) if op else "") or "",
                                 market=(r.get(mk) if mk else "") or "", lat=lat, lon=lon, precision=prec))
            notes = []
            if planned:
                notes.append(f"{planned} planned site(s) left out (not built yet).")
            if skipped:
                notes.append(f"{skipped} row(s) skipped: missing or invalid lat/lon.")
            if approx:
                notes.append(f"{approx} location(s) are approximate (dashed outline): check them by hand.")
            self.dc_note = " ".join(notes) or None
        return rows

    def datacenters(self):
        with LOCK:
            if self._dc_cache is None:
                out = []
                for d in self.dc_rows:
                    res = self.s.score_point(d["lat"], d["lon"])
                    out.append(dict(d, res=res))
                self._dc_cache = out
            return self._dc_cache

    # ---- overlay
    def _grid(self):
        s, m = self.s, self.s.meta
        G = np.full(m["nrows"] * m["ncols"], np.nan)
        G[s.valid_idx] = s.base
        return G.reshape(m["nrows"], m["ncols"])

    def overlay_png(self):
        with LOCK:
            if self._png is not None:
                return self._png
            s, m = self.s, self.s.meta
            G = self._grid()
            lo, hi = np.percentile(s.base, [2, 98])
            if hi - lo < 1e-9:
                hi = lo + 1
            self._scale = (float(lo), float(hi))
            north = m["yll"] + m["nrows"] * m["cs"]
            south = m["yll"]
            stride = max(1, int(math.ceil(max(m["nrows"], m["ncols"]) / 1100)))
            out_h = max(2, int(math.ceil(m["nrows"] / stride)))
            ys = np.linspace(merc(north), merc(south), out_h)
            lats = np.degrees(2 * np.arctan(np.exp(ys)) - np.pi / 2)
            rows = np.clip(((north - lats) / m["cs"]).astype(int), 0, m["nrows"] - 1)
            cols = np.arange(0, m["ncols"], stride)
            sub = G[np.ix_(rows, cols)]
            exc = s.excluded[np.ix_(rows, cols)]
            t = np.clip((sub - lo) / (hi - lo), 0, 1)
            stops = [0, 0.5, 1]
            red, amb, grn = (214, 69, 69), (240, 200, 60), (46, 158, 91)
            img = np.zeros(sub.shape + (4,), dtype=np.uint8)
            for k in range(3):
                img[..., k] = np.interp(np.nan_to_num(t), stops, [red[k], amb[k], grn[k]])
            img[..., 3] = np.where(np.isnan(sub), 0, 255)
            img[exc] = (90, 96, 105, 120)
            self._png = png_bytes(img)
            return self._png

    def set_weights(self, w):
        with LOCK:
            self.s.set_weights(w)
            self.version += 1
            self._png = None
            self._dc_cache = None

    # ---- best sites
    def top(self, n, min_km):
        s, m = self.s, self.s.meta
        with LOCK:
            k = min(len(s.base), 400000)
            order = np.argsort(-s.base)[:k]
            flat = s.valid_idx[order]
            r, c = np.divmod(flat, m["ncols"])
            top_edge = m["yll"] + m["nrows"] * m["cs"]
            lats = top_edge - (r + 0.5) * m["cs"]
            lons = m["xll"] + (c + 0.5) * m["cs"]
            alive = np.ones(k, dtype=bool)
            picks = []
            for _ in range(n):
                idx = np.flatnonzero(alive)
                if idx.size == 0:
                    break
                i = idx[0]
                picks.append((float(lats[i]), float(lons[i])))
                alive &= ss.haversine_km(lats[i], lons[i], lats, lons) >= min_km
            return [dict(rank=i + 1, lat=la, lon=lo, res=s.score_point(la, lo))
                    for i, (la, lo) in enumerate(picks)]

    def config(self):
        s, m = self.s, self.s.meta
        self.overlay_png()
        return dict(
            criteria=[dict(id=n, label=s.labels[i], unit=s.units[i], weight=float(s.w[i] * 100))
                      for i, n in enumerate(s.names)],
            bounds=dict(south=m["yll"], west=m["xll"], north=m["yll"] + m["nrows"] * m["cs"],
                        east=m["xll"] + m["ncols"] * m["cs"]),
            verdict=s.opt, demo=self.demo, warnings=s.warnings, provisional=s.provisional_note(),
            cell_deg=m["cs"], dc_note=self.dc_note, dc_count=len(self.dc_rows),
            scale=dict(lo=self._scale[0], hi=self._scale[1]), version=self.version)


# ------------------------------------------------------------------ server
def make_handler(app):
    class H(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def _send(self, code, body, ctype):
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def _json(self, obj, code=200):
            self._send(code, json.dumps(obj, default=conv).encode(), "application/json")

        def do_GET(self):
            u = urlparse(self.path)
            q = {k: v[0] for k, v in parse_qs(u.query).items()}
            try:
                if u.path == "/":
                    self._send(200, PAGE.encode(), "text/html; charset=utf-8")
                elif u.path == "/api/config":
                    with LOCK:
                        self._json(app.config())
                elif u.path == "/api/overlay.png":
                    self._send(200, app.overlay_png(), "image/png")
                elif u.path == "/api/score":
                    lat, lon = float(q["lat"]), float(q["lon"])
                    sens = max(0, min(int(q.get("sens", 0)), 500))
                    with LOCK:
                        self._json(app.s.score_point(lat, lon, sens=sens))
                elif u.path == "/api/datacenters":
                    self._json(app.datacenters())
                elif u.path == "/api/top":
                    n = max(1, min(int(q.get("n", 10)), 50))
                    km = max(1.0, float(q.get("min_km", 60)))
                    self._json(app.top(n, km))
                else:
                    self._send(404, b"not found", "text/plain")
            except Exception as e:  # report to the page instead of dying
                self._json({"error": f"{type(e).__name__}: {e}"}, 500)

        def do_POST(self):
            u = urlparse(self.path)
            try:
                n = int(self.headers.get("Content-Length", 0))
                body = json.loads(self.rfile.read(n) or b"{}")
                if u.path == "/api/weights":
                    app.set_weights({k: float(v) for k, v in body.items()})
                    self._json(app.config())
                else:
                    self._send(404, b"not found", "text/plain")
            except Exception as e:
                self._json({"error": f"{type(e).__name__}: {e}"}, 400)

    return H


def demo_datacenters(scorer, tmp):
    rng = np.random.default_rng(11)
    pick = rng.choice(len(scorer.valid_idx), 14, replace=False)
    m = scorer.meta
    top_edge = m["yll"] + m["nrows"] * m["cs"]
    path = os.path.join(tmp, "demo_datacenters.csv")
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["name", "operator", "lat", "lon"])
        for i, p in enumerate(pick):
            r, c = divmod(int(scorer.valid_idx[p]), m["ncols"])
            w.writerow([f"Demo site {i + 1} (synthetic)", "none", round(top_edge - (r + 0.5) * m["cs"], 4),
                        round(m["xll"] + (c + 0.5) * m["cs"], 4)])
    return path


def main():
    here = os.path.dirname(os.path.abspath(__file__))
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=os.path.join(here, "criteria.json"))
    ap.add_argument("--datacenters", default=os.path.join(here, "datacenters.csv"))
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--demo", action="store_true", help="synthetic data, for trying the app")
    ap.add_argument("--no-browser", action="store_true")
    a = ap.parse_args()

    dc = a.datacenters
    if a.demo:
        tmp = tempfile.mkdtemp(prefix="scorer_demo_")
        scorer = ss.Scorer(ss.make_synthetic(tmp))
        dc = demo_datacenters(scorer, tmp)
    else:
        scorer = ss.Scorer(a.config)
    app = App(scorer, dc, a.demo)

    server = None
    for port in range(a.port, a.port + 10):
        try:
            server = ThreadingHTTPServer(("127.0.0.1", port), make_handler(app))
            break
        except OSError:
            continue
    if server is None:
        sys.exit("No free port found near " + str(a.port))
    url = f"http://127.0.0.1:{port}"
    print(f"Map app running at {url}   (Ctrl+C to stop)")
    if app.dc_note:
        print("Note:", app.dc_note)
    for w in scorer.warnings:
        print("WARNING:", w)
    if a.demo:
        print("DEMO MODE: all data is synthetic, results mean nothing.")
    if not a.no_browser:
        threading.Timer(0.8, lambda: webbrowser.open(url)).start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nstopped")


PAGE = r"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Data Center Site Scorer</title>
<link rel="stylesheet" href="https://unpkg.com/leaflet@1.9.4/dist/leaflet.css">
<style>
:root{--bg:#f6f7f9;--panel:#ffffff;--fg:#1b2430;--muted:#5d6877;--line:#dde2e8;--accent:#1f5fbf;
--good:#2e9e5b;--mid:#d9a006;--bad:#d64545;--off:#6b7280;--soft:#eef1f5}
@media (prefers-color-scheme:dark){:root{--bg:#10151c;--panel:#18202a;--fg:#e6ebf1;--muted:#9aa6b5;--line:#2a3441;
--accent:#6aa6ff;--soft:#222c38}}
*{box-sizing:border-box}
html,body{height:100%;margin:0}
body{font:14px/1.45 system-ui,-apple-system,"Segoe UI",Roboto,sans-serif;background:var(--bg);color:var(--fg);
display:grid;grid-template-columns:1fr 400px;grid-template-rows:auto 1fr}
#banner{grid-column:1/-1;grid-row:1;padding:6px 14px;background:#7a4b00;color:#fff;font-size:13px}
#banner[hidden]{display:none}
#map{min-height:0;height:100%}
#side{grid-column:2;grid-row:2;background:var(--panel);border-left:1px solid var(--line);display:flex;flex-direction:column;min-height:0;min-width:0}
#tabs{display:flex;border-bottom:1px solid var(--line)}
#tabs button{flex:1;padding:10px 6px;border:0;background:none;color:var(--muted);font:inherit;cursor:pointer;
border-bottom:2px solid transparent}
#tabs button[aria-selected=true]{color:var(--fg);border-bottom-color:var(--accent);font-weight:600}
.pane{padding:14px;overflow:auto;flex:1;min-height:0}
.pane[hidden]{display:none}
h2{font-size:15px;margin:0 0 8px}
.muted{color:var(--muted)}
.pill{display:inline-block;padding:3px 10px;border-radius:99px;color:#fff;font-weight:700;font-size:12px;letter-spacing:.04em}
.metrics{display:grid;grid-template-columns:repeat(3,1fr);gap:8px;margin:10px 0}
.metrics div{background:var(--soft);border-radius:6px;padding:7px 8px}
.metrics b{display:block;font-size:17px;font-variant-numeric:tabular-nums}
.metrics span{font-size:11px;color:var(--muted)}
.reason{background:var(--soft);border-radius:6px;padding:10px;margin:10px 0}
table{border-collapse:collapse;width:100%;font-size:12.5px}
th,td{padding:5px 4px;text-align:left;border-bottom:1px solid var(--line);vertical-align:middle}
td.num,th.num{text-align:right;font-variant-numeric:tabular-nums}
.bar{height:6px;background:var(--line);border-radius:3px;min-width:60px;overflow:hidden}
.bar i{display:block;height:100%}
.tag{font-size:11px;padding:1px 6px;border-radius:4px;color:#fff}
button.btn{font:inherit;padding:7px 12px;border-radius:6px;border:1px solid var(--line);background:var(--soft);color:var(--fg);cursor:pointer}
button.btn.primary{background:var(--accent);color:#fff;border-color:var(--accent)}
button.btn:focus-visible,#tabs button:focus-visible,input:focus-visible{outline:2px solid var(--accent);outline-offset:2px}
.row{display:flex;gap:8px;align-items:center;flex-wrap:wrap;margin:8px 0}
.list{display:flex;flex-direction:column;gap:4px;margin-top:8px}
.list button{display:flex;justify-content:space-between;gap:8px;text-align:left;padding:7px 9px;border:1px solid var(--line);
background:none;color:var(--fg);border-radius:6px;font:inherit;cursor:pointer}
.list button:hover{background:var(--soft)}
.dot{display:inline-block;width:10px;height:10px;border-radius:50%;margin-right:6px}
.wrow{display:grid;grid-template-columns:1fr 54px;gap:4px 8px;margin:10px 0}
.wrow input[type=range]{grid-column:1/-1;width:100%}
.wrow output{text-align:right;font-variant-numeric:tabular-nums}
#legend{position:absolute;left:12px;bottom:22px;z-index:500;background:var(--panel);color:var(--fg);border:1px solid var(--line);
border-radius:8px;padding:8px 10px;font-size:12px;min-width:190px}
#ramp{height:8px;border-radius:4px;background:linear-gradient(90deg,#d64545,#f0c83c,#2e9e5b);margin:4px 0}
#legend .k{display:flex;gap:10px;flex-wrap:wrap;margin-top:6px}
#mapwrap{grid-column:1;grid-row:2;position:relative;min-width:0;min-height:0}
.star{font-size:20px;line-height:20px;color:#1f5fbf;text-shadow:0 0 3px #fff,0 0 3px #fff}
@media (max-width:820px){body{grid-template-columns:1fr;grid-template-rows:auto 55vh 1fr}#side{grid-column:1;grid-row:3;border-left:0;border-top:1px solid var(--line)}}
</style>
</head>
<body>
<div id="banner" hidden></div>
<div id="mapwrap">
  <div id="map"></div>
  <div id="legend">
    <div><b>Site score</b> <span class="muted" id="scalelab"></span></div>
    <div id="ramp"></div>
    <div class="muted" style="display:flex;justify-content:space-between"><span id="lo">low</span><span id="hi">high</span></div>
    <label style="display:flex;gap:6px;align-items:center;margin-top:6px">Overlay
      <input id="opac" type="range" min="0" max="100" value="60"></label>
    <div class="k">
      <span><i class="dot" style="background:var(--good)"></i>Optimal</span>
      <span><i class="dot" style="background:var(--mid)"></i>Acceptable</span>
      <span><i class="dot" style="background:var(--bad)"></i>Suboptimal</span>
      <span><i class="dot" style="background:var(--off)"></i>Excluded</span>
    </div>
  </div>
</div>
<aside id="side">
  <div id="tabs" role="tablist">
    <button role="tab" aria-selected="true" data-tab="site">Site</button>
    <button role="tab" aria-selected="false" data-tab="dc">Data centers</button>
    <button role="tab" aria-selected="false" data-tab="top">Best sites</button>
    <button role="tab" aria-selected="false" data-tab="w">Weights</button>
  </div>
  <section class="pane" id="pane-site">
    <h2>Click the map to score a spot</h2>
    <p class="muted">You get the score, how it ranks against the rest of the country, the best cell nearby, and the reasons.</p>
  </section>
  <section class="pane" id="pane-dc" hidden></section>
  <section class="pane" id="pane-top" hidden></section>
  <section class="pane" id="pane-w" hidden></section>
</aside>

<script src="https://unpkg.com/leaflet@1.9.4/dist/leaflet.js"></script>
<script>
const $ = s => document.querySelector(s);
const esc = s => String(s).replace(/[&<>"']/g, c => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
const COL = {OPTIMAL:'#2e9e5b', ACCEPTABLE:'#d9a006', SUBOPTIMAL:'#d64545', EXCLUDED:'#6b7280'};
const col = v => COL[v] || '#6b7280';
let cfg, map, overlay, siteLayer, dcLayer, topLayer, baseW = null, dcData = null;

async function api(path, opts) {
  const r = await fetch(path, opts);
  const j = await r.json();
  if (!r.ok || j.error) throw new Error(j.error || r.statusText);
  return j;
}
const fmt = (x, d = 1) => (x === null || x === undefined) ? '-' : Number(x).toFixed(d);

function showTab(name) {
  document.querySelectorAll('#tabs button').forEach(b => b.setAttribute('aria-selected', b.dataset.tab === name));
  ['site', 'dc', 'top', 'w'].forEach(t => $('#pane-' + t).hidden = (t !== name));
}
document.querySelectorAll('#tabs button').forEach(b => b.onclick = () => showTab(b.dataset.tab));

function resultHTML(res, title) {
  const v = res.verdict;
  let h = `<h2>${esc(title)}</h2><div class="row"><span class="pill" style="background:${col(v)}">${esc(v)}</span>
    <span class="muted">${fmt(res.lat, 4)}, ${fmt(res.lon, 4)}</span></div>`;
  if (v === 'EXCLUDED') {
    h += `<div class="reason"><b>Cannot be built here:</b><ul>${res.reasons.map(r => `<li>${esc(r)}</li>`).join('')}</ul></div>`;
    return h;
  }
  if (res.score === null || res.score === undefined) {
    return h + `<p class="muted">${v === 'OUTSIDE GRID' ? 'This point is outside the area covered by your layers.' : 'There is no data for this cell.'}</p>`;
  }
  h += `<div class="metrics">
    <div><b>${fmt(res.score)}</b><span>score / 100</span></div>
    <div><b>${fmt(res.percentile, 0)}</b><span>percentile</span></div>
    <div><b>${fmt(res.gap)}</b><span>gap to best within ${cfg.verdict.search_radius_km} km</span></div></div>`;
  h += `<div class="reason">${esc(res.reason)}</div>`;
  h += `<table><thead><tr><th>Criterion</th><th class="num">Value</th><th>Beats</th><th class="num">Points</th></tr></thead><tbody>`;
  [...res.criteria].sort((a, b) => a.beats_pct - b.beats_pct).forEach(c => {
    const color = c.rating === 'weak' ? '#d64545' : c.rating === 'strong' ? '#2e9e5b' : '#d9a006';
    h += `<tr><td>${esc(c.label)}<br><span class="tag" style="background:${color}">${c.rating}</span></td>
      <td class="num">${Number(c.raw).toPrecision(3)} ${esc(c.unit || '')}</td>
      <td><div class="bar"><i style="width:${c.beats_pct}%;background:${color}"></i></div><span class="muted">${fmt(c.beats_pct, 0)}% of Turkey</span></td>
      <td class="num">${fmt(c.points)}/${fmt(c.points_max)}</td></tr>`;
  });
  h += `</tbody></table>`;
  if (res.robustness) {
    const r = res.robustness;
    h += `<p class="muted">Weight test: the verdict stayed the same in ${fmt(r.same_class * 100, 0)}% of ${r.runs} random weight changes,
      and was below acceptable in ${fmt(r.suboptimal_share * 100, 0)}%.</p>`;
  }
  return h;
}

function drawSite(res, label) {
  siteLayer.clearLayers();
  L.circleMarker([res.lat, res.lon], {radius: 9, color: '#fff', weight: 2, fillColor: col(res.verdict), fillOpacity: 1})
    .bindTooltip(label || 'Selected spot').addTo(siteLayer);
  if (res.best_lat !== null && res.best_lat !== undefined && res.gap > 0.05) {
    L.polyline([[res.lat, res.lon], [res.best_lat, res.best_lon]], {color: '#1f5fbf', weight: 2, dashArray: '6 6'}).addTo(siteLayer);
    L.circleMarker([res.best_lat, res.best_lon], {radius: 7, color: '#fff', weight: 2, fillColor: '#1f5fbf', fillOpacity: 1})
      .bindTooltip(`Best within ${cfg.verdict.search_radius_km} km: ${fmt(res.best_nearby_score)} (+${fmt(res.gap)})`).addTo(siteLayer);
  }
}

function showResult(res, title) {
  drawSite(res, title);
  const scored = res.score !== null && res.score !== undefined;
  $('#pane-site').innerHTML = resultHTML(res, title) +
    (scored ? `<div class="row"><button class="btn" id="sensbtn">Test against weight changes</button></div>` : '');
  if (scored) $('#sensbtn').onclick = async () => {
    $('#sensbtn').disabled = true; $('#sensbtn').textContent = 'Running...';
    try {
      const r2 = await api(`/api/score?lat=${res.lat}&lon=${res.lon}&sens=200`);
      showResult(r2, title);
    } catch (e) { $('#sensbtn').textContent = 'Failed: ' + e.message; }
  };
  showTab('site');
}

async function scoreAt(lat, lon) {
  try { showResult(await api(`/api/score?lat=${lat}&lon=${lon}`), 'Selected spot'); }
  catch (e) { $('#pane-site').innerHTML = `<p>Could not score this spot: ${esc(e.message)}</p>`; showTab('site'); }
}

async function loadDC() {
  const pane = $('#pane-dc');
  dcLayer.clearLayers();
  if (!cfg.dc_count) {
    pane.innerHTML = `<h2>Data centers</h2><p class="muted">${esc(cfg.dc_note || 'No data centers loaded.')}</p>`;
    return;
  }
  dcData = await api('/api/datacenters');
  const counts = {};
  dcData.forEach(d => counts[d.res.verdict] = (counts[d.res.verdict] || 0) + 1);
  const approx = d => d.precision && d.precision !== 'address';
  const dcTitle = d => d.name + (approx(d) ? ` (approximate location: ${d.precision})` : '');
  dcData.forEach(d => {
    const m = L.circleMarker([d.lat, d.lon], approx(d)
        ? {radius: 7, color: '#111', weight: 2, dashArray: '3 2', fillColor: col(d.res.verdict), fillOpacity: 1}
        : {radius: 7, color: '#fff', weight: 1.5, fillColor: col(d.res.verdict), fillOpacity: 1})
      .bindTooltip(`${d.name}: ${d.res.verdict}${approx(d) ? ' (approx. location)' : ''}`).addTo(dcLayer);
    m.on('click', e => { L.DomEvent.stopPropagation(e); showResult(d.res, dcTitle(d)); });
  });
  const order = [...dcData].sort((a, b) => (a.res.percentile ?? -1) - (b.res.percentile ?? -1));
  pane.innerHTML = `<h2>${dcData.length} data centers</h2>
    <p class="muted">${Object.entries(counts).map(([k, n]) => `<span class="dot" style="background:${col(k)}"></span>${n} ${k.toLowerCase()}`).join(' &nbsp; ')}</p>
    <p class="muted">Lowest ranked first. Click one to see why.</p>
    ${cfg.dc_note ? `<p class="muted">${esc(cfg.dc_note)}</p>` : ''}
    <div class="list">${order.map((d, i) => `<button data-i="${dcData.indexOf(d)}"><span><i class="dot" style="background:${col(d.res.verdict)}"></i>${esc(d.name)}</span>
      <span class="muted">${d.res.percentile === null ? esc(d.res.verdict) : 'p' + fmt(d.res.percentile, 0)}</span></button>`).join('')}</div>`;
  pane.querySelectorAll('button[data-i]').forEach(b => b.onclick = () => {
    const d = dcData[+b.dataset.i];
    map.setView([d.lat, d.lon], Math.max(map.getZoom(), 8));
    showResult(d.res, dcTitle(d));
  });
}

function loadTopUI() {
  $('#pane-top').innerHTML = `<h2>Best sites in the whole area</h2>
    <p class="muted">The highest scoring cells, kept apart from each other so they do not all sit in one cluster.</p>
    <div class="row"><label>How many <input id="topn" type="number" min="1" max="50" value="10" style="width:60px"></label>
    <label>Min spacing km <input id="topkm" type="number" min="1" value="60" style="width:64px"></label>
    <button class="btn primary" id="topgo">Find</button></div><div id="toplist"></div>`;
  $('#topgo').onclick = async () => {
    $('#toplist').innerHTML = '<p class="muted">Searching...</p>';
    try {
      const rows = await api(`/api/top?n=${$('#topn').value}&min_km=${$('#topkm').value}`);
      topLayer.clearLayers();
      rows.forEach(t => {
        const mk = L.marker([t.lat, t.lon], {icon: L.divIcon({className: '', html: '<div class="star">&#9733;</div>', iconSize: [20, 20], iconAnchor: [10, 10]})})
          .bindTooltip(`#${t.rank}: ${fmt(t.res.score)}`).addTo(topLayer);
        mk.on('click', e => { L.DomEvent.stopPropagation(e); showResult(t.res, `Best site #${t.rank}`); });
      });
      $('#toplist').innerHTML = `<div class="list">${rows.map((t, i) => `<button data-i="${i}"><span>#${t.rank} &nbsp;${fmt(t.lat, 3)}, ${fmt(t.lon, 3)}</span>
        <span class="muted">${fmt(t.res.score)}</span></button>`).join('')}</div>`;
      document.querySelectorAll('#toplist button').forEach(b => b.onclick = () => {
        const t = rows[+b.dataset.i]; map.setView([t.lat, t.lon], Math.max(map.getZoom(), 8));
        showResult(t.res, `Best site #${t.rank}`);
      });
    } catch (e) { $('#toplist').innerHTML = `<p>${esc(e.message)}</p>`; }
  };
}

function loadWeightsUI() {
  const pane = $('#pane-w');
  if (!baseW) baseW = Object.fromEntries(cfg.criteria.map(c => [c.id, c.weight]));
  pane.innerHTML = `<h2>Weights</h2><p class="muted">How much each criterion counts. They are rescaled to add up to 100%.
    Changing them re-scores everything.</p>` +
    cfg.criteria.map(c => `<div class="wrow"><label for="w_${c.id}">${esc(c.label)}</label><output id="o_${c.id}">${fmt(c.weight, 0)}%</output>
      <input type="range" id="w_${c.id}" min="0" max="100" value="${Math.round(c.weight)}" data-id="${c.id}"></div>`).join('') +
    `<div class="row"><button class="btn primary" id="wapply">Apply</button><button class="btn" id="wreset">Reset</button></div><p class="muted" id="wmsg"></p>`;
  const sliders = [...pane.querySelectorAll('input[type=range]')];
  const refresh = () => {
    const tot = sliders.reduce((a, s) => a + +s.value, 0) || 1;
    sliders.forEach(s => $('#o_' + s.dataset.id).textContent = fmt(+s.value / tot * 100, 0) + '%');
  };
  sliders.forEach(s => s.oninput = refresh);
  $('#wapply').onclick = () => applyWeights(Object.fromEntries(sliders.map(s => [s.dataset.id, +s.value])));
  $('#wreset').onclick = () => applyWeights(baseW);
}

async function applyWeights(w) {
  const total = Object.values(w).reduce((a, b) => a + b, 0);
  if (total <= 0) { $('#wmsg').textContent = 'At least one weight must be above 0.'; return; }
  $('#wmsg').textContent = 'Re-scoring...';
  try {
    cfg = await api('/api/weights', {method: 'POST', headers: {'Content-Type': 'application/json'}, body: JSON.stringify(w)});
    refreshOverlay(); siteLayer.clearLayers(); topLayer.clearLayers();
    $('#pane-site').innerHTML = '<h2>Weights changed</h2><p class="muted">Click the map to score a spot with the new weights.</p>';
    await loadDC(); loadTopUI(); loadWeightsUI();
    $('#wmsg').textContent = 'Applied.';
  } catch (e) { $('#wmsg').textContent = 'Failed: ' + e.message; }
}

function refreshOverlay() {
  overlay.setUrl('/api/overlay.png?v=' + cfg.version);
  $('#lo').textContent = fmt(cfg.scale.lo, 0);
  $('#hi').textContent = fmt(cfg.scale.hi, 0);
}

async function init() {
  cfg = await api('/api/config');
  const b = cfg.bounds, bounds = [[b.south, b.west], [b.north, b.east]];
  map = L.map('map', {zoomSnap: 0.5});
  L.tileLayer('https://tile.openstreetmap.org/{z}/{x}/{y}.png', {maxZoom: 18, attribution: '&copy; OpenStreetMap contributors'}).addTo(map);
  map.fitBounds(bounds);
  overlay = L.imageOverlay('/api/overlay.png?v=' + cfg.version, bounds, {opacity: 0.6}).addTo(map);
  siteLayer = L.layerGroup().addTo(map); topLayer = L.layerGroup().addTo(map); dcLayer = L.layerGroup().addTo(map);
  map.on('click', e => { const p = e.latlng.wrap(); scoreAt(p.lat, p.lng); });
  $('#opac').oninput = e => overlay.setOpacity(e.target.value / 100);
  $('#lo').textContent = fmt(cfg.scale.lo, 0); $('#hi').textContent = fmt(cfg.scale.hi, 0);
  $('#scalelab').textContent = '(colour range: 2nd to 98th percentile)';
  const msgs = [];
  if (cfg.demo) msgs.push('DEMO: synthetic data. The scores and places mean nothing.');
  if (cfg.provisional) msgs.push(cfg.provisional + ' ' + cfg.warnings.join(' '));
  if (msgs.length) { $('#banner').hidden = false; $('#banner').textContent = msgs.join('  |  '); }
  loadTopUI(); loadWeightsUI(); await loadDC();
}
init().catch(e => { document.body.insertAdjacentHTML('afterbegin', '<p style="padding:14px">Could not start: ' + esc(e.message) + '</p>'); });
</script>
</body>
</html>
"""

if __name__ == "__main__":
    main()